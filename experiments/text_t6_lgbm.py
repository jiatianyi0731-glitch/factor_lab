"""T6：情绪特征加进第 1 步的 LightGBM，比较加入前后的 IC 和回测（开发期，保留集不碰）。

    .venv/bin/python -m experiments.text_t6_lgbm [--source finbert|qwen-raw|qwen-anon|<打分版本目录名>]

设定（运行前定好，不按结果改）：

* 情绪来源：FinBERT 对全部已打分 8-K 的分数（默认）；另外分别用 qwen-v2 的原文版和匿名化版
  （只有业绩公告，分数 = tone_score）各跑一遍，结果写进 ``text_t6_lgbm__qwen_raw`` / ``__qwen_anon``；
* 特征：去中心化分数的指数衰减加权和，半衰期 10 / 20 / 60 个交易日，横截面排名，
  没有公告 = 中性；三列一起加到第 1 步的 8 个价格特征上；
* 模型、划分、回测：和第 1 步完全相同（``pipeline.default_splits``，``models.LGBMModel``，
  前 10% 等权只做多、周度调仓、单边 10bp）；基准预测直接读第 1 步缓存的 ``lgbm_ty5``；
* 评估期：全部 28 个测试期；另外报告 2018-01 以后的测试期——8-K 从 2015 年开始，
  5 年训练窗口里要有约 3 年的情绪数据，模型才可能学会用它；
* 安慰剂：把分数在公告之间随机打乱，再走一遍同样的流程。
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import config
from experiments.common import (PRED_DIR, dataset, fmt_table, ic_row, long_short, perf_row, portfolio,
                                predictions, save, spy, weekly_ic)
from experiments.text_common import dev_only, filings, find_version, llm_versions, scores
from metrics import cross_sectional_ic, ic_summary, perf_stats, subperiod
from models import LGBMModel, walk_forward_predict
from pipeline import default_splits
from text import config as tcfg
from text.features import event_table, sentiment_features, shuffle_scores

LATE_START = "2018-01-01"


def sent_features(ver: str, ds, shuffle: bool = False) -> pd.DataFrame:
    ev = dev_only(event_table(scores(ver), filings()))
    if shuffle:
        ev = shuffle_scores(ev, seed=config.SEED)
    return sentiment_features(ev, ds.panel.dates, ds.mask)


def cached_pred(tag: str, X: pd.DataFrame, ds) -> pd.Series:
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    path = PRED_DIR / f"{tag}.parquet"
    if path.exists():
        return pd.read_parquet(path)["pred"]
    pred, info = walk_forward_predict(LGBMModel, X, ds.y, default_splits(ds))
    pred.to_frame("pred").to_parquet(path)
    pd.DataFrame(info).to_csv(PRED_DIR / f"{tag}_folds.csv", index=False)
    return pred


def evaluate(name: str, pred: pd.Series, ds, start=None) -> dict:
    ic = weekly_ic(pred, ds)
    res = portfolio(pred, ds)
    ls = long_short(pred, ds)
    bench = spy(pred, ds)
    if start:
        ic, ls = subperiod(ic, start, config.HOLDOUT_START), subperiod(ls, start, config.HOLDOUT_START)
        r = subperiod(res.returns, start, config.HOLDOUT_START)
        to = float(subperiod(res.turnover, start, config.HOLDOUT_START).mean())
    else:
        r, to = res.returns, res.avg_turnover
    row = {"模型": name, **ic_row(ic)}
    row["多空夏普"] = perf_stats(ls, config.PERIODS_PER_YEAR)["sharpe"]
    row.update({f"只做多{k}": v for k, v in perf_row(r, bench, to).items()
                if k in ("年化收益", "夏普", "超额(vs SPY)", "周换手")})
    return row, ic


def paired_ic(ic_new: pd.Series, ic_base: pd.Series) -> dict:
    d = (ic_new - ic_base.reindex(ic_new.index)).dropna()
    return {"IC 差均值": float(d.mean()), "t": float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))),
            "周数": len(d)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="finbert")
    args = ap.parse_args(argv)
    out_name = "text_t6_lgbm"
    if args.source == "finbert":
        ver = find_version(tcfg.FINBERT_MODEL)
    elif args.source in ("qwen-raw", "qwen-anon"):
        lv = [v for v in llm_versions() if "7B" in v[0]] or llm_versions()
        ver = (lv[0][1] if args.source == "qwen-raw" else lv[0][2]) if lv else None
        out_name += "__" + args.source.replace("-", "_")
    else:
        ver = args.source
        out_name += "__" + ver
    if ver is None:
        raise SystemExit(f"还没有 {args.source} 的打分")
    ds = dataset()
    base = predictions("lgbm")
    S = sent_features(ver, ds)
    Sp = sent_features(ver, ds, shuffle=True)
    X = ds.X.join(S).fillna({c: 0.5 for c in S.columns})
    Xp = ds.X.join(Sp).fillna({c: 0.5 for c in Sp.columns})
    tag = f"text_lgbm_sent__{ver}"
    pred = cached_pred(tag, X, ds)
    pred_p = cached_pred(tag + "__shuf", Xp, ds)

    # 情绪特征单独的 IC（每周，股票池内）
    wk = ds.week_ends.intersection(base.index.get_level_values("date").unique())
    single = []
    for c in S.columns:
        ic = cross_sectional_ic(X[c], ds.y, dates=wk)
        single.append({"特征": c, **ic_row(ic),
                       "IC 均值(2018起)": ic_summary(subperiod(ic, LATE_START, config.HOLDOUT_START))["mean"]})
    cov = (X[S.columns[1]].sub(0.5).abs() > 1e-9).groupby(level="date").mean()
    cov_txt = ", ".join(f"{y}: {100 * v:.0f}%" for y, v in cov.groupby(cov.index.year).mean().items()
                        if y >= 2014)

    rows, pairs, data = [], [], {}
    for label, start in (("全部 28 个测试期（2011-01 至 2024-10）", None), ("2018-01 以后的测试期", LATE_START)):
        rb, icb = evaluate("LightGBM（第 1 步，8 个价格特征）", base, ds, start)
        rn, icn = evaluate("LightGBM + 情绪（11 个特征）", pred, ds, start)
        rp, icp = evaluate("LightGBM + 打乱的情绪（安慰剂）", pred_p, ds, start)
        tab = pd.DataFrame([rb, rn, rp]).set_index("模型")
        pr = pd.DataFrame([{"比较": "加情绪 − 第 1 步", **paired_ic(icn, icb)},
                           {"比较": "打乱情绪 − 第 1 步", **paired_ic(icp, icb)}]).set_index("比较")
        rows.append((label, tab, pr))
        data[label] = {"table": tab.to_dict(), "paired": pr.to_dict()}

    # 特征重要性（各期增益占比的均值）
    folds = pd.read_csv(PRED_DIR / f"{tag}_folds.csv")
    pct = ("IC>0 占比", "只做多年化收益", "只做多超额(vs SPY)", "只做多周换手")
    lines = ["# T6 情绪特征加入第 1 步 LightGBM（开发期）", "",
             f"情绪来源：`{ver}`。特征 = 去中心化分数的指数衰减加权和（半衰期 10/20/60 天）的横截面排名，无公告 = 中性。"
             f"非中性股票占比（sent_h20，按年平均）：{cov_txt}。", "",
             "## 情绪特征单独的周度 IC", "",
             fmt_table(pd.DataFrame(single).set_index("特征"), pct_cols=("IC>0 占比",)), ""]
    for label, tab, pr in rows:
        lines += [f"## {label}", "", fmt_table(tab, pct_cols=pct), "", "逐周 IC 差（配对 t 检验）：", "",
                  fmt_table(pr), ""]
    lines += [f"各测试期早停轮数：{folds['best_iteration'].tolist()}"]
    save(out_name, "\n".join(lines), data)


if __name__ == "__main__":
    main()
