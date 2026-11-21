"""N2：关联公司的领先-滞后效应——单独的周度 IC、行业对照、安慰剂、加进第 1 步 LightGBM（开发期，保留集不碰）。

    .venv/bin/python -m experiments.text_n2_leadlag

设定（运行前定好，不按结果改）：

* 网络：:func:`text.network_graph.pit_networks`，第 t 天只用可用日 ≤ t 的 10-K（每家公司最新一份，
  超过 18 个月的不用），每家公司 10 个近邻，等权。
* 特征（:mod:`text.network_features`）：
  - 主特征 ``net_gap_1w`` = 关联公司过去 1 周的平均收益 − 自己过去 1 周的收益；``net_gap_1m`` 是 1 个月版；
  - 参考 ``net_raw_*`` = 关联公司的平均收益本身（不减自己）；
  - 行业对照 ``gics_gap_*`` / ``gics_raw_*``：同 GICS 子行业其他公司（子行业只有自己时用同板块）；
  - 安慰剂 ``rnd_gap_*`` / ``rnd_raw_*``：每份年报换成随机向量（同样的更新节奏，近邻随机）；
    ``shuf_gap_*``：把 ``net_gap_*`` 在每天的股票之间随机打乱。
  - 自身收益（第 1 步的 ``ret_1w`` / ``ret_1m``）一直在模型里，作为对照特征。
* 单独 IC：每周最后一个交易日，股票池内，特征排名 vs 第 1 步的标签（未来 5 天去均值收益）。
  另外报告：文本 gap 对行业 gap 和自身收益做横截面回归后的残差 IC（文本比行业多出来的部分）。
* LightGBM：在第 1 步的 8 个价格特征上分别加（a）文本 gap 两列、（b）行业 gap 两列、（c）两者四列、
  （d）随机关联 gap 两列、（e）打乱的文本 gap 两列。划分、模型参数、回测设定和第 1 步完全相同
  （``pipeline.default_splits``、``models.LGBMModel``、前 10% 等权只做多、周度调仓、单边 10bp）。
  基准直接读第 1 步缓存的 ``lgbm_ty5``。文本是否「比行业多出信息」看（c）−（b）。
* 评估期：全部 28 个测试期（2011-01 至 2024-10）；另外单独报告 2018-01 以后。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
from data.universe import load_constituents
from experiments.common import fmt_table, ic_row, long_short, predictions, save, dataset
from experiments.text_t6_lgbm import cached_pred, evaluate, paired_ic
from metrics import cross_sectional_ic, ic_summary, perf_stats, subperiod
from models import shuffle_within_date
from text import network_config as ncfg
from text.network_embed import load_vectors, version_name
from text.network_features import (cik_tickers, gics_peer_returns, network_peer_returns, peer_features,
                                   to_long)
from text.network_graph import pit_networks, random_vectors

LATE = ncfg.LATE_START
PCT = ("IC>0 占比", "只做多年化收益", "只做多超额(vs SPY)", "只做多周换手")


def build_all_features(ds) -> tuple[pd.DataFrame, dict]:
    idx, vec = load_vectors()
    adj = ds.panel.adj_close
    tk = pd.read_parquet(ncfg.TENK_TABLE)
    rep, t2c = cik_tickers(tk, adj)
    nets = pit_networks(idx, vec, ds.panel.dates)
    rnets = pit_networks(idx, random_vectors(len(vec), vec.shape[1], config.SEED), ds.panel.dates)
    groups = load_constituents().set_index("ticker")[["sector", "sub_industry"]]
    wide = {}
    wide.update(peer_features(adj, lambda R: network_peer_returns(R, nets, rep, t2c), "net"))
    wide.update(peer_features(adj, lambda R: gics_peer_returns(R, groups, rep, t2c), "gics"))
    wide.update(peer_features(adj, lambda R: network_peer_returns(R, rnets, rep, t2c), "rnd"))
    F = to_long(wide, ds.mask, ds.X.index, fill=None)
    meta = {"n_networks": len(nets), "first_network": str(min(nets).date()),
            "coverage": F["net_raw_1w"].notna().groupby(F.index.get_level_values("date").year).mean().to_dict()}
    F = F.fillna(0.5)
    for w in ncfg.WINDOWS:
        F[f"shuf_gap_{w}"] = shuffle_within_date(F[f"net_gap_{w}"], seed=config.SEED + 1).to_numpy()
    return F, meta


def residual(y: pd.Series, Xs: list[pd.Series]) -> pd.Series:
    """每天横截面 OLS：y 对 Xs（含常数）回归的残差。"""
    df = pd.concat([y.rename("y")] + [x.rename(f"x{i}") for i, x in enumerate(Xs)], axis=1).dropna()
    out = []
    for _, g in df.groupby(level="date"):
        A = np.column_stack([np.ones(len(g))] + [g[f"x{i}"].to_numpy() for i in range(len(Xs))])
        b, *_ = np.linalg.lstsq(A, g["y"].to_numpy(), rcond=None)
        out.append(pd.Series(g["y"].to_numpy() - A @ b, index=g.index))
    return pd.concat(out)


def single_ic(F: pd.DataFrame, ds, wk: pd.DatetimeIndex) -> tuple[pd.DataFrame, dict]:
    rows, series = [], {}
    cols = [c for c in F.columns]
    Fw = F[F.index.get_level_values("date").isin(wk)]
    extra = {
        "net_gap_1w ⊥ gics_gap_1w, ret_1w": residual(Fw["net_gap_1w"], [Fw["gics_gap_1w"], ds.X["ret_1w"].reindex(Fw.index)]),
        "net_gap_1m ⊥ gics_gap_1m, ret_1m": residual(Fw["net_gap_1m"], [Fw["gics_gap_1m"], ds.X["ret_1m"].reindex(Fw.index)]),
        "net_raw_1w ⊥ gics_raw_1w": residual(Fw["net_raw_1w"], [Fw["gics_raw_1w"]]),
        "net_gap_1w ⊥ ret_1w": residual(Fw["net_gap_1w"], [ds.X["ret_1w"].reindex(Fw.index)]),
        "gics_gap_1w ⊥ ret_1w": residual(Fw["gics_gap_1w"], [ds.X["ret_1w"].reindex(Fw.index)]),
        # 安慰剂的对应诊断（看过第一版结果后补的：随机关联的 gap 里含有「− 自身收益」，单看 gap 不接近 0）
        "rnd_gap_1w ⊥ ret_1w": residual(Fw["rnd_gap_1w"], [ds.X["ret_1w"].reindex(Fw.index)]),
        "rnd_gap_1m ⊥ ret_1m": residual(Fw["rnd_gap_1m"], [ds.X["ret_1m"].reindex(Fw.index)]),
        "net_gap_1m ⊥ ret_1m": residual(Fw["net_gap_1m"], [ds.X["ret_1m"].reindex(Fw.index)]),
    }
    own = {"ret_1w（自身，第 1 步特征）": ds.X["ret_1w"], "ret_1m（自身，第 1 步特征）": ds.X["ret_1m"]}
    allf = {**{c: F[c] for c in cols}, **own, **extra}
    for name, s in allf.items():
        ic = cross_sectional_ic(s, ds.y, dates=wk)
        series[name] = ic
        r = {"特征": name, **ic_row(ic),
             "IC 均值(2018起)": ic_summary(subperiod(ic, LATE, config.HOLDOUT_START))["mean"],
             "t(2018起)": ic_summary(subperiod(ic, LATE, config.HOLDOUT_START))["t_stat"]}
        ls = long_short(s[s.index.get_level_values("date").isin(wk)].dropna(), ds)
        r["多空夏普"] = perf_stats(ls, config.PERIODS_PER_YEAR)["sharpe"]
        rows.append(r)
    return pd.DataFrame(rows).set_index("特征"), series


def main(argv=None):
    ds = dataset()
    base = predictions("lgbm")
    F, meta = build_all_features(ds)
    wk = ds.week_ends.intersection(base.index.get_level_values("date").unique())
    ver = version_name()

    # 单独 IC
    sing, ics = single_ic(F, ds, wk)
    ic_corr = {}
    Fw = F[F.index.get_level_values("date").isin(wk)]
    for a, b in (("net_gap_1w", "gics_gap_1w"), ("net_raw_1w", "gics_raw_1w"), ("net_gap_1w", "rnd_gap_1w"),
                 ("net_gap_1m", "gics_gap_1m")):
        c = Fw[[a, b]].groupby(level="date").corr().xs(a, level=1)[b].mean()
        ic_corr[f"{a} vs {b}"] = float(c)
    own_corr = float(pd.concat([Fw["net_gap_1w"], ds.X["ret_1w"].reindex(Fw.index)], axis=1)
                     .groupby(level="date").corr().xs("net_gap_1w", level=1)["ret_1w"].mean())

    # LightGBM
    sets = {
        "+ 文本关联 gap（1 周、1 个月）": ["net_gap_1w", "net_gap_1m"],
        "+ GICS 行业 gap（对照）": ["gics_gap_1w", "gics_gap_1m"],
        "+ 文本 + GICS": ["net_gap_1w", "net_gap_1m", "gics_gap_1w", "gics_gap_1m"],
        "+ 随机关联 gap（安慰剂）": ["rnd_gap_1w", "rnd_gap_1m"],
        "+ 打乱的文本 gap（安慰剂）": ["shuf_gap_1w", "shuf_gap_1m"],
    }
    tags = {"+ 文本关联 gap（1 周、1 个月）": "net", "+ GICS 行业 gap（对照）": "gics", "+ 文本 + GICS": "net_gics",
            "+ 随机关联 gap（安慰剂）": "rnd", "+ 打乱的文本 gap（安慰剂）": "shuf"}
    preds = {}
    for name, cols in sets.items():
        X = ds.X.join(F[cols])
        preds[name] = cached_pred(f"text_n2__{tags[name]}__{ver}", X, ds)
        print(f"  {name}: {len(preds[name]):,} 个预测")

    blocks, data = [], {"meta": meta, "feature_corr": ic_corr, "own_corr": own_corr,
                        "single_ic": sing.to_dict()}
    for label, start in (("全部 28 个测试期（2011-01 至 2024-10）", None), ("2018-01 以后的测试期", LATE)):
        rb, icb = evaluate("LightGBM（第 1 步，8 个价格特征）", base, ds, start)
        rows, icd = [rb], {}
        for name, p in preds.items():
            r, ic = evaluate(f"LightGBM {name}", p, ds, start)
            rows.append(r)
            icd[name] = ic
        tab = pd.DataFrame(rows).set_index("模型")
        pr = [{"比较": f"{n} − 第 1 步", **paired_ic(icd[n], icb)} for n in sets]
        pr.append({"比较": "文本 + GICS − 只加 GICS（文本的增量）",
                   **paired_ic(icd["+ 文本 + GICS"], icd["+ GICS 行业 gap（对照）"])})
        pr.append({"比较": "文本 − GICS", **paired_ic(icd["+ 文本关联 gap（1 周、1 个月）"], icd["+ GICS 行业 gap（对照）"])})
        pr = pd.DataFrame(pr).set_index("比较")
        blocks.append((label, tab, pr))
        data[label] = {"table": tab.to_dict(), "paired": pr.to_dict()}

    imp = {}
    for name in sets:
        f = pd.read_csv(config.RESULTS_DIR / "preds" / f"text_n2__{tags[name]}__{ver}_folds.csv")
        imp[name] = f["best_iteration"].tolist()

    cov = ", ".join(f"{y}: {100 * v:.0f}%" for y, v in meta["coverage"].items() if y >= 2005)
    lines = ["# N2 关联公司的领先-滞后效应（开发期）", "",
             f"向量版本 `{ver}`；时点网络 {meta['n_networks']} 个版本，第一个生效于 {meta['first_network']}。"
             f"有文本关联特征的股票占比（按年）：{cov}。", "",
             "## 单独的周度 IC（股票池内排名 vs 未来 5 天去均值收益）", "",
             "`gap` = 关联公司平均收益 − 自身收益；`raw` = 关联公司平均收益；`⊥` = 每周横截面回归后取残差。"
             "多空夏普 = 按该特征前 10% 减后 10%，周度调仓，不扣成本。", "",
             fmt_table(sing, pct_cols=("IC>0 占比",)), "",
             "特征之间的平均横截面相关（每周 Spearman 再平均）：" +
             "；".join(f"{k} {v:.2f}" for k, v in ic_corr.items()) + f"；net_gap_1w vs ret_1w {own_corr:.2f}。", ""]
    for label, tab, pr in blocks:
        lines += [f"## LightGBM 加入前后：{label}", "", fmt_table(tab, pct_cols=PCT), "",
                  "逐周 IC 差（配对 t 检验）：", "", fmt_table(pr), ""]
    lines += ["各测试期早停轮数：", ""] + [f"- {k}：{v}" for k, v in imp.items()]
    save("text_n2_leadlag", "\n".join(lines), data)


if __name__ == "__main__":
    main()
