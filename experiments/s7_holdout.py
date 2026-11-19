"""S7 final: one run on the hold-out period (>= HOLDOUT_START) with the settings frozen in config.

Settings come from ``config.HOLDOUT_*`` (fixed after the dev-period S5-S7 results,
before this script was first run).  Re-running reproduces the same numbers; do
not tune anything on these results.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
from experiments.common import (IC_PCT, LABELS, MODEL_ORDER, PERF_PCT, dataset, equal_weight, fmt_table, ic_row,
                                long_short, perf_row, portfolio, predictions, save, spy, weekly_ic)
from metrics import ic_summary


def fold_ics(pred: pd.Series, ds, folds: pd.DataFrame) -> pd.Series:
    ic = weekly_ic(pred, ds)
    out = {}
    for _, f in folds.iterrows():
        s = ic[(ic.index >= pd.Timestamp(f["test_start"])) & (ic.index <= pd.Timestamp(f["test_end"]))]
        out[pd.Timestamp(f["test_start"]).date()] = s.mean()
    return pd.Series(out)


def main():
    from experiments.common import PRED_DIR
    ty = config.HOLDOUT_TRAIN_YEARS
    dev, ho = dataset(False), dataset(True)
    rows_ic, rows_cmp, data = {}, {}, {}
    for m in MODEL_ORDER:
        p_dev = predictions(m, train_years=ty)
        p_ho = predictions(m, train_years=ty, holdout=True)
        ic_ho = weekly_ic(p_ho, ho)
        rows_ic[LABELS[m]] = ic_row(ic_ho)
        f_dev = fold_ics(p_dev, dev, pd.read_csv(PRED_DIR / f"{m}_ty{ty}_folds.csv"))
        f_ho = fold_ics(p_ho, ho, pd.read_csv(PRED_DIR / f"{m}_ty{ty}_holdout_folds.csv"))
        rows_cmp[LABELS[m]] = {
            "开发期 IC 均值": ic_summary(weekly_ic(p_dev, dev))["mean"],
            "开发期各期 IC 10%分位": np.percentile(f_dev, 10), "开发期各期 IC 90%分位": np.percentile(f_dev, 90),
            "开发期各期最小": f_dev.min(), "开发期各期最大": f_dev.max(),
            "保留集 IC 均值": ic_summary(ic_ho)["mean"],
            "保留集各期": ", ".join(f"{v:+.3f}" for v in f_ho),
        }
        data[f"ic::{m}"] = rows_ic[LABELS[m]]
    tab_ic = pd.DataFrame(rows_ic).T
    tab_ic.index.name = "模型（保留集）"
    tab_cmp = pd.DataFrame(rows_cmp).T
    tab_cmp.index.name = "模型"

    preds = {m: predictions(m, train_years=ty, holdout=True) for m in MODEL_ORDER}
    bench = spy(preds["momentum"], ho)
    rows = {}
    for m in MODEL_ORDER:
        res = portfolio(preds[m], ho, cost_bps=config.COST_BPS, every=config.HOLDOUT_REBALANCE_EVERY)
        rows[f"{LABELS[m]} 前10%（{config.HOLDOUT_REBALANCE_LABEL}，扣 10bp）"] = perf_row(res.returns, bench, res.avg_turnover)
    for m in MODEL_ORDER:
        res = portfolio(preds[m], ho)
        rows[f"{LABELS[m]} 前10%（每周，扣 10bp）"] = perf_row(res.returns, bench, res.avg_turnover)
    for m in MODEL_ORDER:
        rows[f"{LABELS[m]} 多空（不扣成本）"] = perf_row(long_short(preds[m], ho))
    rows["SPY"] = perf_row(bench, bench)
    rows["等权股票池（不扣成本）"] = perf_row(equal_weight(preds["momentum"], ho), bench)
    tab_bt = pd.DataFrame(rows).T
    tab_bt.index.name = "组合（保留集）"
    data["backtest"] = rows

    first, last = bench.index.min().date(), bench.index.max().date()
    n_weeks = len(weekly_ic(preds["momentum"], ho))
    text = "\n".join([
        f"## S7 保留集（{config.HOLDOUT_START.date()} 起，回测 {first} 至 {last}，IC {n_weeks} 周）", "",
        f"冻结的设定：训练窗口 {ty} 年、每 6 个月重新训练、成本单边 10bp、主方案{config.HOLDOUT_REBALANCE_LABEL}调仓。", "",
        fmt_table(tab_ic, pct_cols=IC_PCT), "",
        "### 和开发期 walk-forward 各期 IC 的对比", "", fmt_table(tab_cmp), "",
        "### 回测", "", fmt_table(tab_bt, pct_cols=PERF_PCT), "",
        f"注意：保留集只有约 {n_weeks / 52:.1f} 年，年化数字的抽样误差很大"
        f"（周度 IC 标准差约 0.2，{n_weeks} 周的 IC 均值标准误约 {0.2 / np.sqrt(n_weeks):.3f}）。",
    ])
    save("s7_holdout", text, data)


if __name__ == "__main__":
    main()
