"""S7: robustness — sub-periods, transaction costs, training-window length."""
from __future__ import annotations

import pandas as pd

import config
from experiments.common import (LABELS, MODEL_ORDER, PERF_PCT, dataset, fmt_table, long_short, perf_row, portfolio,
                                predictions, save, spy, weekly_ic)
from metrics import ic_summary, perf_stats, subperiod


def main():
    ds = dataset()
    preds = {m: predictions(m) for m in MODEL_ORDER}
    ics = {m: weekly_ic(preds[m], ds) for m in MODEL_ORDER}
    lss = {m: long_short(preds[m], ds) for m in MODEL_ORDER}
    los = {m: portfolio(preds[m], ds).returns for m in MODEL_ORDER}
    bench = spy(preds["momentum"], ds)
    data = {}

    # --- sub-periods -------------------------------------------------------
    rows = []
    for label, a, b in config.SUBPERIODS:
        for m in MODEL_ORDER:
            ic = ic_summary(subperiod(ics[m], a, b))
            ls = perf_stats(subperiod(lss[m], a, b))
            lo = perf_stats(subperiod(los[m], a, b))
            sp = perf_stats(subperiod(bench, a, b))
            rows.append({"时段": label, "模型": LABELS[m], "IC 均值": ic["mean"], "IC t": ic["t_stat"],
                         "多空夏普": ls["sharpe"], "只做多年化": lo["ann_return"], "SPY 年化": sp["ann_return"],
                         "超额(vs SPY)": lo["ann_return"] - sp["ann_return"]})
    sub = pd.DataFrame(rows).set_index("时段")
    data["subperiods"] = rows

    # --- costs ---------------------------------------------------------------
    rows = {}
    for m in MODEL_ORDER:
        for c in config.COST_GRID_BPS:
            res = portfolio(preds[m], ds, cost_bps=c)
            rows[f"{LABELS[m]} · {c}bp"] = perf_row(res.returns, bench, res.avg_turnover)
    cost = pd.DataFrame(rows).T
    cost.index.name = "成本（单边）"
    data["costs"] = rows

    # --- training window -------------------------------------------------------
    common_start = None
    tw = {}
    for ty in config.TRAIN_YEARS_GRID:
        for m in ("ridge", "lgbm"):
            tw[(m, ty)] = predictions(m, train_years=ty)
    common_start = max(p.index.get_level_values("date").min() for p in tw.values())
    rows = {}
    for (m, ty), p in tw.items():
        p = p[p.index.get_level_values("date") >= common_start]
        ic = ic_summary(weekly_ic(p, ds))
        res = portfolio(p, ds)
        b = spy(p, ds)
        rows[f"{LABELS[m]} · {ty} 年"] = {"IC 均值": ic["mean"], "IC t": ic["t_stat"],
                                         "多空夏普": perf_stats(long_short(p, ds))["sharpe"],
                                         **perf_row(res.returns, b, res.avg_turnover)}
    mom = preds["momentum"][preds["momentum"].index.get_level_values("date") >= common_start]
    res = portfolio(mom, ds)
    rows["12-1 动量（无训练）"] = {"IC 均值": ic_summary(weekly_ic(mom, ds))["mean"],
                               "IC t": ic_summary(weekly_ic(mom, ds))["t_stat"],
                               "多空夏普": perf_stats(long_short(mom, ds))["sharpe"],
                               **perf_row(res.returns, spy(mom, ds), res.avg_turnover)}
    trainw = pd.DataFrame(rows).T
    trainw.index.name = "训练窗口"
    data["train_window"] = rows

    text = "\n".join([
        "## S7 稳健性", "", "### 分时段（扣 10bp）", "",
        fmt_table(sub, pct_cols=("只做多年化", "SPY 年化", "超额(vs SPY)")), "",
        "### 成本敏感性（前 10% 只做多）", "", fmt_table(cost, pct_cols=PERF_PCT), "",
        f"### 训练窗口（共同测试期 {common_start.date()} 起，扣 10bp）", "",
        fmt_table(trainw, pct_cols=PERF_PCT),
    ])
    save("s7_robustness", text, data)


if __name__ == "__main__":
    main()
