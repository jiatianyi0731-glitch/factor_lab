"""Placebo checks (总则第 3 条): random signal and shuffled labels must give IC ~ 0 and long-short Sharpe ~ 0."""
from __future__ import annotations

import pandas as pd

from experiments.common import (IC_PCT, dataset, equal_weight, fmt_table, ic_row, long_short, perf_row, portfolio,
                                predictions, save, weekly_ic)
from metrics import perf_stats


def main():
    ds = dataset()
    cases = {
        "随机信号": predictions("random"),
        "岭回归 · 打乱标签": predictions("ridge", shuffle=True),
        "LightGBM · 打乱标签": predictions("lgbm", shuffle=True),
    }
    rows = {}
    for name, p in cases.items():
        ic = ic_row(weekly_ic(p, ds))
        ls = perf_stats(long_short(p, ds))
        lo = portfolio(p, ds, cost_bps=0).returns
        ew = equal_weight(p, ds).reindex(lo.index)
        rel = perf_stats(lo - ew)
        rows[name] = {"IC 均值": ic["IC 均值"], "t 统计量": ic["t 统计量"], "IC>0 占比": ic["IC>0 占比"],
                      "多空夏普": ls["sharpe"], "只做多相对等权超额": rel["ann_return"],
                      "只做多相对等权夏普": rel["sharpe"]}
    tab = pd.DataFrame(rows).T
    tab.index.name = "安慰剂"
    text = "\n".join(["## 安慰剂检验", "",
                      fmt_table(tab, pct_cols=IC_PCT + ("只做多相对等权超额",)), "",
                      "只做多一栏不扣成本，减去等权股票池收益，用来排除市场整体涨跌。"])
    save("placebo", text, {k: v for k, v in rows.items()})


if __name__ == "__main__":
    main()
