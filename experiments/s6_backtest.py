"""S6: long-only top-10% backtest vs SPY, long-short diagnostic, turnover-reduction variants."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import config
from experiments.common import (LABELS, MODEL_ORDER, PERF_PCT, dataset, equal_weight, eval_dates, fmt_table, long_short,
                                perf_row, portfolio, predictions, save, spy)
from backtest import equal_weight_returns
from data.universe import in_index_mask
from metrics import equity_curve


def main():
    ds = dataset()
    preds = {m: predictions(m) for m in MODEL_ORDER}
    bench = spy(preds["momentum"], ds)
    ew = equal_weight(preds["momentum"], ds)

    rows, curves, data = {}, {}, {}
    for m in MODEL_ORDER:
        res = portfolio(preds[m], ds)
        rows[f"{LABELS[m]} 前10% 只做多（扣 10bp）"] = perf_row(res.returns, bench, res.avg_turnover)
        curves[m] = res.returns
    rows["SPY"] = perf_row(bench, bench)
    rows["等权股票池（不扣成本）"] = perf_row(ew, bench)
    tab = pd.DataFrame(rows).T
    tab.index.name = "组合"

    ls_rows = {}
    for m in MODEL_ORDER:
        ls = long_short(preds[m], ds)
        ls_rows[LABELS[m]] = perf_row(ls)
        data[f"ls_{m}"] = perf_row(ls)
    ls_tab = pd.DataFrame(ls_rows).T.drop(columns=["周换手"])
    ls_tab.index.name = "前10% 减后 10%（不扣成本）"

    var_rows = {}
    for m in MODEL_ORDER:
        for label, kw in [("每周", {}), ("每两周", {"every": 2}), ("缓冲区 20%", {"buffer_frac": config.BUFFER_FRAC})]:
            res = portfolio(preds[m], ds, **kw)
            var_rows[f"{LABELS[m]} · {label}"] = perf_row(res.returns, bench, res.avg_turnover)
    var_tab = pd.DataFrame(var_rows).T
    var_tab.index.name = "降换手方案（扣 10bp）"

    # survivorship diagnostic: only trade a current member after its date_added
    pit = in_index_mask(ds.panel)
    pit_long = pit.stack(future_stack=True)
    pit_rows = {}
    for m in MODEL_ORDER:
        p = preds[m][pit_long.reindex(preds[m].index).fillna(False).to_numpy(bool)]
        res = portfolio(p, ds)
        pit_rows[f"{LABELS[m]} 前10%（扣 10bp）"] = perf_row(res.returns, bench, res.avg_turnover)
        pit_rows[f"{LABELS[m]} 多空（不扣成本）"] = perf_row(long_short(p, ds))
    ew_pit = equal_weight_returns(pit, ds.panel.adj_close, eval_dates(preds["momentum"], ds))
    pit_rows["等权股票池（不扣成本）"] = perf_row(ew_pit, bench)
    pit_tab = pd.DataFrame(pit_rows).T
    pit_tab.index.name = "只用已入指数的股票"
    n_full = ds.mask.loc[bench.index].sum(axis=1).mean()
    n_pit = pit.loc[bench.index].sum(axis=1).mean()

    first, last = bench.index.min().date(), bench.index.max().date()
    text = "\n".join([
        f"## S6 回测（{first} 至 {last}，周度调仓，收盘成交）", "",
        fmt_table(tab, pct_cols=PERF_PCT), "",
        "### 多空诊断", "", fmt_table(ls_tab, pct_cols=PERF_PCT), "",
        "### 降低换手", "", fmt_table(var_tab, pct_cols=PERF_PCT), "",
        "### 幸存者偏差诊断", "",
        f"同一组预测，但股票只在维基百科的 date_added 之后才可选（平均每周 {n_pit:.0f} 只，"
        f"完整股票池 {n_full:.0f} 只）。这去掉了「后来才被纳入指数」的那部分偏差，但被剔除的公司仍然缺失。", "",
        fmt_table(pit_tab, pct_cols=PERF_PCT),
    ])
    data.update({f"pit::{k}": v for k, v in pit_rows.items()})
    data.update({k: v for k, v in rows.items()})
    data.update({k: v for k, v in var_rows.items()})
    save("s6_backtest", text, data)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for m in MODEL_ORDER:
        equity_curve(curves[m]).plot(ax=ax, label=f"{m} top10% (net 10bp)")
    equity_curve(bench).plot(ax=ax, label="SPY", color="k", lw=1.5)
    equity_curve(ew).plot(ax=ax, label="equal-weight universe", color="grey", ls="--")
    ax.set_yscale("log")
    ax.set_title("Growth of $1, out-of-sample walk-forward")
    ax.legend()
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "s6_equity_curves.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
