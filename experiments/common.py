"""Shared helpers for the step-1 experiment scripts."""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import pandas as pd

import config
from backtest import backtest_long_only, benchmark_returns, equal_weight_returns, long_short_returns
from metrics import cross_sectional_ic, ic_summary, perf_stats
from pipeline import build_dataset, default_splits, run_model, to_wide

PRED_DIR = config.RESULTS_DIR / "preds"
MODEL_ORDER = ["momentum", "ridge", "lgbm"]
LABELS = {"momentum": "12-1 动量", "ridge": "岭回归", "lgbm": "LightGBM", "random": "随机信号",
          "SPY": "SPY", "EW": "等权股票池"}


@lru_cache(maxsize=2)
def dataset(holdout: bool = False):
    return build_dataset(include_holdout=holdout)


def predictions(model: str, train_years: int = config.TRAIN_YEARS, shuffle: bool = False,
                holdout: bool = False, verbose: bool = False) -> pd.Series:
    """Out-of-sample predictions, cached on disk under experiments/results/preds/."""
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"{model}_ty{train_years}{'_shuf' if shuffle else ''}{'_holdout' if holdout else ''}"
    path = PRED_DIR / f"{tag}.parquet"
    if path.exists():
        return pd.read_parquet(path)["pred"]
    ds = dataset(holdout)
    splits = default_splits(ds, train_years=train_years, holdout=holdout)
    pred, info = run_model(model, ds, splits, shuffle_labels=shuffle, verbose=verbose)
    pred.to_frame("pred").to_parquet(path)
    pd.DataFrame(info).to_csv(PRED_DIR / f"{tag}_folds.csv", index=False)
    print(f"  {tag}: {len(info)} folds, {len(pred):,} predictions")
    return pred


def eval_dates(pred: pd.Series, ds) -> pd.DatetimeIndex:
    """Weekly rebalance dates covered by the predictions."""
    d = pred.index.get_level_values("date").unique()
    return ds.week_ends.intersection(d)


def weekly_ic(pred: pd.Series, ds) -> pd.Series:
    return cross_sectional_ic(pred, ds.y, dates=eval_dates(pred, ds))


def portfolio(pred: pd.Series, ds, cost_bps=config.COST_BPS, every=1, buffer_frac=None):
    rebal = eval_dates(pred, ds)
    return backtest_long_only(to_wide(pred), ds.panel.adj_close, rebal,
                              cost_bps=cost_bps, every=every, buffer_frac=buffer_frac)


def long_short(pred: pd.Series, ds) -> pd.Series:
    return long_short_returns(to_wide(pred), ds.panel.adj_close, eval_dates(pred, ds))


def spy(pred_or_dates, ds) -> pd.Series:
    rebal = pred_or_dates if isinstance(pred_or_dates, pd.DatetimeIndex) else eval_dates(pred_or_dates, ds)
    return benchmark_returns(ds.panel.spy["adj_close"], rebal)


def equal_weight(pred: pd.Series, ds) -> pd.Series:
    return equal_weight_returns(ds.mask, ds.panel.adj_close, eval_dates(pred, ds))


def ic_row(ic: pd.Series) -> dict:
    s = ic_summary(ic)
    return {"IC 均值": s["mean"], "IC 标准差": s["std"], "ICIR": s["icir"], "t 统计量": s["t_stat"],
            "IC>0 占比": s["pct_pos"], "周数": s["n"]}


def perf_row(r: pd.Series, bench: pd.Series | None = None, turnover: float | None = None) -> dict:
    s = perf_stats(r, config.PERIODS_PER_YEAR)
    row = {"年化收益": s["ann_return"], "年化波动": s["ann_vol"], "夏普": s["sharpe"],
           "最大回撤": s["max_drawdown"]}
    if bench is not None:
        b = perf_stats(bench.reindex(r.index), config.PERIODS_PER_YEAR)
        row["超额(vs SPY)"] = s["ann_return"] - b["ann_return"]
    row["周换手"] = turnover if turnover is not None else np.nan
    return row


def fmt_table(df: pd.DataFrame, pct_cols=(), digits: int = 3) -> str:
    """Markdown table; columns in ``pct_cols`` are shown as percentages."""
    out = df.copy()
    for c in out.columns:
        if c in pct_cols:
            out[c] = out[c].map(lambda v: "" if pd.isna(v) else f"{100 * v:.1f}%")
        elif c in INT_COLS:
            out[c] = out[c].map(lambda v: "" if pd.isna(v) else f"{int(v)}")
        elif pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].map(lambda v: "" if pd.isna(v) else f"{v:.{digits}f}")
    cols = [out.index.name or ""] + list(out.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for idx, row in out.iterrows():
        lines.append("| " + " | ".join([str(idx)] + [str(v) for v in row]) + " |")
    return "\n".join(lines)


INT_COLS = ("周数",)
PERF_PCT = ("年化收益", "年化波动", "最大回撤", "超额(vs SPY)", "周换手")
IC_PCT = ("IC>0 占比",)


def save(name: str, text: str, data: dict | None = None) -> None:
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.RESULTS_DIR / f"{name}.md").write_text(text + "\n", encoding="utf-8")
    if data is not None:
        (config.RESULTS_DIR / f"{name}.json").write_text(
            json.dumps(data, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(text)
