"""Signal and performance metrics (public interface for steps 1-5).

Signal quality::

    ic = cross_sectional_ic(pred, label, dates=week_end_dates(...))  # Series by date
    ic_summary(ic)   # {'mean', 'std', 'icir', 't_stat', 'pct_pos', 'n'}

Return series (any frequency; pass ``periods_per_year``: 52 weekly, 252 daily)::

    perf_stats(returns, periods_per_year=52)
    # {'ann_return', 'ann_vol', 'sharpe', 'max_drawdown', 'n'}

Conventions: returns are simple (not log) per-period returns; ``ann_return`` is
the geometric (CAGR) return; ``sharpe`` = mean / std * sqrt(periods_per_year)
on excess returns (zero rate by default); ``max_drawdown`` is negative (e.g. -0.35).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _to_wide(s: pd.Series) -> pd.DataFrame:
    return s.unstack("ticker")


def cross_sectional_ic(pred: pd.Series, label: pd.Series, dates=None,
                       method: str = "spearman", min_obs: int = 20) -> pd.Series:
    """Per-date correlation between predictions and labels across tickers.

    ``pred`` and ``label`` are Series indexed by (date, ticker).  ``method`` is
    ``"spearman"`` (rank IC, default) or ``"pearson"``.  Only rows where both
    are non-NaN count; dates with fewer than ``min_obs`` such rows are dropped.
    ``dates`` restricts the evaluation (e.g. to weekly rebalance dates).
    """
    p, y = _to_wide(pred), _to_wide(label)
    idx = p.index.intersection(y.index)
    if dates is not None:
        idx = idx.intersection(pd.DatetimeIndex(dates))
    cols = p.columns.intersection(y.columns)
    p, y = p.loc[idx, cols], y.loc[idx, cols]
    valid = p.notna() & y.notna()
    p, y = p.where(valid), y.where(valid)
    if method == "spearman":
        p, y = p.rank(axis=1), y.rank(axis=1)
    pc = p.sub(p.mean(axis=1), axis=0)
    yc = y.sub(y.mean(axis=1), axis=0)
    num = (pc * yc).sum(axis=1)
    den = np.sqrt((pc ** 2).sum(axis=1) * (yc ** 2).sum(axis=1))
    ic = num / den.replace(0, np.nan)
    ic = ic[valid.sum(axis=1) >= min_obs]
    return ic.dropna().rename("ic")


def ic_summary(ic: pd.Series) -> dict:
    """mean, std, ICIR (= mean/std, per period), t-stat (= mean / (std/sqrt(n))), share of IC > 0."""
    ic = pd.Series(ic).dropna()
    n = len(ic)
    mean, std = ic.mean(), ic.std(ddof=1)
    return {
        "mean": mean,
        "std": std,
        "icir": mean / std if std > 0 else np.nan,
        "t_stat": mean / (std / np.sqrt(n)) if std > 0 else np.nan,
        "pct_pos": (ic > 0).mean(),
        "n": n,
    }


def equity_curve(returns: pd.Series, start: float = 1.0) -> pd.Series:
    """Cumulative wealth from simple returns."""
    return start * (1.0 + pd.Series(returns).fillna(0.0)).cumprod()


def max_drawdown(returns: pd.Series) -> float:
    """Largest peak-to-trough fall of the equity curve (negative number)."""
    eq = equity_curve(returns)
    peak = np.maximum(eq.cummax(), 1.0)
    return float((eq / peak - 1.0).min())


def perf_stats(returns: pd.Series, periods_per_year: int = 52, risk_free: pd.Series | None = None) -> dict:
    """Annualised return (CAGR), volatility, Sharpe (aligned simple excess returns, default rf = 0), max drawdown, number of periods."""
    r = pd.Series(returns).dropna()
    n = len(r)
    if n == 0:
        return {"ann_return": np.nan, "ann_vol": np.nan, "sharpe": np.nan, "max_drawdown": np.nan, "n": 0}
    growth = float((1.0 + r).prod())
    ann_ret = growth ** (periods_per_year / n) - 1.0 if growth > 0 else -1.0
    vol = r.std(ddof=1) * np.sqrt(periods_per_year)
    excess = r if risk_free is None else r - risk_free.reindex(r.index)
    if not np.isfinite(excess).all():
        raise ValueError("missing or nonfinite excess return")
    sd = excess.std(ddof=1)
    sharpe = excess.mean() / sd * np.sqrt(periods_per_year) if sd > 0 else np.nan
    return {"ann_return": ann_ret, "ann_vol": vol, "sharpe": sharpe,
            "max_drawdown": max_drawdown(r), "n": n}


def subperiod(series: pd.Series, start, end) -> pd.Series:
    """Slice a date-indexed series to [start, end] (inclusive)."""
    s = pd.Series(series)
    return s[(s.index >= pd.Timestamp(start)) & (s.index <= pd.Timestamp(end))]
