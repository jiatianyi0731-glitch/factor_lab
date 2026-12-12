"""S6: weekly portfolio backtest.

Mechanics (all at close prices, consistent with the label assumption):

* On each rebalance date r_k (last trading day of the week) rank the
  predictions of the universe stocks and hold the top ``top_frac`` equally
  weighted until r_{k+1}.  Weights drift with prices in between.
* Cost = ``cost_bps`` x traded notional, on buys and sells
  (sum |w_target - w_drifted|).  The cost is paid at r_k, so the net period
  return is (1 - cost) * (1 + gross) - 1.
* One-way turnover per rebalance = 0.5 * sum |w_target - w_drifted|; the first
  portfolio build is excluded from the average.
* ``every=2`` trades only on every second rebalance date; ``buffer_frac=0.2``
  keeps an existing holding until it drops out of the top 20%.

All return series are indexed by the *end* date of the holding period.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

import config


@dataclass
class BacktestResult:
    returns: pd.Series        # net of costs
    gross: pd.Series          # before costs
    turnover: pd.Series       # one-way, per period (0 on weeks without trading)
    n_holdings: pd.Series

    @property
    def avg_turnover(self) -> float:
        """Average one-way turnover per week, excluding the initial build."""
        return float(self.turnover.iloc[1:].mean())


def period_returns(adj: pd.DataFrame, rebal_dates) -> pd.DataFrame:
    """Simple returns from r_k to r_{k+1}, indexed by r_k (last row dropped)."""
    a = adj.ffill().loc[pd.DatetimeIndex(rebal_dates)]
    return (a.shift(-1) / a - 1.0).iloc[:-1]


def benchmark_returns(series: pd.Series, rebal_dates) -> pd.Series:
    """Returns of a single price series (e.g. SPY adj close) between rebalance dates, indexed by end date."""
    s = series.loc[pd.DatetimeIndex(rebal_dates)]
    return (s / s.shift(1) - 1.0).iloc[1:]


def _tie_keys(shape, seed: int = config.SEED) -> np.ndarray:
    """Seeded random keys used to break ties between equal predictions.

    Without this, ties (e.g. a shallow LightGBM has only a few dozen distinct
    outputs per date) would be broken by column order, i.e. alphabetically.
    """
    return np.random.default_rng(seed).random(shape)


def _rank_order(pred_row: np.ndarray, key_row: np.ndarray) -> np.ndarray:
    """Indices of the non-NaN predictions, best first; ties broken by ``key_row``."""
    valid = np.flatnonzero(~np.isnan(pred_row))
    return valid[np.lexsort((key_row[valid], -pred_row[valid]))]


def _select(pred_row: np.ndarray, held: np.ndarray, top_frac: float,
            buffer_frac: float | None, key_row: np.ndarray) -> np.ndarray:
    """Boolean selection vector for one rebalance date."""
    order = _rank_order(pred_row, key_row)
    n_valid = len(order)
    sel = np.zeros(len(pred_row), dtype=bool)
    if n_valid == 0:
        return sel
    n_top = max(1, int(round(top_frac * n_valid)))
    if buffer_frac is None:
        sel[order[:n_top]] = True
        return sel
    n_buf = max(n_top, int(round(buffer_frac * n_valid)))
    in_buffer = np.zeros(len(pred_row), dtype=bool)
    in_buffer[order[:n_buf]] = True
    keep = held & in_buffer
    sel |= keep
    for i in order:
        if sel.sum() >= n_top:
            break
        sel[i] = True
    return sel


def _rebalance(scores, w, prices, top_frac, buffer_frac, keys):
    """Keep unquoted holdings at their marked weight. Never trade a stale mark."""
    quoted = np.isfinite(prices) & (prices > 0)
    sel = _select(np.where(quoted, scores, np.nan), w > 0, top_frac, buffer_frac, keys)
    locked = np.where(quoted, 0., w)
    return locked + sel * (max(0., 1. - locked.sum()) / max(sel.sum(), 1))


def backtest_long_only(pred: pd.DataFrame, adj: pd.DataFrame, rebal_dates,
                       top_frac: float = config.TOP_FRAC, cost_bps: float = config.COST_BPS,
                       every: int = 1, buffer_frac: float | None = None) -> BacktestResult:
    """Equal-weight long-only top-``top_frac`` portfolio.

    ``pred`` is a wide date x ticker frame of predictions (NaN = not tradable);
    ``adj`` the adjusted close panel with the same columns.
    """
    rebal = pd.DatetimeIndex(rebal_dates)
    pred = pred.reindex(index=rebal, columns=adj.columns)
    R = period_returns(adj, rebal).to_numpy()
    quotes = adj.loc[rebal].to_numpy()
    P = pred.to_numpy(dtype=float)
    keys = _tie_keys(P.shape)
    n = adj.shape[1]
    w = np.zeros(n)
    out_net, out_gross, out_to, out_n = [], [], [], []
    for k in range(len(rebal) - 1):
        if k % every == 0:
            target = _rebalance(P[k], w, quotes[k], top_frac, buffer_frac, keys[k])
        else:
            target = w
        trade = np.abs(target - w).sum()
        cost = trade * cost_bps / 1e4
        r = np.where(target > 0, R[k], 0.)
        gross = float(target @ r)
        out_net.append((1 - cost) * (1 + gross) - 1)
        out_gross.append(gross)
        out_to.append(trade / 2)
        out_n.append(int((target > 0).sum()))
        w = target * (1 + r) / (1 + gross) if (1 + gross) != 0 else target
    idx = rebal[1:]
    return BacktestResult(pd.Series(out_net, idx, name="net"), pd.Series(out_gross, idx, name="gross"),
                          pd.Series(out_to, idx, name="turnover"), pd.Series(out_n, idx, name="n_holdings"))


def long_short_returns(pred: pd.DataFrame, adj: pd.DataFrame, rebal_dates,
                       frac: float = config.TOP_FRAC) -> pd.Series:
    """Top-``frac`` minus bottom-``frac`` equal-weight return per period, no costs (signal diagnostic)."""
    rebal = pd.DatetimeIndex(rebal_dates)
    pred = pred.reindex(index=rebal, columns=adj.columns)
    R = period_returns(adj, rebal)
    P = pred.iloc[:-1].to_numpy(dtype=float)
    Rf = R.fillna(0.0).to_numpy()
    keys = _tie_keys(P.shape)
    ls = np.full(len(P), np.nan)
    for i in range(len(P)):
        order = _rank_order(P[i], keys[i])
        if len(order) == 0:
            continue
        k = max(1, int(round(frac * len(order))))
        ls[i] = Rf[i, order[:k]].mean() - Rf[i, order[-k:]].mean()
    return pd.Series(ls, index=rebal[1:], name="long_short")


def equal_weight_returns(mask: pd.DataFrame, adj: pd.DataFrame, rebal_dates) -> pd.Series:
    """Equal-weight return of the whole universe between rebalance dates (rebalanced weekly, no costs)."""
    rebal = pd.DatetimeIndex(rebal_dates)
    R = period_returns(adj, rebal)
    m = mask.reindex(index=rebal[:-1], columns=adj.columns).fillna(False)
    ew = R.fillna(0.0).where(m).mean(axis=1).to_numpy()
    return pd.Series(ew, index=rebal[1:], name="equal_weight")
