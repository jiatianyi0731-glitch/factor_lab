"""评审后的稳健性补充 A：成交假设开关（当天收盘成交 vs 次日开盘成交）。

只改成交时点，其余设定（选股规则、调仓频率、波动率预测、5 个百分点不调整区间、单边 10bp）
全部沿用 ``capstone/spec.py``，不重新训练模型、不改预测。

做法：把每个交易日拆成两段，排成一条「半日」价格路径

    步 2i   = 第 i 天开盘（复权开盘价）       步 2i+1 = 第 i 天收盘（复权收盘价）

* 隔夜收益（第 i 天）= 开盘_i / 收盘_{i-1} − 1，日内收益 = 收盘_i / 开盘_i − 1；
  两段复利 = 原来的收盘到收盘日收益。
* ``execution="close"``：第 t 天收盘出信号，在步 2t+1（第 t 天收盘）成交 —— 和原来的
  ``capstone.portfolio.daily_long_only`` / ``vol.targeting.apply_positions`` 完全相同（测试检查）。
* ``execution="next_open"``：第 t 天收盘出信号，在步 2(t+1)（第 t+1 天开盘）成交。
  t 收盘到 t+1 开盘这段隔夜收益仍由**旧**持仓（旧仓位）承担；新持仓从 t+1 开盘开始算。
* 缺价的处理和第 1 步相同：一个持有期期初或期末缺价的股票，这一期收益记 0。

复权开盘价：缓存里的 open / close 已按拆股调整（yfinance 默认），但没有按分红调整；
adj_close 两者都调整。所以 ``adj_open = open × adj_close / close``（同一天的复权因子），
隔夜收益 = open_t / (close_{t-1} − 分红)，就是含分红的总收益。
``tests/test_capstone_robust.py`` 用 NVDA 2024-06-10、AAPL 2020-08-31 的拆股检查连续性。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

import config
from backtest import _rank_order, _select, _tie_keys

EXECUTIONS = ("close", "next_open")


# ----------------------------------------------------------------------------
# 价格
# ----------------------------------------------------------------------------
def adjusted_open(open_: pd.DataFrame | pd.Series, close: pd.DataFrame | pd.Series,
                  adj_close: pd.DataFrame | pd.Series):
    """复权开盘价 = open × (adj_close / close)，用同一天的复权因子。"""
    return open_ * (adj_close / close)


def panel_adj_open(panel) -> pd.DataFrame:
    return adjusted_open(panel.open, panel.close, panel.adj_close)


def spy_adj_open(panel) -> pd.Series:
    s = panel.spy
    return adjusted_open(s["open"], s["close"], s["adj_close"])


def half_day_path(adj_open: pd.DataFrame, adj_close: pd.DataFrame) -> np.ndarray:
    """(2T, N) 数组：第 2i 行 = 第 i 天复权开盘，第 2i+1 行 = 第 i 天复权收盘。"""
    o = adj_open.reindex(index=adj_close.index, columns=adj_close.columns).to_numpy(dtype=float)
    c = adj_close.to_numpy(dtype=float)
    P = np.empty((2 * len(c), c.shape[1]))
    P[0::2], P[1::2] = o, c
    return P


def trade_step(i: int, execution: str, n_days: int) -> int:
    """第 i 天收盘出的信号在哪一步成交。次日开盘不存在时（数据最后一天）退回当天收盘。"""
    if execution == "close":
        return 2 * i + 1
    if execution == "next_open":
        return 2 * (i + 1) if i + 1 < n_days else 2 * i + 1
    raise ValueError(execution)


def steps_to_daily(steps: pd.Series, dates: pd.DatetimeIndex) -> tuple[pd.Series, pd.Series, pd.Series]:
    """半日收益（索引 = 步号）→ (日收益, 隔夜收益, 日内收益)，索引 = 日期。某段没有就记 0。"""
    s = pd.Series(steps, dtype=float)
    day = s.index.to_numpy() // 2
    is_on = s.index.to_numpy() % 2 == 0
    on = pd.Series(s.to_numpy()[is_on], index=dates[day[is_on]])
    idr = pd.Series(s.to_numpy()[~is_on], index=dates[day[~is_on]])
    idx = dates[np.unique(day)]
    on, idr = on.reindex(idx).fillna(0.0), idr.reindex(idx).fillna(0.0)
    return ((1 + on) * (1 + idr) - 1).rename("daily"), on.rename("overnight"), idr.rename("intraday")


# ----------------------------------------------------------------------------
# 选股组合
# ----------------------------------------------------------------------------
@dataclass
class ExecPortfolio:
    steps: pd.Series         # 半日收益（扣成本），索引 = 步号
    daily: pd.Series         # 日收益（扣成本），索引 = 日期
    overnight: pd.Series     # 每天的隔夜段收益
    intraday: pd.Series      # 每天的日内段收益
    weekly: pd.Series        # 每个持有期的净收益，索引 = 调仓日 r_{k+1}
    turnover: pd.Series      # 每个持有期开始时的单边换手
    baskets: pd.DataFrame    # 调仓日 x 股票：目标权重（和 daily_long_only 相同）
    trade_steps: np.ndarray  # 每个持有期开始的步号
    execution: str

    @property
    def avg_turnover(self) -> float:
        return float(self.turnover.iloc[1:].mean())

    signal_days: np.ndarray = None   # 真正交易的调仓日（k % every == 0）在日历里的位置
    all_dates: pd.DatetimeIndex = None

    def first_overnight_after_signal(self) -> pd.Series:
        """每个交易的调仓日 r_k 之后第一个隔夜段（r_k 收盘 → 下一天开盘）的收益。

        收盘成交时这一段归新持仓；次日开盘成交时归旧持仓 —— 次日开盘成交「放弃」的就是这一段。
        """
        nxt = self.signal_days + 1
        nxt = nxt[nxt < len(self.all_dates)]
        return self.overnight.reindex(self.all_dates[nxt]).dropna()


def exec_long_only(pred: pd.DataFrame, adj_open: pd.DataFrame, adj_close: pd.DataFrame, rebal_dates,
                   top_frac: float = config.TOP_FRAC, cost_bps: float = config.COST_BPS, every: int = 1,
                   buffer_frac: float | None = None, execution: str = "close") -> ExecPortfolio:
    """等权只做多前 ``top_frac``。选股规则、打平键、``every`` 和 ``daily_long_only`` 完全相同，只有成交时点不同。"""
    rebal = pd.DatetimeIndex(rebal_dates)
    dates = adj_close.index
    T = len(dates)
    P = pred.reindex(index=rebal, columns=adj_close.columns).to_numpy(dtype=float)
    keys = _tie_keys(P.shape)
    A = half_day_path(adj_open, adj_close)
    n = adj_close.shape[1]
    js = np.array([trade_step(dates.get_loc(r), execution, T) for r in rebal])
    w = np.zeros(n)
    steps, weekly, tos, rows = [], [], [], []
    for k in range(len(rebal) - 1):
        if k % every == 0:
            sel = _select(P[k], w > 0, top_frac, buffer_frac, keys[k])
            target = sel / max(sel.sum(), 1)
        else:
            target = w
        trade = np.abs(target - w).sum()
        cost = trade * cost_bps / 1e4
        j0, j1 = js[k], js[k + 1]
        cols = np.flatnonzero(target > 0)
        sub = pd.DataFrame(A[j0:j1 + 1][:, cols])
        start, end = sub.iloc[0].to_numpy(), sub.iloc[-1].to_numpy()
        ok = np.isfinite(start) & np.isfinite(end)
        rel = (sub.ffill() / start).to_numpy().copy()
        rel[:, ~ok] = 1.0
        rel = np.nan_to_num(rel, nan=1.0)
        V = rel @ target[cols] if len(cols) else np.ones(j1 - j0 + 1)
        r = V[1:] / V[:-1] - 1.0
        r[0] = (1 - cost) * (1 + r[0]) - 1.0
        steps.append(pd.Series(r, index=np.arange(j0 + 1, j1 + 1)))
        gross = float(V[-1] / V[0] - 1.0)
        weekly.append((1 - cost) * (1 + gross) - 1)
        tos.append(trade / 2)
        rows.append(target.copy())
        Rk = np.nan_to_num(A[j1] / A[j0] - 1.0, nan=0.0)
        g = float(target @ Rk)
        w = target * (1 + Rk) / (1 + g) if (1 + g) != 0 else target
    rows.append(rows[-1] if rows else np.zeros(n))
    st = pd.concat(steps)
    daily, on, idr = steps_to_daily(st, dates)
    sig = np.array([dates.get_loc(rebal[k]) for k in range(len(rebal) - 1) if k % every == 0])
    return ExecPortfolio(st, daily, on, idr, pd.Series(weekly, rebal[1:], name="net"),
                         pd.Series(tos, rebal[1:], name="turnover"),
                         pd.DataFrame(rows, index=rebal, columns=adj_close.columns), js, execution, sig, dates)


def exec_long_short(pred: pd.DataFrame, adj_open: pd.DataFrame, adj_close: pd.DataFrame, rebal_dates,
                    frac: float = config.TOP_FRAC, execution: str = "close") -> pd.Series:
    """前 ``frac`` 减后 ``frac`` 的等权多空周收益（不扣成本），和 ``backtest.long_short_returns`` 同口径，
    只是持有期从成交步算到下一个成交步。索引 = r_{k+1}。"""
    rebal = pd.DatetimeIndex(rebal_dates)
    dates = adj_close.index
    A = half_day_path(adj_open, adj_close)
    js = np.array([trade_step(dates.get_loc(r), execution, len(dates)) for r in rebal])
    R = np.nan_to_num(A[js[1:]] / A[js[:-1]] - 1.0, nan=0.0)
    Pm = pred.reindex(index=rebal, columns=adj_close.columns).iloc[:-1].to_numpy(dtype=float)
    keys = _tie_keys(Pm.shape)
    ls = np.full(len(Pm), np.nan)
    for i in range(len(Pm)):
        order = _rank_order(Pm[i], keys[i])
        if len(order) == 0:
            continue
        k = max(1, int(round(frac * len(order))))
        ls[i] = R[i, order[:k]].mean() - R[i, order[-k:]].mean()
    return pd.Series(ls, index=rebal[1:], name="long_short")


# ----------------------------------------------------------------------------
# 波动率目标（一个风险资产 + 现金），在半日路径上调仓
# ----------------------------------------------------------------------------
@dataclass
class ExecOverlay:
    steps: pd.Series
    daily: pd.Series
    overnight: pd.Series
    intraday: pd.Series
    weights: pd.Series      # 每个半日步持有的仓位
    turnover: pd.Series     # 每步成交 |Δw|（第一次建仓记 0）
    execution: str = "close"

    def stats(self) -> dict:
        years = len(self.daily) / 252
        # 平均仓位：每天成交点之后那一段的仓位（收盘成交 = 隔夜段，和 apply_positions 的日仓位相同；次日开盘 = 日内段）
        parity = 0 if self.execution == "close" else 1
        w = self.weights[self.weights.index.to_numpy() % 2 == parity]
        return {"avg_weight": float(w.mean()),
                "turnover_per_year": float(self.turnover.sum() / years) if years > 0 else np.nan}


def exec_overlay(asset_steps: pd.Series, decision_weights: pd.Series, dates: pd.DatetimeIndex,
                 execution: str = "close", band: float = 0.05, cost_bps: float = 10.0) -> ExecOverlay:
    """``vol.targeting.apply_positions`` 的半日版本。

    ``asset_steps``：风险资产的半日收益（索引 = 连续的步号）。``decision_weights``：决策日（第 t 天收盘）
    的目标仓位，索引 = 日期。收盘成交时放在步 2t+1，次日开盘成交时放在步 2(t+1)；在那一步调仓，
    赚下一步的收益。调仓规则、不调整区间、成本、漂移和 ``apply_positions`` 完全相同。
    """
    from vol.targeting import apply_positions
    T = len(dates)
    dw = pd.Series(decision_weights, dtype=float).dropna()
    pos = dates.get_indexer(dw.index)
    keep = pos >= 0
    st = np.array([trade_step(i, execution, T) for i in pos[keep]])
    tw = pd.Series(dw.to_numpy()[keep], index=st)
    tw = tw[~tw.index.duplicated(keep="last")]
    r = pd.Series(asset_steps, dtype=float)
    full = np.arange(r.index.min(), r.index.max() + 1)
    r = r.reindex(full).fillna(0.0)
    res = apply_positions(r, tw, band=band, cost_bps=cost_bps)
    daily, on, idr = steps_to_daily(res.returns, dates)
    return ExecOverlay(res.returns, daily, on, idr, res.weights, res.turnover, execution)


def vol_target_weights(forecast: pd.Series, target_vol: float, max_weight: float = 1.0) -> pd.Series:
    from vol.targeting import vol_target_weights as _w
    return _w(forecast, target_vol, max_weight)


def spy_steps(panel) -> pd.Series:
    """SPY 的半日收益，索引 = 步号（第一步是第 0 天收盘，之前没有收益）。"""
    A = half_day_path(spy_adj_open(panel).to_frame("SPY"), panel.spy["adj_close"].to_frame("SPY"))[:, 0]
    r = A[1:] / A[:-1] - 1.0
    return pd.Series(r, index=np.arange(1, len(A)))
