"""R4 应用：按高波动状态的滤波概率给 SPY 调仓。

时间约定（和第 1 步一致，收盘成交）：
* 第 t 天收盘后算出滤波概率 p_t，决定仓位 w_t，按第 t 天收盘价调仓；
* w_t 拿来赚第 t+1 天的收益：``net_{t+1} = w_t * R_{t+1} - cost * |w_{t+1} - w_t|``，
  也就是第 t+1 天收盘调仓的成本记在第 t+1 天；
* 现金收益为 0（和 ``metrics.perf_stats`` 的无风险利率 0 一致）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from metrics import perf_stats
from regime import settings


def regime_positions(p_high: pd.Series, threshold: float, low_pos: float, confirm: int = 1,
                     high_pos: float = 1.0) -> pd.Series:
    """原始信号 = p_high > threshold。信号连续 ``confirm`` 天都一致、且和当前状态不同，才切换仓位。

    初始状态为满仓。``confirm=1`` 表示信号一变就切换。第 t 天的仓位只依赖第 t 天及以前的 p_high。
    """
    if confirm < 1:
        raise ValueError("confirm must be >= 1")
    raw = (pd.Series(p_high) > threshold).to_numpy()
    out = np.empty(len(raw))
    state, run, last = False, 0, None
    for i, r in enumerate(raw):
        run = run + 1 if r == last else 1
        last = r
        if r != state and run >= confirm:
            state = bool(r)
        out[i] = low_pos if state else high_pos
    return pd.Series(out, index=pd.Series(p_high).index, name="position")


def simple_returns(adj_close: pd.Series) -> pd.Series:
    p = pd.Series(adj_close, dtype="float64")
    return (p / p.shift(1) - 1.0).rename("R")


def position_returns(pos: pd.Series, asset_ret: pd.Series, cost_bps: float = settings.COST_BPS,
                     initial_pos: float = 0.0) -> pd.Series:
    """收盘决定的仓位序列 -> 扣成本后的日收益（索引为持有期结束日）。

    第一笔建仓（从 ``initial_pos`` 到第一天的仓位）也计成本。
    """
    pos = pd.Series(pos, dtype="float64")
    r = pd.Series(asset_ret).reindex(pos.index)
    held = pos.shift(1)                                   # 第 t 天持有的是第 t-1 天收盘定的仓位
    trade = pos.diff().abs()
    trade.iloc[0] = abs(pos.iloc[0] - initial_pos)
    cost = cost_bps / 1e4 * trade
    net = held * r - cost
    # 第一天只发生建仓成本，把它并入第二天，序列从第二天开始
    net = net.iloc[1:].copy()
    if len(net):
        net.iloc[0] -= cost.iloc[0]
    return net.rename("ret")


def strategy_stats(net: pd.Series, pos: pd.Series) -> dict:
    """收益统计 + 仓位统计。``pos`` 是同一段时间收盘决定的仓位。"""
    s = perf_stats(net, periods_per_year=settings.TRADING_DAYS)
    held = pd.Series(pos).shift(1).reindex(net.index)
    years = len(net) / settings.TRADING_DAYS
    switches = (pd.Series(pos).diff().abs() > 0).loc[net.index[0]:net.index[-1]].sum()
    turnover = pd.Series(pos).diff().abs().loc[net.index[0]:net.index[-1]].sum()
    return {
        "年化收益": s["ann_return"], "年化波动": s["ann_vol"], "夏普": s["sharpe"],
        "最大回撤": s["max_drawdown"], "平均仓位": float(held.mean()),
        "降仓天数占比": float((held < 1.0 - 1e-12).mean()),
        "每年调仓次数": float(switches / years), "年换手": float(turnover / years), "天数": s["n"],
    }


def run_rule(p_high: pd.Series, spy_ret: pd.Series, threshold: float, low_pos: float, confirm: int,
             cost_bps: float = settings.COST_BPS):
    """便捷函数：返回 (仓位, 扣成本日收益, 统计)。"""
    pos = regime_positions(p_high, threshold, low_pos, confirm)
    net = position_returns(pos, spy_ret, cost_bps)
    return pos, net, strategy_stats(net, pos)


def buy_and_hold(spy_ret: pd.Series, dates: pd.DatetimeIndex, cost_bps: float = settings.COST_BPS):
    pos = pd.Series(1.0, index=dates)
    net = position_returns(pos, spy_ret, cost_bps)
    return pos, net, strategy_stats(net, pos)


def circular_shift_placebo(pos: pd.Series, spy_ret: pd.Series, n: int = 200, seed: int = settings.SEED,
                           min_shift: int = settings.TRADING_DAYS, cost_bps: float = settings.COST_BPS
                           ) -> pd.DataFrame:
    """安慰剂：把仓位序列整体循环平移随机天数（保留降仓比例、持续时间和换手，但和行情脱钩），
    重算夏普和最大回撤。真实信号若有择时能力，应明显好于这个分布。"""
    rng = np.random.default_rng(seed)
    vals = pd.Series(pos).to_numpy()
    T = len(vals)
    rows = []
    for _ in range(n):
        k = int(rng.integers(min_shift, T - min_shift))
        shifted = pd.Series(np.roll(vals, k), index=pd.Series(pos).index)
        net = position_returns(shifted, spy_ret, cost_bps)
        s = perf_stats(net, settings.TRADING_DAYS)
        rows.append({"shift": k, "sharpe": s["sharpe"], "ann_return": s["ann_return"],
                     "max_drawdown": s["max_drawdown"]})
    return pd.DataFrame(rows)
