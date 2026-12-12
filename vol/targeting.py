"""V5 波动率目标仓位（第 3 步也用这里的函数做对比，保证成本和时间对齐方式一致）。

    from vol.targeting import vol_target_returns, apply_positions
    res = vol_target_returns(spy_ret, vol_forecast, target_vol=0.12)
    res.returns          # 扣成本后的日收益
    res.stats()          # 年化收益、波动、夏普、最大回撤、平均仓位、年换手 ...

时间约定（和第 1 步回测一致：收盘成交）：

* ``asset_returns`` 以**收益结束日**为索引：r_t = P_t / P_{t-1} - 1（简单收益）。
* 仓位信号（``target_weights`` 或 ``vol_forecast``）以**决策日**为索引：第 s 天收盘算出，
  第 s 天收盘按它调仓，赚的是下一个交易日的收益 r_{s+1}。函数内部会把信号向后挪一天，
  所以调用方**不要**自己 shift。
* 现金按传入的区间收益计息；以下简式为缺省零利率版本。
* 仓位在两次调仓之间随价格漂移：w -> w (1 + r) / (1 + w r)。只有目标仓位和漂移后的
  实际仓位相差 >= ``band``（默认 5 个百分点）时才调仓，调仓就调到目标。
* 成本 = |Δw| x ``cost_bps``（单边，按占组合净值的成交金额算），在调仓当天收盘扣除：
  净收益 = (1 - 成本) x (1 + w r) - 1。
* 第一次建仓（从 0 到目标仓位）计入成本，但不计入换手统计。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from metrics import perf_stats
from vol import settings as S


@dataclass
class PositionResult:
    """所有序列都以收益结束日为索引。"""

    returns: pd.Series     # 扣成本后的组合日收益
    gross: pd.Series       # 扣成本前
    weights: pd.Series     # 这一天持有的风险资产仓位（前一天收盘调仓后的值）
    turnover: pd.Series    # 前一天收盘的成交量 |Δw|（第一次建仓记为 0）
    cost: pd.Series        # 扣掉的成本（占净值的比例）

    risk_free: pd.Series | None = None

    def stats(self, periods_per_year: int = 252, rolling: int = S.ROLLING_VOL_WINDOW,
              target_vol: float | None = None) -> dict:
        """perf_stats 的四项 + 平均仓位、年化换手、滚动波动率的起伏。"""
        s = perf_stats(self.returns, periods_per_year, self.risk_free)
        years = len(self.returns) / periods_per_year
        rv = self.returns.rolling(rolling).std() * np.sqrt(periods_per_year)
        out = {"ann_return": s["ann_return"], "ann_vol": s["ann_vol"], "sharpe": s["sharpe"],
               "max_drawdown": s["max_drawdown"], "avg_weight": float(self.weights.mean()),
               "turnover_per_year": float(self.turnover.sum() / years) if years > 0 else np.nan,
               "n_trades": int((self.turnover > 0).sum()),
               "rolling_vol_std": float(rv.std()), "rolling_vol_max": float(rv.max()), "n": s["n"]}
        if target_vol is not None:
            out["rolling_vol_mad_target"] = float((rv - target_vol).abs().mean())
        return out


def apply_positions(asset_returns: pd.Series, target_weights: pd.Series, band: float = S.REBALANCE_BAND,
                    cost_bps: float = S.COST_BPS, initial_weight: float = 0.0,
                    risk_free: pd.Series | None = None) -> PositionResult:
    """按决策日的目标仓位持有一个风险资产 + 现金，带不调整区间和交易成本。

    Parameters
    ----------
    asset_returns : 风险资产的日简单收益，索引 = 收益结束日。
    target_weights : 目标仓位，索引 = 决策日（第 s 天收盘已知，用于 r_{s+1}）。
        缺失时维持当前仓位不动（只随价格漂移）。
    band : 目标仓位和当前实际仓位相差小于它时不调仓。设为 0 表示每天都调到目标。
    cost_bps : 单边成本（基点），按 |Δw| 计。
    initial_weight : 第一个决策日之前的实际仓位。

    返回从第一个有有效目标仓位的收益日开始的 :class:`PositionResult`。
    """
    r = pd.Series(asset_returns, dtype=float)
    tw = pd.Series(target_weights, dtype=float).reindex(r.index)
    tw = tw.shift(1)  # 第 s 天收盘的决策 -> 第 s+1 天的收益
    first = tw.first_valid_index()
    if first is None:
        raise ValueError("target_weights 和 asset_returns 没有重叠的日期")
    r, tw = r.loc[first:], tw.loc[first:]
    rf = risk_free.reindex(r.index) if risk_free is not None else None
    if rf is not None and not np.isfinite(rf).all():
        raise ValueError("missing cash accrual")
    R, T = r.to_numpy(), tw.to_numpy()
    n = len(R)
    w = float(initial_weight)
    built = initial_weight != 0.0
    W, TO, C, NET, GROSS = (np.zeros(n) for _ in range(5))
    for i in range(n):
        tgt = T[i]
        trade = 0.0
        if np.isfinite(tgt) and abs(tgt - w) >= band - 1e-12 and (band > 0 or tgt != w):
            trade = abs(tgt - w)
            w = tgt
        cost = trade * cost_bps / 1e4
        ri = R[i] if np.isfinite(R[i]) else 0.0
        g = w * ri + (1 - w) * (rf.iloc[i] if rf is not None else 0.)
        NET[i] = (1 - cost) * (1 + g) - 1
        GROSS[i] = g
        W[i] = w
        C[i] = cost
        TO[i] = trade if built else 0.0
        if trade > 0:
            built = True
        w = w * (1 + ri) / (1 + g) if (1 + g) != 0 else w
    idx = r.index
    return PositionResult(pd.Series(NET, idx, name="net"), pd.Series(GROSS, idx, name="gross"),
                          pd.Series(W, idx, name="weight"), pd.Series(TO, idx, name="turnover"),
                          pd.Series(C, idx, name="cost"), rf)


def vol_target_weights(vol_forecast: pd.Series, target_vol: float = 0.12,
                       max_weight: float = S.MAX_WEIGHT) -> pd.Series:
    """目标仓位 = min(max_weight, target_vol / 预测波动率)；预测缺失时为 NaN。"""
    f = pd.Series(vol_forecast, dtype=float)
    w = (target_vol / f.where(f > 0)).clip(upper=max_weight)
    return w.where(f.notna())


def vol_target_returns(asset_returns: pd.Series, vol_forecast: pd.Series, target_vol: float = 0.12,
                       max_weight: float = S.MAX_WEIGHT, band: float = S.REBALANCE_BAND,
                       cost_bps: float = S.COST_BPS, risk_free: pd.Series | None = None) -> PositionResult:
    """波动率目标策略的日收益（第 3 步对比用的公共接口）。

    每天收盘：目标仓位 = min(``max_weight``, ``target_vol`` / ``vol_forecast``)，剩下持有现金；
    和当前实际仓位相差 < ``band`` 时不调；成本 ``cost_bps`` 按 |Δw| 计。

    Parameters
    ----------
    asset_returns : pd.Series
        风险资产的日简单收益，索引 = 收益结束日（例如 SPY ``adj_close.pct_change()``）。
    vol_forecast : pd.Series
        年化波动率预测（例如 0.18），索引 = 预测日（第 t 天收盘已知）。**不要**自己 shift，
        第 t 天的预测会用在 t+1 天的收益上。
    target_vol : 年化目标波动率，文档要求试 0.12 和 0.15。
    max_weight : 仓位上限，默认 1（不加杠杆）。
    band : 不调整区间，默认 0.05（5 个百分点）。
    cost_bps : 单边成本，默认 10bp。

    Returns
    -------
    PositionResult
        ``.returns``（扣成本）、``.gross``、``.weights``、``.turnover``、``.cost``，
        ``.stats(target_vol=...)`` 给出汇总指标。
    """
    w = vol_target_weights(vol_forecast, target_vol, max_weight)
    return apply_positions(asset_returns, w, band=band, cost_bps=cost_bps, risk_free=risk_free)


def buy_and_hold(asset_returns: pd.Series, start=None, weight: float = 1.0,
                 band: float = S.REBALANCE_BAND, cost_bps: float = S.COST_BPS) -> PositionResult:
    """固定仓位 ``weight``（默认 1 = 买入持有），从决策日 ``start`` 起持有。

    ``weight < 1`` 时是「同样平均仓位、不择时」的对照：漂移超过 ``band`` 才调回。
    """
    r = pd.Series(asset_returns, dtype=float)
    idx = r.index if start is None else r.index[r.index >= pd.Timestamp(start)]
    return apply_positions(r, pd.Series(weight, index=idx), band=band, cost_bps=cost_bps)
