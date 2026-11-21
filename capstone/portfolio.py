"""选股组合的日收益（支持每两周调仓）+ 持仓篮子的事前 EWMA 波动率。

第 2 步的 ``vol.portfolio.daily_portfolio_returns`` 只支持每周调仓。这里用和第 1 步
``backtest.backtest_long_only`` 完全相同的选股规则（``_select``、同一组随机打平键、
``every`` 周才交易一次、不交易的那几周权重随价格漂移），把每个持有期拆成日收益：

* 第 k 个持有期（r_k 收盘到 r_{k+1} 收盘）开始时按目标权重持有，期内随价格漂移，不交易；
* 调仓成本在 r_k 之后的第一个交易日扣除，所以期内复利后和 ``backtest_long_only(...).returns``
  完全一致（``tests/test_capstone.py`` 检查）；
* 期初或期末价格缺失的股票，这一期收益记 0（同第 1 步）。

``baskets``（每个调仓日的持仓集合，不交易的周也有一行）交给 ``vol.portfolio.basket_vol_features``
算事前波动率：第 t 天收盘只用到第 t 天及以前的价格和第 t 天已知的持仓。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

import config
from backtest import _select, _tie_keys


@dataclass
class DailyPortfolio:
    daily: pd.Series         # 扣成本后的日收益，索引 = 收益结束日
    weekly: pd.Series        # 每个持有期的净收益（索引 = 持有期结束日），和 backtest_long_only 一致
    turnover: pd.Series      # 每个持有期开始时的单边换手（第一次建仓也在内）
    baskets: pd.DataFrame    # 调仓日 x 股票：持有期开始时的权重（最后一行 = 最后一个调仓日，沿用上一期篮子）

    @property
    def avg_turnover(self) -> float:
        """平均每周单边换手（不含第一次建仓），和第 1 步的 ``BacktestResult.avg_turnover`` 相同。"""
        return float(self.turnover.iloc[1:].mean())


def daily_long_only(pred: pd.DataFrame, adj: pd.DataFrame, rebal_dates,
                    top_frac: float = config.TOP_FRAC, cost_bps: float = config.COST_BPS,
                    every: int = 1, buffer_frac: float | None = None) -> DailyPortfolio:
    """等权只做多前 ``top_frac`` 组合的日收益。参数含义和 ``backtest_long_only`` 相同。"""
    rebal = pd.DatetimeIndex(rebal_dates)
    P = pred.reindex(index=rebal, columns=adj.columns).to_numpy(dtype=float)
    keys = _tie_keys(P.shape)
    A = adj.to_numpy(dtype=float)
    dates = adj.index
    n = adj.shape[1]
    w = np.zeros(n)
    daily, weekly, tos, rows = [], [], [], []
    for k in range(len(rebal) - 1):
        if k % every == 0:
            sel = _select(P[k], w > 0, top_frac, buffer_frac, keys[k])
            target = sel / max(sel.sum(), 1)
        else:
            target = w
        trade = np.abs(target - w).sum()
        cost = trade * cost_bps / 1e4
        i0, i1 = dates.get_loc(rebal[k]), dates.get_loc(rebal[k + 1])
        cols = np.flatnonzero(target > 0)
        sub = pd.DataFrame(A[i0:i1 + 1][:, cols])
        start, end = sub.iloc[0].to_numpy(), sub.iloc[-1].to_numpy()
        ok = np.isfinite(start) & np.isfinite(end)
        rel = (sub.ffill() / start).to_numpy().copy()
        rel[:, ~ok] = 1.0
        rel = np.nan_to_num(rel, nan=1.0)
        V = rel @ target[cols] if len(cols) else np.ones(i1 - i0 + 1)
        r = V[1:] / V[:-1] - 1.0
        r[0] = (1 - cost) * (1 + r[0]) - 1.0
        daily.append(pd.Series(r, index=dates[i0 + 1:i1 + 1]))
        gross = float(V[-1] / V[0] - 1.0)
        weekly.append((1 - cost) * (1 + gross) - 1)
        tos.append(trade / 2)
        rows.append(target.copy())
        # 漂移：和 backtest_long_only 相同（期初或期末缺价的股票收益记 0）
        Rk = np.nan_to_num(A[i1] / A[i0] - 1.0, nan=0.0)
        g = float(target @ Rk)
        w = target * (1 + Rk) / (1 + g) if (1 + g) != 0 else target
    rows.append(rows[-1] if rows else np.zeros(n))
    baskets = pd.DataFrame(rows, index=rebal, columns=adj.columns)
    return DailyPortfolio(pd.concat(daily).rename("portfolio"), pd.Series(weekly, rebal[1:], name="net"),
                          pd.Series(tos, rebal[1:], name="turnover"), baskets)


def basket_ewma(baskets: pd.DataFrame, adj: pd.DataFrame) -> pd.Series:
    """每个决策日 t 当前持仓篮子的 EWMA（λ=0.94）年化波动率，索引 = 决策日（第 2 步的同一函数）。"""
    from vol.portfolio import basket_vol_features
    f = basket_vol_features(baskets, adj)
    f = f[~f.index.duplicated(keep="first")]
    return f["ewma"]
