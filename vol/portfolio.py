"""把第 1 步的周度选股组合拆成日收益，并给出「当前持仓篮子」的事前波动率特征。

第 1 步的 ``backtest.backtest_long_only`` 只给周度收益；波动率目标要按天调仓位，所以这里
用同样的选股规则（``backtest._select``、同一组随机打平键）重建每周的持仓，再算日收益：

* 第 k 周（调仓日 r_k 收盘到 r_{k+1} 收盘）等权买入，周内随价格漂移，不再交易；
* 第 1 步的调仓成本在 r_k 之后的第一个交易日扣除，所以日收益在每周内复利后和
  ``backtest_long_only(...).returns`` 完全一致（``tests/test_vol_targeting.py`` 检查）。

事前波动率：第 t 天收盘（r_k <= t < r_{k+1}）持有的是第 k 周的篮子 S_k，用 S_k 里的股票
**过去**的日收益（等权平均）算出篮子在第 t 天及以前的实现波动率，作为预测的输入。
这只用到第 t 天及以前的价格和第 t 天已知的持仓。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
from backtest import _select, _tie_keys, backtest_long_only
from vol import settings as S
from vol.baselines import HARModel
from vol.features import HAR_COLS
from vol.target import safe_log, trailing_rv

HISTORY_DAYS = 130  # 篮子历史收益的长度（EWMA 收敛需要 ~100 天）


def weekly_targets(pred: pd.DataFrame, adj: pd.DataFrame, rebal_dates,
                   top_frac: float = config.TOP_FRAC) -> pd.DataFrame:
    """每个调仓日（最后一个除外）的目标权重（rebal x ticker），选股规则与第 1 步每周调仓版相同。"""
    rebal = pd.DatetimeIndex(rebal_dates)
    P = pred.reindex(index=rebal, columns=adj.columns).to_numpy(dtype=float)
    keys = _tie_keys(P.shape)
    held = np.zeros(adj.shape[1], dtype=bool)
    rows = []
    for k in range(len(rebal) - 1):
        sel = _select(P[k], held, top_frac, None, keys[k])
        rows.append(sel / max(sel.sum(), 1))
    return pd.DataFrame(rows, index=rebal[:-1], columns=adj.columns)


def daily_portfolio_returns(pred: pd.DataFrame, adj: pd.DataFrame, rebal_dates,
                            cost_bps: float = config.COST_BPS, top_frac: float = config.TOP_FRAC):
    """第 1 步每周调仓、只做多前 10% 组合的日收益（扣第 1 步的调仓成本）。

    返回 ``(daily_net, targets, weekly)``：``daily_net`` 以收益结束日为索引；``targets`` 是
    :func:`weekly_targets`；``weekly`` 是第 1 步 ``backtest_long_only`` 的结果（用来核对）。
    """
    rebal = pd.DatetimeIndex(rebal_dates)
    weekly = backtest_long_only(pred, adj, rebal, top_frac=top_frac, cost_bps=cost_bps)
    targets = weekly_targets(pred, adj, rebal, top_frac)
    cost = weekly.turnover.to_numpy() * 2 * cost_bps / 1e4  # turnover = 单边 = 成交额 / 2
    dates = adj.index
    out = []
    for k in range(len(rebal) - 1):
        i0, i1 = dates.get_loc(rebal[k]), dates.get_loc(rebal[k + 1])
        w = targets.iloc[k]
        cols = w.index[w.to_numpy() > 0]
        a = adj.iloc[i0:i1 + 1][cols]
        end_ok = a.iloc[-1].notna() & a.iloc[0].notna()
        rel = (a.ffill() / a.iloc[0]).where(end_ok, 1.0, axis=1).fillna(1.0)  # 周末价格缺失 -> 收益记 0（同第 1 步）
        V = rel.to_numpy() @ w[cols].to_numpy()
        r = V[1:] / V[:-1] - 1.0
        r[0] = (1 - cost[k]) * (1 + r[0]) - 1.0
        out.append(pd.Series(r, index=dates[i0 + 1:i1 + 1]))
    return pd.concat(out).rename("portfolio"), targets, weekly


def basket_vol_features(targets: pd.DataFrame, adj: pd.DataFrame, history: int = HISTORY_DAYS) -> pd.DataFrame:
    """每个决策日 t 当前持仓篮子的事前波动率输入（t 为索引）。

    列：``hist``（20 天 RV）、``ewma``（λ=0.94）、``har_d / har_w / har_m``（对数 RV）。
    """
    ret = adj.pct_change(fill_method=None)
    dates = adj.index
    rebal = targets.index
    rows = []
    for k in range(len(rebal)):
        i0 = dates.get_loc(rebal[k])
        i1 = dates.get_loc(rebal[k + 1]) if k + 1 < len(rebal) else i0 + 1
        cols = targets.columns[targets.iloc[k].to_numpy() > 0]
        lo = max(0, i0 - history)
        br = ret.iloc[lo:i1][cols].mean(axis=1)  # 只用到 i1-1（< r_{k+1}）为止
        lr = np.log1p(br)
        hist = trailing_rv(lr, S.HIST_WINDOW)
        ewma = np.sqrt((lr ** 2).ewm(alpha=1 - S.EWMA_LAMBDA, adjust=False).mean() * S.ANN)
        f = pd.DataFrame({"hist": hist, "ewma": ewma,
                          "har_d": safe_log(trailing_rv(lr, S.HAR_WINDOWS[0])),
                          "har_w": safe_log(trailing_rv(lr, S.HAR_WINDOWS[1])),
                          "har_m": safe_log(trailing_rv(lr, S.HAR_WINDOWS[2]))})
        rows.append(f.iloc[i0 - lo:])  # 只保留 r_k <= t < r_{k+1}
    return pd.concat(rows)


def basket_har_forecast(feats: pd.DataFrame, fitted_har: list, splits) -> pd.Series:
    """把每个划分里在 SPY 上估计的 HAR（含方差缩放）用到篮子的 HAR 分量上，得到年化波动率预测。

    第 t 天用的是测试期包含 t 的那一期的系数，这些系数只用该期训练窗口的 SPY 数据估计。
    """
    out = pd.Series(np.nan, index=feats.index, name="har")
    for model, (_, te) in zip(fitted_har, splits):
        m = feats.index.isin(pd.DatetimeIndex(te))
        if not m.any():
            continue
        p = model.predict(feats.loc[m, HAR_COLS])
        out[m] = np.exp(p) * np.sqrt(model.var_scale_)
    return out
