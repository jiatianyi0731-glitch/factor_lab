"""V3 特征（V2 的 HAR 也用其中三个分量）。

每个特征一个函数，输入第 t 天及以前的数据，输出以日期（SPY）或 (date, ticker)（个股）为索引的值。
所有函数只做「向后看」的滚动/差分，第 t 天的值只依赖第 t 天收盘及以前的数据
（``tests/test_vol_features.py`` 对每个函数做未来数据测试）。

* ``har_d / har_w / har_m``：过去 1 / 5 / 22 天的对数年化实现波动率（HAR 的三个分量）
* ``abs_ret``：当天日对数收益的绝对值
* ``parkinson``：当天高低价差的 Parkinson 波动率估计（对数、年化）
* ``volume_chg``：log(当天成交量 / 近 20 天均量)
* ``neg_ret``：当天收益是否为负（1/0）
* SPY 额外：``log_vix`` = log(VIX/100)
* 个股额外：``mkt_har_w / mkt_har_m``：SPY 的 5 天 / 22 天对数实现波动率（市场整体波动）
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from vol import settings as S
from vol.data import filled_mask, log_returns
from vol.target import log_forward_rv, safe_log, trailing_rv

HAR_COLS = ["har_d", "har_w", "har_m"]
BASE_COLS = HAR_COLS + ["abs_ret", "parkinson", "volume_chg", "neg_ret"]
SPY_COLS = BASE_COLS + ["log_vix"]
STOCK_COLS = BASE_COLS + ["mkt_har_w", "mkt_har_m"]


# ----------------------------------------------------------------------------
# 单个特征（输入宽表或单列，输出同形状）
# ----------------------------------------------------------------------------
def har_component(adj, window: int):
    """过去 ``window`` 天的 log 年化实现波动率。"""
    return safe_log(trailing_rv(log_returns(adj), window))


def har_d(adj):
    return har_component(adj, S.HAR_WINDOWS[0])


def har_w(adj):
    return har_component(adj, S.HAR_WINDOWS[1])


def har_m(adj):
    return har_component(adj, S.HAR_WINDOWS[2])


def abs_ret(adj):
    return log_returns(adj).abs()


def parkinson(high, low):
    """log( sqrt( ln(H/L)^2 / (4 ln 2) * 252 ) )，只用当天的高低价。"""
    hl = np.log(high / low)
    hl = hl.where(hl >= 0)  # 数据错误（H < L）当作缺失
    return safe_log(np.sqrt(hl ** 2 / (4 * np.log(2)) * S.ANN))


def volume_chg(volume):
    v = volume.where(volume > 0)
    return np.log(v / v.rolling(S.VOLUME_WINDOW, min_periods=S.VOLUME_WINDOW).mean())


def neg_ret(adj):
    r = log_returns(adj)
    return (r < 0).astype(float).where(r.notna())


def log_vix(vix: pd.Series):
    return np.log(vix / 100.0).rename("log_vix")


# ----------------------------------------------------------------------------
# 组装
# ----------------------------------------------------------------------------
def _base(adj, high, low, volume) -> dict:
    return {"har_d": har_d(adj), "har_w": har_w(adj), "har_m": har_m(adj), "abs_ret": abs_ret(adj),
            "parkinson": parkinson(high, low), "volume_chg": volume_chg(volume), "neg_ret": neg_ret(adj)}


def build_spy_features(spy: pd.DataFrame, vix: pd.Series | None) -> pd.DataFrame:
    """SPY 特征表（日期索引）。``spy`` 是 ``Panel.spy``；``vix`` 对齐到同一日历（None 时不加）。"""
    f = _base(spy["adj_close"], spy["high"], spy["low"], spy["volume"])
    X = pd.DataFrame(f)
    if vix is not None:
        X["log_vix"] = log_vix(vix.reindex(X.index))
    X.index.name = "date"
    return X


def spy_target(spy: pd.DataFrame) -> pd.Series:
    """SPY 的 V1 目标 log RV_{t+1:t+5}。"""
    return log_forward_rv(log_returns(spy["adj_close"])).rename("y")


def stock_valid_mask(panel, mask: pd.DataFrame, window: int = S.HAR_WINDOWS[-1],
                     h: int = S.HORIZON) -> pd.DataFrame:
    """个股样本：在股票池里，且过去 ``window`` 天和未来 ``h`` 天都没有填充出来的假交易日。

    未来窗口的检查只用于决定「这一行能不能当训练/评估样本」（目标本来就要用到未来），
    不进入任何特征。
    """
    filled = filled_mask(panel).astype(float)
    past_ok = filled.rolling(window, min_periods=1).sum().eq(0)
    fut_ok = filled[::-1].rolling(h, min_periods=1).sum()[::-1].shift(-1).eq(0)
    return mask & past_ok & fut_ok


def build_stock_features(panel, spy_X: pd.DataFrame | None = None) -> pd.DataFrame:
    """个股特征的宽表字典 -> (date, ticker) 长表（不过滤样本；过滤见 :func:`stock_dataset`）。"""
    f = _base(panel.adj_close, panel.high, panel.low, panel.volume)
    spy_X = build_spy_features(panel.spy, None) if spy_X is None else spy_X
    cols = {}
    for k, w in f.items():
        cols[k] = w.stack(future_stack=True)
    X = pd.DataFrame(cols)
    X.index.names = ["date", "ticker"]
    d = X.index.get_level_values("date")
    X["mkt_har_w"] = spy_X["har_w"].reindex(d).to_numpy()
    X["mkt_har_m"] = spy_X["har_m"].reindex(d).to_numpy()
    return X[STOCK_COLS]


def stock_dataset(panel, mask: pd.DataFrame):
    """个股的 (X, y)：只保留 :func:`stock_valid_mask` 为 True 且 HAR 分量齐全的行。"""
    valid = stock_valid_mask(panel, mask)
    X = build_stock_features(panel)
    y = log_forward_rv(log_returns(panel.adj_close)).stack(future_stack=True)
    keep = valid.stack(future_stack=True).reindex(X.index).fillna(False).to_numpy(bool).copy()
    keep &= X[HAR_COLS].notna().all(axis=1).to_numpy()
    X = X[keep].astype("float32")
    y = y.reindex(X.index).rename("y")
    return X, y
