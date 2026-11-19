"""V1 预测目标：未来 5 个交易日的年化实现波动率。

    RV_{t+1:t+h} = sqrt( mean(r_{t+1}^2, ..., r_{t+h}^2) * 252 ),   r = 日对数收益

建模用它的对数 ``log_forward_rv``。第 t 天的目标只用到第 t 到 t+h 天的收盘价
（r_{t+1} = log(P_{t+1}/P_t)）；最后 h 天没有完整的未来窗口，目标是 NaN。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from vol import settings as S


def trailing_rv(lr, window: int, min_periods: int | None = None):
    """过去 ``window`` 天（含第 t 天）日对数收益的年化实现波动率：sqrt(mean(r^2) * 252)。

    不减均值（实现波动率的标准定义）。窗口里有 NaN 时为 NaN（除非放宽 ``min_periods``）。
    """
    mp = window if min_periods is None else min_periods
    return np.sqrt((lr ** 2).rolling(window, min_periods=mp).mean() * S.ANN)


def forward_rv(lr, h: int = S.HORIZON):
    """第 t+1 到 t+h 天的年化实现波动率（V1 目标，水平值），以 t 为索引。"""
    return trailing_rv(lr, h).shift(-h)


def safe_log(v, floor: float = S.RV_FLOOR):
    """log(max(v, floor))，NaN 保持 NaN。"""
    return np.log(np.maximum(v, floor)) if not isinstance(v, (pd.Series, pd.DataFrame)) \
        else np.log(v.clip(lower=floor))


def log_forward_rv(lr, h: int = S.HORIZON):
    """V1 建模目标：log RV_{t+1:t+h}（下限 ``RV_FLOOR``）。"""
    return safe_log(forward_rv(lr, h))
