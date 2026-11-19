"""R1 输入：SPY 日对数收益和 20 天实现波动率的对数。

第 t 天的两个观测值只用到第 t 天收盘及以前的价格。标准化参数（均值、标准差）只从训练窗口计算，
见 :class:`Scaler`。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from regime import settings

COLUMNS = ("ret", "log_rv")


def log_returns(adj_close: pd.Series) -> pd.Series:
    """日对数收益 log(P_t / P_{t-1})。"""
    p = pd.Series(adj_close, dtype="float64")
    return np.log(p / p.shift(1)).rename("ret")


def realized_vol(ret: pd.Series, window: int = settings.RV_WINDOW) -> pd.Series:
    """过去 ``window`` 天（含当天）日对数收益的实现波动率：平方均值开方，乘 √252 年化。"""
    rv = np.sqrt((ret ** 2).rolling(window, min_periods=window).mean() * settings.TRADING_DAYS)
    return rv.rename("rv")


def observations(adj_close: pd.Series, window: int = settings.RV_WINDOW) -> pd.DataFrame:
    """每天两个观测值：``ret``（日对数收益）和 ``log_rv``（20 天实现波动率的对数）。

    前 ``window`` 天没有完整的波动率，被去掉。
    """
    ret = log_returns(adj_close)
    rv = realized_vol(ret, window)
    obs = pd.DataFrame({"ret": ret, "log_rv": np.log(rv)})
    return obs.replace([np.inf, -np.inf], np.nan).dropna()


@dataclass(frozen=True)
class Scaler:
    """列标准化。只能用训练窗口的数据 :meth:`fit`，再 :meth:`transform` 任意日期。"""

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, obs_train: pd.DataFrame) -> "Scaler":
        x = np.asarray(obs_train, dtype="float64")
        return cls(mean=x.mean(axis=0), std=x.std(axis=0, ddof=0))

    def transform(self, obs: pd.DataFrame) -> np.ndarray:
        return (np.asarray(obs, dtype="float64") - self.mean) / self.std
