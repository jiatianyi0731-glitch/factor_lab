"""V2 三个基准：历史波动率、EWMA、HAR。

历史波动率和 EWMA 没有参数要估计，直接输出年化波动率的水平值（第 t 天收盘已知）。
HAR 是对数实现波动率上的线性回归，系数只在每个 walk-forward 训练窗口里估计
（见 :class:`HARModel` 和 :func:`vol.models.walk_forward_vol`）：

    log RV_{t+1:t+5} = b0 + b_d log RV_t + b_w log RV_{t-4:t} + b_m log RV_{t-21:t} + e
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from vol import settings as S
from vol.data import log_returns
from vol.features import HAR_COLS
from vol.target import trailing_rv


def hist_vol(adj, window: int = S.HIST_WINDOW):
    """过去 ``window`` 天的年化实现波动率，直接当作未来 5 天的预测。"""
    return trailing_rv(log_returns(adj), window)


def ewma_vol(adj, lam: float = S.EWMA_LAMBDA, min_periods: int = 60):
    """RiskMetrics EWMA：sigma^2_t = lam * sigma^2_{t-1} + (1 - lam) * r_t^2，年化。

    递推从第一个有效收益开始；前 ``min_periods`` 天初值的影响还很大，输出 NaN。
    """
    r2 = log_returns(adj) ** 2
    s2 = r2.ewm(alpha=1 - lam, adjust=False, min_periods=min_periods).mean()
    return np.sqrt(s2 * S.ANN)


class HARModel:
    """HAR 回归（OLS），``fit(X, y)`` / ``predict(X)`` 接口和第 1 步的模型一致。

    ``X`` 里只用 ``har_d / har_w / har_m`` 三列，``y`` 是 log RV_{t+1:t+5}。
    个股时把所有股票放在一起估计同一组系数（pooled HAR）。
    """

    name = "har"
    cols = HAR_COLS

    def fit(self, X: pd.DataFrame, y: pd.Series):
        A = X[self.cols].to_numpy(dtype=float)
        b = np.asarray(y, dtype=float)
        ok = np.isfinite(A).all(axis=1) & np.isfinite(b)
        A1 = np.column_stack([np.ones(ok.sum()), A[ok]])
        self.coef_, *_ = np.linalg.lstsq(A1, b[ok], rcond=None)
        return self

    @property
    def coef(self) -> pd.Series:
        return pd.Series(self.coef_, index=["const", *self.cols])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        A = X[self.cols].to_numpy(dtype=float)
        return self.coef_[0] + A @ self.coef_[1:]
