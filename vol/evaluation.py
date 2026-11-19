"""V4 评估：对数 MSE、QLIKE、Mincer–Zarnowitz 回归、Diebold–Mariano 检验。

约定：``y_log`` 是实际的 log RV_{t+1:t+5}；``f_log`` 是对数波动率预测（对数 MSE 用）；
``f_var`` 是年化方差预测（QLIKE 用；HAR/LightGBM 是 c * exp(2 * log_pred)，
历史波动率/EWMA 是预测值的平方）。

    QLIKE = s2 / h - log(s2 / h) - 1,   s2 = 实际方差, h = 方差预测     （>= 0，预测完美时为 0）

目标是 5 天重叠的，日度损失序列有自相关，所以 t 统计量都用 Newey–West 标准误
（默认滞后 = 2 * 5 天）。个股先对每天的横截面求平均，再在时间维度上做 Newey–West。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

NW_LAGS = 10


def mse_log(y_log, f_log) -> np.ndarray:
    return (np.asarray(y_log, float) - np.asarray(f_log, float)) ** 2


def qlike(y_log, f_var) -> np.ndarray:
    ratio = np.exp(2 * np.asarray(y_log, float)) / np.asarray(f_var, float)
    return ratio - np.log(ratio) - 1.0


def newey_west_se(X: np.ndarray, resid: np.ndarray, lags: int = NW_LAGS) -> np.ndarray:
    """OLS 系数的 Newey–West（Bartlett 核）标准误。"""
    X = np.asarray(X, float)
    u = np.asarray(resid, float)[:, None] * X
    S = u.T @ u
    for l in range(1, lags + 1):
        w = 1 - l / (lags + 1)
        G = u[l:].T @ u[:-l]
        S += w * (G + G.T)
    XtX_inv = np.linalg.inv(X.T @ X)
    V = XtX_inv @ S @ XtX_inv
    return np.sqrt(np.diag(V))


def mean_nw_t(x, lags: int = NW_LAGS) -> tuple[float, float]:
    """均值和它的 Newey–West t 统计量。"""
    x = np.asarray(pd.Series(x).dropna(), float)
    X = np.ones((len(x), 1))
    m = x.mean()
    se = newey_west_se(X, x - m, lags)[0]
    return float(m), float(m / se) if se > 0 else np.nan


def mincer_zarnowitz(actual, forecast, lags: int = NW_LAGS) -> dict:
    """actual = a + b * forecast + e。返回 a、b、它们的 NW 标准误、R²，以及 b=1 的 t 统计量。

    ``actual`` / ``forecast`` 按时间排序（个股时传每天横截面平均之前的原始值也可以，
    但标准误只对单一时间序列有意义）。
    """
    a = np.asarray(actual, float)
    f = np.asarray(forecast, float)
    ok = np.isfinite(a) & np.isfinite(f)
    a, f = a[ok], f[ok]
    X = np.column_stack([np.ones(len(f)), f])
    beta, *_ = np.linalg.lstsq(X, a, rcond=None)
    resid = a - X @ beta
    se = newey_west_se(X, resid, lags)
    r2 = 1 - resid.var() / a.var()
    return {"a": beta[0], "b": beta[1], "se_a": se[0], "se_b": se[1],
            "t_b_eq_1": (beta[1] - 1) / se[1], "r2": r2, "n": int(len(a))}


def daily_mean(x: pd.Series) -> pd.Series:
    """(date, ticker) 或 date 索引的序列 -> 每天的平均值（时间序列）。"""
    if isinstance(x.index, pd.MultiIndex):
        return x.groupby(level="date").mean()
    return x


def loss_table(y_log: pd.Series, forecasts: dict[str, tuple[pd.Series, pd.Series]],
               benchmark: str = "HAR") -> pd.DataFrame:
    """每个预测的平均 MSE(log)、QLIKE，相对 ``benchmark`` 的改进百分比和 DM t 统计量。

    ``forecasts[name] = (f_log, f_var)``，索引和 ``y_log`` 相同。只在所有预测都非缺失的
    共同样本上比较。DM t > 0 表示该预测的损失显著低于基准。
    """
    df = pd.DataFrame({"y": y_log})
    for n, (fl, fv) in forecasts.items():
        df[f"{n}|log"] = fl
        df[f"{n}|var"] = fv
    df = df.dropna()
    losses = {}
    for n in forecasts:
        losses[n] = {"MSE": pd.Series(mse_log(df["y"], df[f"{n}|log"]), index=df.index),
                     "QLIKE": pd.Series(qlike(df["y"], df[f"{n}|var"]), index=df.index)}
    rows = {}
    for n in forecasts:
        row = {}
        for m in ("MSE", "QLIKE"):
            mean = losses[n][m].mean()
            base = losses[benchmark][m].mean()
            row[m] = mean
            row[f"{m} 相对 HAR"] = (base - mean) / base
            if n != benchmark:
                diff = daily_mean(losses[benchmark][m] - losses[n][m])
                row[f"{m} DM t"] = mean_nw_t(diff)[1]
            else:
                row[f"{m} DM t"] = np.nan
        rows[n] = row
    out = pd.DataFrame(rows).T
    out.attrs["n"] = len(df)
    return out[["MSE", "MSE 相对 HAR", "MSE DM t", "QLIKE", "QLIKE 相对 HAR", "QLIKE DM t"]]
