"""V3 LightGBM，以及把模型跑在 walk-forward 划分上的循环（HAR 和 LightGBM 共用）。

两点约定：

1. 模型都在对数波动率上训练，``log_pred`` 是 E[log RV] 的预测，对数 MSE 直接用它。
2. 对数模型取 exp 得到的是中位数，会系统性低估方差（QLIKE 对低估惩罚很重）。所以每个
   训练窗口里再估计一个方差缩放因子 ``c``：先在训练窗口前 80% 上拟合，在最后 20%
   （隔 5 天）上算 c = mean(RV^2 / exp(2 * log_pred))，这正是使验证集 QLIKE 最小的缩放；
   再用整个训练窗口重新拟合。方差预测 = c * exp(2 * log_pred)，波动率预测 = sqrt(方差预测)。
   测试期的数据完全不参与。
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

import config
from cv import train_valid_split
from models import LGBMModel
from vol import settings as S


def _dates(X) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(X.index.get_level_values(0))


def lgbm_spy() -> LGBMModel:
    """SPY 用的小 LightGBM（第 1 步的 ``models.LGBMModel``，叶子更小，见 ``vol.settings``）。"""
    return LGBMModel(params=S.LGBM_PARAMS_SPY, n_jobs=S.N_JOBS)


def lgbm_stock() -> LGBMModel:
    """个股面板用的 LightGBM（第 1 步的设定）。"""
    return LGBMModel(params=S.LGBM_PARAMS_STOCK, n_jobs=S.N_JOBS)


class HARBoost:
    """HAR 打底、LightGBM 拟合 HAR 残差：预测 = HAR(X) + LightGBM(X)。

    对 L2 目标，这等价于把 HAR 预测当作 LightGBM 的初始值（init_score）。早停只留下很少几轮时
    预测自动退回 HAR，而不是退回训练窗口的均值；波动率超出训练范围时由线性的 HAR 部分外推。
    （这个变体是在看到纯 LightGBM 在 2020–2022 年的失效方式之后加的，见 vol/README.md。）
    """

    name = "har_lgbm"

    def __init__(self, make_lgbm: Callable[[], object]):
        self.make_lgbm = make_lgbm

    def fit(self, X, y):
        from vol.baselines import HARModel

        self.har_ = HARModel().fit(X, y)
        resid = y - self.har_.predict(X)
        ok = np.isfinite(resid.to_numpy(float))
        self.lgbm_ = self.make_lgbm().fit(X[ok], resid[ok])
        self.best_iteration_ = self.lgbm_.best_iteration_
        return self

    def predict(self, X) -> np.ndarray:
        return self.har_.predict(X) + np.asarray(self.lgbm_.predict(X), float)


def har_lgbm_spy() -> HARBoost:
    return HARBoost(lgbm_spy)


def har_lgbm_stock() -> HARBoost:
    return HARBoost(lgbm_stock)


def variance_scale(y_log: np.ndarray, p_log: np.ndarray) -> float:
    """c = mean( exp(2y) / exp(2p) )：使 QLIKE 最小的方差缩放因子。"""
    ok = np.isfinite(y_log) & np.isfinite(p_log)
    return float(np.mean(np.exp(2 * (y_log[ok] - p_log[ok]))))


class Calibrated:
    """包一层：在训练窗口内部估计方差缩放因子 ``var_scale_``，然后在整个窗口上重新拟合。"""

    def __init__(self, make_model: Callable[[], object], valid_frac: float = config.VALID_FRAC,
                 embargo_days: int = config.EMBARGO_DAYS):
        self.make_model = make_model
        self.valid_frac = valid_frac
        self.embargo_days = embargo_days

    def fit(self, X, y):
        d = _dates(X)
        fit_d, val_d = train_valid_split(d.unique(), self.valid_frac, self.embargo_days)
        fi, vi = d.isin(fit_d), d.isin(val_d)
        m0 = self.make_model().fit(X[fi], y[fi])
        self.var_scale_ = variance_scale(y[vi].to_numpy(float), np.asarray(m0.predict(X[vi]), float))
        self.model_ = self.make_model().fit(X, y)
        return self

    def predict(self, X) -> np.ndarray:
        return np.asarray(self.model_.predict(X), dtype=float)


def walk_forward_vol(make_model: Callable[[], object], X: pd.DataFrame, y: pd.Series, splits,
                     shuffle_labels: bool = False, seed: int = config.SEED,
                     train_every: int = 1, verbose: bool = False):
    """在 ``cv.walk_forward_splits`` 的每个划分上训练一个新模型并预测测试期。

    和第 1 步的 ``models.walk_forward_predict`` 用法相同，区别是额外返回每期的方差缩放因子。
    ``X`` 的索引可以是日期（SPY）或 (date, ticker)（个股）。训练行 = 训练日期里目标非缺失的行；
    ``train_every=k`` 时训练只用每 k 个交易日中的一天（个股提速用，目标本来就 5 天重叠）。
    ``shuffle_labels=True`` 是安慰剂：训练目标在训练窗口内随机打乱。

    返回 ``(pred, info, fitted)``：``pred`` 是 DataFrame，列为 ``log_pred``、``vol_pred``（年化，
    已乘 sqrt(c)）、``var_scale``、``fold``；``info`` 每期一个 dict；``fitted`` 是每期的
    :class:`Calibrated` 模型（第 V5 步把 SPY 的 HAR 系数用到选股组合上）。
    """
    d = _dates(X)
    yy = y.reindex(X.index)
    preds, info, fitted = [], [], []
    for k, (tr, te) in enumerate(splits):
        tr_dates = pd.DatetimeIndex(tr)[::train_every] if train_every > 1 else tr
        tri = d.isin(tr_dates) & yy.notna().to_numpy()
        tei = d.isin(te)
        ytr = yy[tri]
        if shuffle_labels:
            rng = np.random.default_rng(seed + k)
            ytr = pd.Series(rng.permutation(ytr.to_numpy()), index=ytr.index, name=ytr.name)
        model = Calibrated(make_model).fit(X[tri], ytr)
        p = model.predict(X[tei])
        out = pd.DataFrame({"log_pred": p, "vol_pred": np.exp(p) * np.sqrt(model.var_scale_),
                            "var_scale": model.var_scale_, "fold": k}, index=X.index[tei])
        preds.append(out)
        rec = {"fold": k, "train_start": tr[0], "train_end": tr[-1], "test_start": te[0],
               "test_end": te[-1], "n_train": int(tri.sum()), "n_test": int(tei.sum()),
               "var_scale": model.var_scale_}
        inner = model.model_
        if hasattr(inner, "coef_") and not hasattr(inner, "model_"):
            rec.update({f"b_{n}": v for n, v in inner.coef.items()})
        if hasattr(inner, "best_iteration_"):
            rec["best_iteration"] = inner.best_iteration_
        info.append(rec)
        fitted.append(model)
        if verbose:
            print({k_: (v.date() if isinstance(v, pd.Timestamp) else (round(v, 4) if isinstance(v, float) else v))
                   for k_, v in rec.items()}, flush=True)
    return pd.concat(preds).sort_index(), info, fitted
