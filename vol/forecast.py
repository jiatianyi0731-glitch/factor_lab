"""把 V1–V3 串起来：在第 1 步的 walk-forward 划分上生成 SPY 和个股的样本外波动率预测。

    from vol.forecast import spy_forecasts, stock_forecasts
    F, info, fitted = spy_forecasts(panel, vix)
    F[["y", "har_log", "har_vol", "lgbm_vol"]]

返回的 DataFrame 只含测试期（全部早于 ``HOLDOUT_START``），列：

* ``y``：实际的 log RV_{t+1:t+5}
* ``{m}_log``：对数波动率预测（对数 MSE 用）
* ``{m}_vol``：年化波动率预测（V5 仓位用），``{m}_var = {m}_vol ** 2``（QLIKE 用）

``m`` ∈ hist（20 天历史波动率）、ewma、har、lgbm、har_lgbm（HAR 打底 + LightGBM 拟合残差）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
from cv import walk_forward_splits
from vol import settings as S
from vol.baselines import HARModel, ewma_vol, hist_vol
from vol.features import build_spy_features, spy_target, stock_dataset
from vol.models import har_lgbm_spy, har_lgbm_stock, lgbm_spy, lgbm_stock, walk_forward_vol
from vol.target import safe_log

MODEL_NAMES = ["hist", "ewma", "har", "lgbm", "har_lgbm"]
MODEL_LABELS = {"hist": "历史波动率（20 天）", "ewma": "EWMA（λ=0.94）", "har": "HAR", "lgbm": "LightGBM",
                "har_lgbm": "HAR + LightGBM 残差"}


def default_splits(panel, holdout: bool = False):
    """和第 1 步完全相同的划分：``panel.dates[252:]`` 上的 5 年滚动训练 / 6 个月测试 / 隔 5 天。"""
    dates = panel.dates[config.FEATURE_WARMUP_DAYS:]
    if holdout:
        return walk_forward_splits(dates, test_start=config.HOLDOUT_START, test_end=None)
    return walk_forward_splits(dates)


def _test_index(index, splits) -> pd.Index:
    test = pd.DatetimeIndex(np.concatenate([np.asarray(te) for _, te in splits]))
    d = pd.DatetimeIndex(index.get_level_values(0))
    return index[d.isin(test)]


def _direct(out: pd.DataFrame, name: str, vol: pd.Series):
    out[f"{name}_vol"] = vol.reindex(out.index).to_numpy()
    out[f"{name}_log"] = safe_log(out[f"{name}_vol"])
    out[f"{name}_var"] = out[f"{name}_vol"] ** 2


def _fitted(out: pd.DataFrame, name: str, pred: pd.DataFrame):
    p = pred.reindex(out.index)
    out[f"{name}_log"] = p["log_pred"].to_numpy()
    out[f"{name}_vol"] = p["vol_pred"].to_numpy()
    out[f"{name}_var"] = out[f"{name}_vol"] ** 2


def spy_forecasts(panel, vix: pd.Series | None, splits=None, shuffle_labels: bool = False,
                  verbose: bool = False):
    """SPY 的四个预测。``vix`` 对齐到 ``panel.dates``（``vol.data.load_vix(panel.dates)``）。"""
    splits = splits if splits is not None else default_splits(panel)
    X = build_spy_features(panel.spy, vix)
    y = spy_target(panel.spy)
    out = pd.DataFrame({"y": y.reindex(_test_index(X.index, splits))})
    adj = panel.spy["adj_close"]
    _direct(out, "hist", hist_vol(adj))
    _direct(out, "ewma", ewma_vol(adj))
    info, fitted = {}, {}
    for name, make in (("har", HARModel), ("lgbm", lgbm_spy), ("har_lgbm", har_lgbm_spy)):
        pred, info[name], fitted[name] = walk_forward_vol(make, X, y, splits, shuffle_labels=shuffle_labels,
                                                          verbose=verbose)
        _fitted(out, name, pred)
    return out, info, fitted


def stock_forecasts(panel, mask: pd.DataFrame, splits=None, lgbm_train_every: int = 1,
                    verbose: bool = False):
    """个股（面板）的四个预测；HAR 和 LightGBM 都是所有股票共用一个模型（pooled）。"""
    splits = splits if splits is not None else default_splits(panel)
    X, y = stock_dataset(panel, mask)
    idx = _test_index(X.index, splits)
    out = pd.DataFrame({"y": y.reindex(idx)})
    for name, fn in (("hist", hist_vol), ("ewma", ewma_vol)):
        v = fn(panel.adj_close).stack(future_stack=True)
        _direct(out, name, v)
    info, fitted = {}, {}
    for name, make, every in (("har", HARModel, 1), ("lgbm", lgbm_stock, lgbm_train_every),
                              ("har_lgbm", har_lgbm_stock, lgbm_train_every)):
        pred, info[name], fitted[name] = walk_forward_vol(make, X, y, splits, train_every=every,
                                                          verbose=verbose)
        _fitted(out, name, pred)
    return out, info, fitted
