"""第 2 步实验的公共部分：数据、预测缓存、表格格式。

预测缓存在 experiments/results/preds/vol_*.parquet（不进 git），``vol_run_all --fresh`` 会先删掉。
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

import config
from data.loader import load_panel
from data.universe import universe_mask
from experiments.common import PRED_DIR, fmt_table, save  # noqa: F401  （复用第 1 步的表格和保存函数）
from vol.data import load_vix
from vol.forecast import default_splits, spy_forecasts, stock_forecasts

FIG_DIR = config.FIGURES_DIR


@lru_cache(maxsize=1)
def panel():
    return load_panel()  # 开发期：只有 HOLDOUT_START 之前的数据


@lru_cache(maxsize=1)
def vix():
    return load_vix(panel().dates)


@lru_cache(maxsize=1)
def splits():
    return default_splits(panel())


def _cached(tag: str, compute):
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    path = PRED_DIR / f"vol_{tag}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    df, info, _ = compute()
    df.to_parquet(path)
    for m, rec in info.items():
        pd.DataFrame(rec).to_csv(PRED_DIR / f"vol_{tag}_{m}_folds.csv", index=False)
    print(f"  vol_{tag}: {len(df):,} 行")
    return df


def fold_info(tag: str, model: str) -> pd.DataFrame:
    return pd.read_csv(PRED_DIR / f"vol_{tag}_{model}_folds.csv")


def spy(tag: str = "spy", vix_mode: str = "same_day", shuffle_labels: bool = False) -> pd.DataFrame:
    """SPY 预测。``vix_mode``：same_day（第 t 天收盘的 VIX）、lag1（第 t-1 天）、none（不用 VIX）。"""
    def compute():
        v = {"same_day": vix(), "lag1": vix().shift(1), "none": None}[vix_mode]
        return spy_forecasts(panel(), v, splits(), shuffle_labels=shuffle_labels)
    return _cached(tag, compute)


@lru_cache(maxsize=1)
def spy_fitted():
    """SPY 各期拟合好的模型（不缓存到磁盘，重算约 10 秒）：V5 把 HAR 系数用到选股组合上。"""
    _, info, fitted = spy_forecasts(panel(), vix(), splits())
    return fitted


def stocks() -> pd.DataFrame:
    return _cached("stocks", lambda: stock_forecasts(panel(), universe_mask(panel()), splits()))


def spy_returns() -> pd.Series:
    """SPY 日简单收益（以收益结束日为索引）。"""
    return panel().spy["adj_close"].pct_change(fill_method=None)


def pct(v, d=1):
    return "" if pd.isna(v) else f"{100 * v:.{d}f}%"


def num(v, d=3):
    return "" if pd.isna(v) else f"{v:.{d}f}"


def md_table(df: pd.DataFrame, fmt: dict | None = None, index_name: str | None = None) -> str:
    """简单 markdown 表：``fmt[col]`` 是格式化函数，默认三位小数。"""
    fmt = fmt or {}
    cols = [index_name or df.index.name or ""] + list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for idx, row in df.iterrows():
        cells = [str(idx)]
        for c in df.columns:
            v = row[c]
            f = fmt.get(c)
            cells.append(f(v) if f else (num(v) if isinstance(v, (float, np.floating)) else str(v)))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
