"""调仓日的选股：特征 -> LightGBM -> 前 10% 等权。

全部用第 1 步和收尾的原函数：``features.build_features``、``labels.make_labels``、
``data.universe.universe_mask``、``cv.walk_forward_splits``、``models.LGBMModel``（参数 ``config.LGBM_PARAMS``）。

* 股票池：调仓日 t 当时的成分股（:meth:`paper.universe.SnapshotStore.members_asof`），在 t 有价格的才算。
  和第 1 步一样，训练窗口里也用同一份名单（训练只用过去的数据，所以对前向检验没有影响）。
* 训练：每 6 个月一个「模型期」，从起点 2026-11-23 开始滚动；每期第一个调仓日训练一次，
  训练窗口 = ``walk_forward_splits(test_start=t)``：t 之前 5 年，最后一个训练日和 t 之间隔 5 个交易日
  （5 天标签不会用到 t 以后的价格）。模型文本存进 ``paper/models/``，哈希写进账本，同一期后面的调仓日直接读它。
* 只用 ``Market.asof(t)``，也就是 t 及以前的价格。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import config
from capstone import spec
from cv import walk_forward_splits
from data.universe import universe_mask
from features import build_features
from labels import make_labels
from paper import frozen


class LGBMBackend:
    """真正用的模型：``models.LGBMModel``（第 1 步，参数不变）。"""

    name = "lgbm"

    def fit(self, X, y):
        from models import LGBMModel
        m = LGBMModel().fit(X, y)
        return m.model_.model_to_string(), {"best_iteration": int(m.best_iteration_)}

    def predictor(self, text: str):
        import lightgbm as lgb
        return lgb.Booster(model_str=text)


def block_start(d, forward_start=None) -> pd.Timestamp:
    """d 所在的模型期的开始日（起点 + 6 个月 × k）。"""
    d = pd.Timestamp(d)
    s = pd.Timestamp(forward_start or frozen.FORWARD_START)
    if d < s:
        return s
    while s + pd.DateOffset(months=frozen.MODEL_BLOCK_MONTHS) <= d:
        s += pd.DateOffset(months=frozen.MODEL_BLOCK_MONTHS)
    return s


def dataset_asof(panel, members, t):
    """t 及以前的特征和标签（标签只在训练时用，t 附近的标签本来就是 NaN）。"""
    t = pd.Timestamp(t)
    assert panel.dates.max() == t, "面板必须截到调仓日"
    mask = universe_mask(panel, members)
    X = build_features(panel, mask)
    y = make_labels(panel, mask).reindex(X.index)
    return X, y


def train_split(panel, t):
    model_dates = panel.dates[config.FEATURE_WARMUP_DAYS:]
    splits = walk_forward_splits(model_dates, train_years=spec.TRAIN_YEARS, test_start=t, test_end=None)
    assert len(splits) == 1 and list(splits[0][1]) == [pd.Timestamp(t)], splits
    return splits[0][0]


@dataclass
class ModelFile:
    block: str
    path: Path
    meta: dict


class ModelStore:
    def __init__(self, root, backend, forward_start=None):
        self.dir = Path(root) / "models"
        self.backend = backend
        self.forward_start = forward_start

    def _paths(self, block):
        stem = f"{self.backend.name}_{pd.Timestamp(block).date()}"
        return self.dir / f"{stem}.txt", self.dir / f"{stem}.json"

    def get_or_train(self, panel, members, t, X=None, y=None) -> tuple[str, dict]:
        """t 所在模型期的模型（文本）和说明；这一期还没有模型就用 t 及以前的数据训练一个。"""
        block = block_start(t, self.forward_start)
        txt, meta_p = self._paths(block)
        if txt.exists():
            text = txt.read_text()
            meta = json.loads(meta_p.read_text())
            if hashlib.sha256(text.encode()).hexdigest() != meta["sha256"]:
                raise RuntimeError(f"{txt} 的内容和登记的哈希对不上")
            return text, {**meta, "trained_now": False}
        if X is None:
            X, y = dataset_asof(panel, members, t)
        tr = train_split(panel, t)
        dates = X.index.get_level_values("date")
        tri = dates.isin(tr) & y.notna().to_numpy()
        assert dates[tri].max() < pd.Timestamp(t)
        text, info = self.backend.fit(X[tri], y[tri])
        meta = {"block_start": str(block.date()), "trained_on": str(pd.Timestamp(t).date()),
                "train_start": str(tr[0].date()), "train_end": str(tr[-1].date()),
                "n_train": int(tri.sum()), "backend": self.backend.name, **info,
                "file": str(txt.relative_to(self.dir.parent)),
                "sha256": hashlib.sha256(text.encode()).hexdigest()}
        self.dir.mkdir(parents=True, exist_ok=True)
        txt.write_text(text)
        meta_p.write_text(json.dumps(meta, ensure_ascii=False, indent=1, sort_keys=True) + "\n")
        return text, {**meta, "trained_now": True}

    def files(self, block) -> list[Path]:
        return list(self._paths(block))


def tie_key(t, ticker: str) -> float:
    h = hashlib.sha256(f"{config.SEED}|{pd.Timestamp(t).date()}|{ticker}".encode()).hexdigest()
    return int(h[:15], 16) / 16 ** 15


def select_top(scores: pd.Series, t, top_frac: float = frozen.MAIN.top_frac) -> list[str]:
    """前 ``top_frac`` 的股票（个数 = max(1, round(top_frac × 有预测的股票数))，和第 1 步 ``_select`` 相同）。

    预测相同时按 :func:`tie_key` 排（第 1 步按位置用随机数打平，前向检验的股票池每次都不一样，所以改用
    日期 + 代码的哈希，结果同样和代码的字母顺序无关）。
    """
    s = scores.dropna()
    n_top = max(1, int(round(top_frac * len(s))))
    keys = np.array([tie_key(t, k) for k in s.index])
    order = np.lexsort((keys, -s.to_numpy()))
    return sorted(s.index[order[:n_top]])


def score_asof(store: ModelStore, panel, members, t) -> tuple[pd.Series, dict]:
    """调仓日 t 每只股票的预测（只用 t 及以前的数据）。"""
    X, y = dataset_asof(panel, members, t)
    text, meta = store.get_or_train(panel, members, t, X, y)
    Xt = X.xs(pd.Timestamp(t), level="date")
    pred = store.backend.predictor(text).predict(Xt)
    return pd.Series(np.asarray(pred, dtype=float), index=Xt.index, name="score").sort_index(), meta
