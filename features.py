"""S2: price/volume features.

Each public feature function takes a :class:`data.loader.Panel` and returns a
``pd.Series`` indexed by ``(date, ticker)``.  Every value at date t uses only
prices/volumes at dates <= t (verified by ``tests/test_features.py``).

:func:`build_features` computes all of them, restricts to the universe and
normalises each one cross-sectionally per date to a rank in (0, 1).
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# wide (date x ticker) implementations
# ---------------------------------------------------------------------------


def _ret(adj: pd.DataFrame, n: int, skip: int = 0) -> pd.DataFrame:
    """Return from close t-n to close t-skip."""
    return adj.shift(skip) / adj.shift(n) - 1.0


def _logret(adj: pd.DataFrame) -> pd.DataFrame:
    return np.log(adj).diff()


def _vol(adj: pd.DataFrame, window: int) -> pd.DataFrame:
    return _logret(adj).rolling(window).std() * np.sqrt(252)


def _volume_ratio(volume: pd.DataFrame) -> pd.DataFrame:
    r = volume.rolling(20).mean() / volume.rolling(120).mean()
    return r.replace([np.inf, -np.inf], np.nan)


def _dist_52w_high(adj: pd.DataFrame) -> pd.DataFrame:
    return adj / adj.rolling(252).max() - 1.0


WIDE_FEATURES: dict[str, Callable] = {
    "ret_1m": lambda p: _ret(p.adj_close, 21),
    "ret_3m": lambda p: _ret(p.adj_close, 63),
    "mom_12_1": lambda p: _ret(p.adj_close, 252, skip=21),  # 252-day return excluding the last 21 days
    "ret_1w": lambda p: _ret(p.adj_close, 5),                # short-term reversal
    "vol_20": lambda p: _vol(p.adj_close, 20),
    "vol_60": lambda p: _vol(p.adj_close, 60),
    "volume_ratio": lambda p: _volume_ratio(p.volume),       # 20d mean volume / 120d mean volume
    "dist_52w_high": lambda p: _dist_52w_high(p.adj_close),  # <= 0
}
FEATURE_NAMES = list(WIDE_FEATURES)


def _long(wide: pd.DataFrame, name: str) -> pd.Series:
    s = wide.stack(future_stack=True)
    s.index.names = ["date", "ticker"]
    return s.rename(name)


# ---------------------------------------------------------------------------
# public one-function-per-feature API: Panel -> Series[(date, ticker)]
# ---------------------------------------------------------------------------


def ret_1m(panel) -> pd.Series:
    """21-trading-day return."""
    return _long(WIDE_FEATURES["ret_1m"](panel), "ret_1m")


def ret_3m(panel) -> pd.Series:
    """63-trading-day return."""
    return _long(WIDE_FEATURES["ret_3m"](panel), "ret_3m")


def mom_12_1(panel) -> pd.Series:
    """12-1 momentum: return from t-252 to t-21."""
    return _long(WIDE_FEATURES["mom_12_1"](panel), "mom_12_1")


def ret_1w(panel) -> pd.Series:
    """5-trading-day return (short-term reversal)."""
    return _long(WIDE_FEATURES["ret_1w"](panel), "ret_1w")


def vol_20(panel) -> pd.Series:
    """Annualised std of daily log returns over 20 days."""
    return _long(WIDE_FEATURES["vol_20"](panel), "vol_20")


def vol_60(panel) -> pd.Series:
    """Annualised std of daily log returns over 60 days."""
    return _long(WIDE_FEATURES["vol_60"](panel), "vol_60")


def volume_ratio(panel) -> pd.Series:
    """Mean volume over 20 days / mean volume over 120 days."""
    return _long(WIDE_FEATURES["volume_ratio"](panel), "volume_ratio")


def dist_52w_high(panel) -> pd.Series:
    """Adjusted close / 252-day max adjusted close - 1."""
    return _long(WIDE_FEATURES["dist_52w_high"](panel), "dist_52w_high")


# ---------------------------------------------------------------------------
# normalisation + assembly
# ---------------------------------------------------------------------------


def cross_sectional_rank(wide: pd.DataFrame, mask: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per-date rank of each column mapped to (0, 1): (rank - 0.5) / n_valid.

    Values outside ``mask`` are ignored (NaN) and do not affect the ranks.
    """
    if mask is not None:
        wide = wide.where(mask)
    r = wide.rank(axis=1, method="average")
    n = r.notna().sum(axis=1)
    return r.sub(0.5).div(n.replace(0, np.nan), axis=0)


def raw_features(panel) -> dict[str, pd.DataFrame]:
    """All features as un-normalised wide frames."""
    return {name: f(panel) for name, f in WIDE_FEATURES.items()}


def build_features(panel, mask: pd.DataFrame, normalize: bool = True,
                   names: list[str] | None = None) -> pd.DataFrame:
    """Feature matrix X indexed by (date, ticker), one column per feature.

    Only rows inside ``mask`` (the universe) are returned.  With
    ``normalize=True`` each feature is ranked cross-sectionally to (0, 1).
    Missing values stay NaN (models decide how to handle them).
    """
    names = names or FEATURE_NAMES
    cols = {}
    for name in names:
        w = WIDE_FEATURES[name](panel)
        w = cross_sectional_rank(w, mask) if normalize else w.where(mask)
        cols[name] = w.stack(future_stack=True)
    X = pd.DataFrame(cols)
    X.index.names = ["date", "ticker"]
    keep = mask.stack(future_stack=True).reindex(X.index).fillna(False).to_numpy(bool)
    return X[keep]
