"""S3: labels.

label(t) = adj_close(t + h) / adj_close(t) - 1, minus the cross-sectional mean of
that same quantity over the universe on date t (h = ``config.HORIZON`` = 5).

Execution assumption: the position is opened at the *close* of day t, i.e. at
the same price the features were computed from.  This is a simplification (see
README); a stricter version would trade at the open of t+1.

The last h dates of the panel have no label and are NaN (never 0).
"""
from __future__ import annotations

import pandas as pd

import config


def forward_return(adj: pd.DataFrame, horizon: int = config.HORIZON) -> pd.DataFrame:
    """Wide forward return from close t to close t+horizon (NaN for the last ``horizon`` rows)."""
    return adj.shift(-horizon) / adj - 1.0


def demeaned_forward_return(panel, mask: pd.DataFrame, horizon: int = config.HORIZON) -> pd.DataFrame:
    """Wide label matrix: forward return minus its per-date mean over the universe."""
    fwd = forward_return(panel.adj_close, horizon).where(mask)
    return fwd.sub(fwd.mean(axis=1), axis=0)


def make_labels(panel, mask: pd.DataFrame, horizon: int = config.HORIZON) -> pd.Series:
    """Label series indexed by (date, ticker) for every universe row (NaN where unknown)."""
    lab = demeaned_forward_return(panel, mask, horizon).stack(future_stack=True)
    lab.index.names = ["date", "ticker"]
    keep = mask.stack(future_stack=True).reindex(lab.index).fillna(False).to_numpy(bool)
    return lab[keep].rename("label")
