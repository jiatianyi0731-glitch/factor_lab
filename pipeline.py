"""End-to-end glue used by experiments (and reusable by steps 2-5).

    from pipeline import build_dataset, run_model
    ds = build_dataset()                       # dev data (< HOLDOUT_START)
    pred, info = run_model("lgbm", ds)         # out-of-sample predictions on default splits

Step 4/5: add columns to ``ds.X`` (same (date, ticker) index) and call
:func:`run_model` with the same splits to compare.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

import config
from cv import walk_forward_splits, week_end_dates
from data.loader import Panel, load_panel
from data.universe import universe_mask
from features import build_features
from labels import make_labels
from models import MODELS, RandomModel, walk_forward_predict


@dataclass
class Dataset:
    panel: Panel
    mask: pd.DataFrame          # universe, date x ticker
    X: pd.DataFrame             # (date, ticker) -> rank features
    y: pd.Series                # (date, ticker) -> demeaned 5-day forward return
    model_dates: pd.DatetimeIndex  # dates after the feature warm-up

    @property
    def week_ends(self) -> pd.DatetimeIndex:
        return week_end_dates(self.panel.dates)


def build_dataset(include_holdout: bool = False) -> Dataset:
    """Load the cache and build features/labels.  Dev mode never sees dates >= HOLDOUT_START."""
    panel = load_panel(include_holdout=include_holdout)
    mask = universe_mask(panel)
    X = build_features(panel, mask)
    y = make_labels(panel, mask).reindex(X.index)
    model_dates = panel.dates[config.FEATURE_WARMUP_DAYS:]
    return Dataset(panel, mask, X, y, model_dates)


def default_splits(ds: Dataset, train_years: int = config.TRAIN_YEARS, holdout: bool = False):
    if holdout:
        return walk_forward_splits(ds.model_dates, train_years=train_years,
                                   test_start=config.HOLDOUT_START, test_end=None)
    return walk_forward_splits(ds.model_dates, train_years=train_years)


def run_model(name: str, ds: Dataset, splits=None, shuffle_labels: bool = False,
              verbose: bool = False):
    """Out-of-sample predictions for model ``name`` ('momentum', 'ridge', 'lgbm', 'random')."""
    splits = splits if splits is not None else default_splits(ds)
    factory = RandomModel if name == "random" else MODELS[name]
    return walk_forward_predict(factory, ds.X, ds.y, splits, shuffle_labels=shuffle_labels,
                                verbose=verbose)


def to_wide(pred: pd.Series) -> pd.DataFrame:
    """(date, ticker) Series -> date x ticker frame."""
    return pred.unstack("ticker")
