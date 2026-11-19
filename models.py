"""S5: signal models with a common ``fit(X, y)`` / ``predict(X)`` interface.

``X`` is a DataFrame indexed by (date, ticker) whose columns are features
(cross-sectional ranks in (0, 1), NaN allowed); ``y`` is the label Series on
the same index.  ``predict`` returns a numpy array aligned with ``X``'s rows.
Anything that needs a validation set (ridge alpha, LightGBM early stopping)
takes it from the *last 20% of the training window* (with an embargo), never
from the test window.

:func:`walk_forward_predict` runs a model over walk-forward splits and returns
out-of-sample predictions; step 4/5 reuse it with extra feature columns.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

import config
from cv import train_valid_split
from metrics import cross_sectional_ic


def _dates(X: pd.DataFrame) -> pd.DatetimeIndex:
    return X.index.get_level_values("date")


def _rows_in(X: pd.DataFrame, dates) -> np.ndarray:
    return _dates(X).isin(pd.DatetimeIndex(dates))


class MomentumModel:
    """Single factor: the prediction is the 12-1 momentum rank itself; ``fit`` does nothing."""

    name = "momentum"

    def __init__(self, feature: str = "mom_12_1"):
        self.feature = feature

    def fit(self, X, y):
        return self

    def predict(self, X) -> np.ndarray:
        return X[self.feature].to_numpy(dtype=float)


class RandomModel:
    """Placebo: i.i.d. normal predictions (seeded)."""

    name = "random"

    def __init__(self, seed: int = config.SEED):
        self.rng = np.random.default_rng(seed)

    def fit(self, X, y):
        return self

    def predict(self, X) -> np.ndarray:
        return self.rng.standard_normal(len(X))


class RidgeModel:
    """Ridge regression on rank features (NaN -> 0.5, the cross-sectional median).

    ``alpha`` is chosen from ``alphas`` by mean daily rank IC on the last
    ``valid_frac`` of the training window, then the model is refit on the
    whole training window.
    """

    name = "ridge"

    def __init__(self, alphas=config.RIDGE_ALPHAS, valid_frac: float = config.VALID_FRAC,
                 embargo_days: int = config.EMBARGO_DAYS):
        self.alphas = alphas
        self.valid_frac = valid_frac
        self.embargo_days = embargo_days

    @staticmethod
    def _prep(X):
        return X.fillna(0.5).to_numpy(dtype=float)

    def fit(self, X, y):
        from sklearn.linear_model import Ridge

        fit_d, val_d = train_valid_split(_dates(X).unique(), self.valid_frac, self.embargo_days)
        fi, vi = _rows_in(X, fit_d), _rows_in(X, val_d)
        Xf, Xv = self._prep(X[fi]), self._prep(X[vi])
        scores = {}
        for a in self.alphas:
            m = Ridge(alpha=a).fit(Xf, y[fi].to_numpy())
            pv = pd.Series(m.predict(Xv), index=X.index[vi])
            scores[a] = cross_sectional_ic(pv, y[vi]).mean()
        best = max(scores.values())
        # ties -> the most regularised alpha
        self.alpha_ = max(a for a, s in scores.items() if s >= best - 1e-12)
        self.val_scores_ = scores
        self.model_ = Ridge(alpha=self.alpha_).fit(self._prep(X), y.to_numpy())
        self.coef_ = pd.Series(self.model_.coef_, index=X.columns)
        return self

    def predict(self, X) -> np.ndarray:
        return self.model_.predict(self._prep(X))


class LGBMModel:
    """Small LightGBM regressor.

    Early stopping on the last ``valid_frac`` of the training window (embargoed),
    then refit on the whole window with the best number of rounds.
    """

    name = "lgbm"

    def __init__(self, params: dict | None = None, max_rounds: int = config.LGBM_MAX_ROUNDS,
                 early_stopping: int = config.LGBM_EARLY_STOPPING,
                 valid_frac: float = config.VALID_FRAC, embargo_days: int = config.EMBARGO_DAYS,
                 seed: int = config.SEED, n_jobs: int = config.N_JOBS):
        self.params = {**config.LGBM_PARAMS, **(params or {}),
                       "seed": seed, "num_threads": n_jobs,
                       "deterministic": True, "force_row_wise": True}
        self.max_rounds = max_rounds
        self.early_stopping = early_stopping
        self.valid_frac = valid_frac
        self.embargo_days = embargo_days

    def fit(self, X, y):
        import lightgbm as lgb

        fit_d, val_d = train_valid_split(_dates(X).unique(), self.valid_frac, self.embargo_days)
        fi, vi = _rows_in(X, fit_d), _rows_in(X, val_d)
        dfit = lgb.Dataset(X[fi], y[fi], free_raw_data=False)
        dval = lgb.Dataset(X[vi], y[vi], reference=dfit, free_raw_data=False)
        m = lgb.train(self.params, dfit, num_boost_round=self.max_rounds, valid_sets=[dval],
                      callbacks=[lgb.early_stopping(self.early_stopping, verbose=False)])
        self.best_iteration_ = max(1, m.best_iteration)
        self.model_ = lgb.train(self.params, lgb.Dataset(X, y), num_boost_round=self.best_iteration_)
        self.feature_importance_ = pd.Series(self.model_.feature_importance("gain"), index=X.columns)
        return self

    def predict(self, X) -> np.ndarray:
        return self.model_.predict(X)


MODELS: dict[str, Callable[[], object]] = {
    "momentum": MomentumModel,
    "ridge": RidgeModel,
    "lgbm": LGBMModel,
}


def shuffle_within_date(y: pd.Series, seed: int = config.SEED) -> pd.Series:
    """Permute labels across tickers within each date (placebo: destroys signal, keeps time structure)."""
    rng = np.random.default_rng(seed)
    vals = y.to_numpy().copy()
    codes = pd.factorize(y.index.get_level_values("date"))[0]
    order = np.lexsort((rng.random(len(y)), codes))  # random order within each date block
    sorted_codes = codes[order]
    # positions of each date block in the original order
    orig = np.argsort(codes, kind="stable")
    assert (codes[orig] == sorted_codes).all()
    out = np.empty_like(vals)
    out[orig] = vals[order]
    return pd.Series(out, index=y.index, name=y.name)


def walk_forward_predict(make_model: Callable[[], object], X: pd.DataFrame, y: pd.Series,
                         splits, shuffle_labels: bool = False, seed: int = config.SEED,
                         verbose: bool = False) -> tuple[pd.Series, list[dict]]:
    """Fit a fresh model on each split's training dates and predict its test dates.

    Training rows are those with a non-NaN label.  Returns ``(pred, info)``:
    ``pred`` is a Series indexed like the test rows of ``X``; ``info`` has one
    dict per fold (dates, sizes and fitted hyper-parameters).
    """
    preds, info = [], []
    for k, (tr, te) in enumerate(splits):
        tri = _rows_in(X, tr) & y.reindex(X.index).notna().to_numpy()
        tei = _rows_in(X, te)
        Xtr, ytr = X[tri], y.reindex(X.index)[tri]
        if shuffle_labels:
            ytr = shuffle_within_date(ytr, seed + k)
        model = make_model().fit(Xtr, ytr)
        p = pd.Series(model.predict(X[tei]), index=X.index[tei], name="pred")
        preds.append(p)
        rec = {"fold": k, "train_start": tr[0], "train_end": tr[-1], "test_start": te[0],
               "test_end": te[-1], "n_train": int(tri.sum()), "n_test": int(tei.sum())}
        for attr in ("alpha_", "best_iteration_"):
            if hasattr(model, attr):
                rec[attr.rstrip("_")] = getattr(model, attr)
        info.append(rec)
        if verbose:
            print({k_: (v.date() if isinstance(v, pd.Timestamp) else v) for k_, v in rec.items()})
    return pd.concat(preds).sort_index(), info
