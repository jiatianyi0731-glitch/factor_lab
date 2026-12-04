"""Central configuration for factor_lab (steps 1-5).

Every tunable number used by the pipeline lives here so that experiments are
reproducible and later steps (vol/, regime/, text/) share the same settings.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
PRICES_PATH = CACHE_DIR / "prices.parquet"          # long table, one row per (date, ticker)
CONSTITUENTS_PATH = CACHE_DIR / "sp500_constituents.csv"  # universe snapshot (downloaded, not committed)
CHANGES_PATH = CACHE_DIR / "sp500_changes.csv"
# The universe is the Wikipedia "List of S&P 500 companies" table at this fixed
# page revision (2026-11-08T23:01:02Z, still the current revision on 2026-11-18,
# when the project's snapshot was taken). `python -m data.download` fetches exactly
# this revision, so a fresh clone rebuilds the identical 503-name universe.
WIKI_REVISION = 1384572480
WIKI_SNAPSHOT_DATE = "2026-11-18"
RESULTS_DIR = ROOT / "experiments" / "results"
FIGURES_DIR = ROOT / "experiments" / "figures"

# ----------------------------------------------------------------------------
# Dates
# ----------------------------------------------------------------------------
START_DATE = "2005-01-01"
# Everything on/after this date is the final hold-out set.  Steps 1-4 never look
# at it except in the single, final S7 hold-out run.
HOLDOUT_START = pd.Timestamp("2024-11-01")
BENCHMARK = "SPY"

# ----------------------------------------------------------------------------
# Data cleaning
# ----------------------------------------------------------------------------
FFILL_LIMIT = 5  # forward-fill at most this many trading days, then leave NaN

# ----------------------------------------------------------------------------
# Labels / CV
# ----------------------------------------------------------------------------
HORIZON = 5          # label = adjusted return from close t to close t+HORIZON
TRAIN_YEARS = 5
TEST_MONTHS = 6
EMBARGO_DAYS = 5     # trading days between the last train date and the first test date
FEATURE_WARMUP_DAYS = 252  # longest feature look-back (12-1 momentum, 52w high)

# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
SEED = 42
N_JOBS = 4
VALID_FRAC = 0.20    # last 20% of each training window -> ridge alpha / LightGBM early stopping
RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0, 1_000.0, 10_000.0)
LGBM_PARAMS = dict(
    objective="regression",
    learning_rate=0.05,
    num_leaves=15,
    min_data_in_leaf=1_000,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambda_l2=1.0,
    verbose=-1,
)
LGBM_MAX_ROUNDS = 1_000
LGBM_EARLY_STOPPING = 50

# ----------------------------------------------------------------------------
# Portfolio / backtest
# ----------------------------------------------------------------------------
TOP_FRAC = 0.10        # long the top 10% of predictions, equal weight
COST_BPS = 10.0        # per side, charged on traded notional (buys and sells)
BUFFER_FRAC = 0.20     # buffer variant: keep a holding until it leaves the top 20%
PERIODS_PER_YEAR = 52  # weekly rebalancing

# S7 robustness grid
SUBPERIODS = [
    ("2011-2015", "2011-01-01", "2015-12-31"),
    ("2016-2019", "2016-01-01", "2019-12-31"),
    ("2020-2021", "2020-01-01", "2021-12-31"),
    ("2022-holdout", "2022-01-01", str((HOLDOUT_START - pd.Timedelta(days=1)).date())),
]
COST_GRID_BPS = (0, 10, 20, 30)
TRAIN_YEARS_GRID = (3, 5, 8)

# ----------------------------------------------------------------------------
# Frozen hold-out settings (fixed after the dev-period S5-S7 results, before the
# first hold-out run; do not change them based on hold-out results)
# ----------------------------------------------------------------------------
# Training window: keep the pre-specified 5 years.  8 years looked a bit better
# on the dev test periods (LightGBM IC 0.014 vs 0.009) but the gap is not
# significant and choosing it would be tuning on the dev test set.
HOLDOUT_TRAIN_YEARS = 5
# Main portfolio: biweekly rebalancing, the turnover remedy that worked best in
# S6 for ridge/LightGBM.  Weekly results are reported alongside.
HOLDOUT_REBALANCE_EVERY = 2
HOLDOUT_REBALANCE_LABEL = "每两周"
