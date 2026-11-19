"""S4: walk-forward splits — no overlap, >= 5-day embargo, tests before HOLDOUT_START."""
import pandas as pd
import pytest

import config
from cv import train_valid_split, walk_forward_splits, week_end_dates

DATES = pd.bdate_range("2006-01-03", "2026-11-17")


@pytest.mark.parametrize("train_years", [3, 5, 8])
def test_splits_properties(train_years):
    splits = walk_forward_splits(DATES, train_years=train_years)
    assert len(splits) > 10
    prev_test_end = None
    for tr, te in splits:
        assert len(tr) and len(te)
        assert len(tr.intersection(te)) == 0
        # embargo: at least 5 trading days strictly between last train and first test date
        gap = DATES.get_loc(te[0]) - DATES.get_loc(tr[-1]) - 1
        assert gap >= config.EMBARGO_DAYS
        assert tr[-1] < te[0]
        assert te.max() < config.HOLDOUT_START
        # rolling window: starts train_years before the test anchor (first test date may be
        # a few days after the Jan-1/Jul-1 anchor because of holidays/weekends)
        assert tr[0] >= te[0] - pd.DateOffset(years=train_years) - pd.Timedelta(days=7)
        assert tr[0] <= te[0] - pd.DateOffset(years=train_years) + pd.Timedelta(days=7) or tr[0] == DATES[0]
        # test blocks are contiguous
        if prev_test_end is not None:
            assert DATES.get_loc(te[0]) == DATES.get_loc(prev_test_end) + 1
        prev_test_end = te[-1]


def test_default_layout():
    splits = walk_forward_splits(DATES)
    assert splits[0][1][0] == pd.Timestamp("2011-01-03")
    assert splits[0][0][0] == pd.Timestamp("2006-01-03")
    # 2011H1 .. 2024H1 = 27 half-years, plus Jul-Oct 2024
    assert len(splits) == 28
    assert splits[-1][1][-1] == pd.Timestamp("2024-10-31")


def test_holdout_splits():
    splits = walk_forward_splits(DATES, test_start=config.HOLDOUT_START, test_end=None)
    assert splits[0][1][0] >= config.HOLDOUT_START
    for tr, te in splits:
        assert DATES.get_loc(te[0]) - DATES.get_loc(tr[-1]) - 1 >= config.EMBARGO_DAYS


def test_train_valid_split():
    d = DATES[:1000]
    fit, val = train_valid_split(d, 0.2, 5)
    assert len(val) == 200
    assert d.get_loc(val[0]) - d.get_loc(fit[-1]) - 1 == 5


def test_week_end_dates():
    w = week_end_dates(pd.bdate_range("2024-10-21", "2024-11-08").drop(pd.Timestamp("2024-11-01")))
    assert list(w.strftime("%Y-%m-%d")) == ["2024-10-25", "2024-10-31", "2024-11-08"]
