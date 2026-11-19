"""S4: walk-forward splits and calendar helpers (public interface for steps 1-5).

    from cv import walk_forward_splits, week_end_dates
    splits = walk_forward_splits(dates)          # list of (train_dates, test_dates)

Conventions
-----------
* Test windows are consecutive blocks of ``test_months`` calendar months
  anchored on Jan 1 / Jul 1 (for 6 months).  They tile the evaluation period
  without gaps, so out-of-sample predictions are continuous.
* The training window is the ``train_years`` calendar years before the test
  start (rolling, not expanding), minus an embargo: the last training date is
  ``embargo_days + 1`` trading days before the first test date, i.e. there are
  ``embargo_days`` trading days strictly between them.  With 5-day labels this
  guarantees no training label uses a price from the test window.
* By default every test date is < ``config.HOLDOUT_START``.  For the final
  hold-out run pass ``test_start=HOLDOUT_START, test_end=None``.
"""
from __future__ import annotations

import pandas as pd

import config


def _first_anchor(earliest: pd.Timestamp, test_months: int) -> pd.Timestamp:
    """First month-start on the (Jan 1 + k * test_months) grid that is >= earliest."""
    if 12 % test_months:
        raise ValueError("test_months must divide 12")
    t = pd.Timestamp(earliest.year, 1, 1)
    while t < earliest:
        t += pd.DateOffset(months=test_months)
    return t


def walk_forward_splits(dates, train_years: int = config.TRAIN_YEARS,
                        test_months: int = config.TEST_MONTHS,
                        embargo_days: int = config.EMBARGO_DAYS,
                        test_start=None, test_end=config.HOLDOUT_START,
                        tolerance_days: int = 10) -> list[tuple[pd.DatetimeIndex, pd.DatetimeIndex]]:
    """Rolling walk-forward (train_dates, test_dates) pairs, in time order.

    Parameters
    ----------
    dates : array-like of trading dates usable for training/testing (e.g. the
        panel dates after the feature warm-up).
    train_years : length of the rolling training window in calendar years.
    test_months : length of each test block in calendar months.
    embargo_days : trading days strictly between the last train date and the
        first test date.
    test_start : first test date.  ``None`` -> the first Jan-1/Jul-1 anchor for
        which a full ``train_years`` of history exists (up to
        ``tolerance_days`` short, to absorb holidays at the start of the data).
    test_end : exclusive upper bound for test dates; default ``HOLDOUT_START``.
        ``None`` -> use all dates.
    """
    dates = pd.DatetimeIndex(sorted(pd.unique(pd.DatetimeIndex(dates))))
    if test_start is None:
        earliest = dates[0] + pd.DateOffset(years=train_years) - pd.Timedelta(days=tolerance_days)
        start = _first_anchor(earliest, test_months)
    else:
        start = pd.Timestamp(test_start)
    end = dates[-1] + pd.Timedelta(days=1) if test_end is None else pd.Timestamp(test_end)

    splits = []
    s = start
    while s < end:
        e = min(s + pd.DateOffset(months=test_months), end)
        test = dates[(dates >= s) & (dates < e)]
        if len(test) == 0:
            break
        first = dates.get_loc(test[0])
        last_train = first - embargo_days - 1
        if last_train < 0:
            raise ValueError(f"not enough history before {test[0].date()}")
        train = dates[:last_train + 1]
        train = train[train >= s - pd.DateOffset(years=train_years)]
        splits.append((train, test))
        s += pd.DateOffset(months=test_months)
    return splits


def train_valid_split(dates, valid_frac: float = config.VALID_FRAC,
                      embargo_days: int = config.EMBARGO_DAYS) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """Split a training window into (fit_dates, valid_dates) in time order.

    ``valid_dates`` are the last ``valid_frac`` of the window; ``embargo_days``
    dates between the two parts are dropped so fit labels do not overlap the
    validation period.  Used for ridge alpha selection and LightGBM early stopping.
    """
    dates = pd.DatetimeIndex(sorted(pd.unique(pd.DatetimeIndex(dates))))
    n_valid = max(1, int(round(len(dates) * valid_frac)))
    valid = dates[-n_valid:]
    fit = dates[:max(0, len(dates) - n_valid - embargo_days)]
    return fit, valid


def week_end_dates(dates) -> pd.DatetimeIndex:
    """Last trading date of each calendar week (Mon-Sun) present in ``dates``."""
    d = pd.DatetimeIndex(sorted(pd.unique(pd.DatetimeIndex(dates))))
    s = pd.Series(d, index=d)
    return pd.DatetimeIndex(s.groupby(d.to_period("W-SUN")).max().to_numpy())
