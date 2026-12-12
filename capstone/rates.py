"""Cash accrual from observed Yahoo ^IRX Close quotes only."""
import json
from pathlib import Path

import numpy as np
import pandas as pd


def read_irx(path):
    series = json.loads(Path(path).read_text())["chart"]["result"][0]
    if series["meta"]["symbol"] != "^IRX":
        raise ValueError("expected ^IRX")
    dates = pd.to_datetime(series["timestamp"], unit="s", utc=True)
    dates = dates.tz_convert("America/New_York").tz_localize(None).normalize()
    return pd.Series(series["indicators"]["quote"][0]["close"], index=dates).dropna()


def cash_returns(calendar, quotes):
    """Use the last published close strictly before each interval starts."""
    dates = pd.DatetimeIndex(calendar)
    if not dates.is_monotonic_increasing or not dates.is_unique or dates.hasnans:
        raise ValueError("invalid calendar")
    obs = quotes.dropna().sort_index()
    pos = obs.index.searchsorted(dates[:-1], side="left") - 1
    if (pos < 0).any() or not obs.index.is_unique:
        raise ValueError("missing prior quote or duplicate date")
    discount = obs.to_numpy()[pos] / 100
    price = 1 - discount * 91 / 360
    if not np.isfinite(price).all() or (price <= 0).any():
        raise ValueError("invalid discount quote")
    days = (dates[1:] - dates[:-1]).days.to_numpy()
    return pd.Series(np.expm1(-np.log(price) * days / 91), index=dates[1:], name="rf")
