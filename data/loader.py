"""Read-only access to the cached price data (public interface for steps 1-5).

Typical use::

    from data.loader import load_panel
    panel = load_panel()                       # dates < HOLDOUT_START only
    panel.adj_close                            # DataFrame, index=date, columns=ticker
    panel.spy["adj_close"]                     # SPY series on the same calendar
    full = load_panel(include_holdout=True)    # only for the final S7 hold-out run

Cleaning rules (applied here, the parquet cache stays raw):

* every series is aligned to the SPY trading calendar;
* gaps are forward-filled for at most ``config.FFILL_LIMIT`` (= 5) trading days,
  longer gaps stay NaN;
* nothing is back-filled, so a ticker is NaN before its first trade.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import pandas as pd

import config

FIELDS = ("open", "high", "low", "close", "adj_close", "volume")


@dataclass
class Panel:
    """Wide (date x ticker) price matrices for the stock universe plus SPY.

    Attributes are DataFrames indexed by trading date with one column per
    ticker (SPY excluded).  ``spy`` is a DataFrame indexed by the same dates
    with one column per field.
    """

    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    adj_close: pd.DataFrame
    volume: pd.DataFrame
    spy: pd.DataFrame

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.adj_close.index

    @property
    def tickers(self) -> pd.Index:
        return self.adj_close.columns

    def field(self, name: str) -> pd.DataFrame:
        return getattr(self, name)

    def truncate(self, end: pd.Timestamp) -> "Panel":
        """Return a copy containing only dates strictly before ``end``."""
        keep = self.dates < pd.Timestamp(end)
        return Panel(**{f: getattr(self, f).loc[keep] for f in (*FIELDS, "spy")})


def load_prices(path=config.PRICES_PATH, include_holdout: bool = False) -> pd.DataFrame:
    """Raw long table from the cache (date, ticker, open, high, low, close, adj_close, volume).

    By default rows on/after ``config.HOLDOUT_START`` are dropped.
    """
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"])
    if not include_holdout:
        df = df[df["date"] < config.HOLDOUT_START]
    return df


def to_panel(long: pd.DataFrame, ffill_limit: int = config.FFILL_LIMIT,
             benchmark: str = config.BENCHMARK) -> Panel:
    """Pivot a long price table into a :class:`Panel` on the benchmark's calendar."""
    if benchmark in set(long["ticker"]):
        calendar = pd.DatetimeIndex(sorted(long.loc[long["ticker"] == benchmark, "date"].unique()))
    else:  # synthetic data in tests
        calendar = pd.DatetimeIndex(sorted(long["date"].unique()))
    wide = {}
    for f in FIELDS:
        w = long.pivot(index="date", columns="ticker", values=f).reindex(calendar)
        wide[f] = w.ffill(limit=ffill_limit).astype("float64")
    wide = {f: w.rename_axis(index="date", columns="ticker") for f, w in wide.items()}
    if benchmark in wide["adj_close"].columns:
        spy = pd.DataFrame({f: wide[f][benchmark] for f in FIELDS})
        wide = {f: w.drop(columns=benchmark) for f, w in wide.items()}
    else:
        spy = pd.DataFrame(index=calendar, columns=list(FIELDS), dtype="float64")
    return Panel(**wide, spy=spy)


@lru_cache(maxsize=2)
def load_panel(include_holdout: bool = False) -> Panel:
    """Cleaned :class:`Panel` from the cache.  Cached in memory; treat it as read-only.

    ``include_holdout=False`` (default) returns only dates < ``HOLDOUT_START``;
    pass ``True`` only for the final hold-out evaluation.
    """
    return to_panel(load_prices(include_holdout=include_holdout))
