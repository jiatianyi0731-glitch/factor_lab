"""Stock universe (public interface for steps 1-5).

Step-1 universe = **current** S&P 500 members (snapshot in
``data/sp500_constituents.csv``) that have a valid price on the date.  This has
survivorship bias: companies that were dropped from the index or went bankrupt
before the snapshot are missing, and today's members are partly members
*because* they did well.  See README "已知偏差".
"""
from __future__ import annotations

import pandas as pd

import config


def load_constituents(path=config.CONSTITUENTS_PATH) -> pd.DataFrame:
    """The constituent snapshot: ticker, name, sector, sub_industry, date_added, snapshot_date."""
    return pd.read_csv(path)


def universe_mask(panel, members=None) -> pd.DataFrame:
    """Boolean date x ticker frame: True where the ticker is in the universe on that date.

    A ticker is in the universe when it is in ``members`` (default: the
    constituent snapshot) and has a (possibly forward-filled, <= 5 days)
    adjusted close on that date.  Pass ``members=panel.tickers`` for synthetic
    panels.
    """
    adj = panel.adj_close
    if members is None:
        members = load_constituents()["ticker"]
    cols = adj.columns.isin(list(members))
    return adj.notna() & cols


def get_universe(date, panel=None, members=None) -> list[str]:
    """Tickers in the universe on ``date`` (sorted).

    ``panel`` defaults to the full cached panel *including* the hold-out period,
    so do not use the default inside model-development code.
    """
    if panel is None:
        from data.loader import load_panel
        panel = load_panel(include_holdout=True)
    date = pd.Timestamp(date)
    row = universe_mask(panel, members).loc[date]
    return sorted(row.index[row])
