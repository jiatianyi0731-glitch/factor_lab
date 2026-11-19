"""S1: cache integrity, split adjustment, forward-fill rule, universe."""
import numpy as np
import pandas as pd
import pytest

import config
from data.loader import to_panel
from data.universe import get_universe, universe_mask
from tests.conftest import real_panel_or_skip


@pytest.mark.parametrize("ticker,split_date", [("NVDA", "2024-06-10"), ("AAPL", "2020-08-31")])
def test_split_adjusted_prices_are_continuous(ticker, split_date):
    panel = real_panel_or_skip()
    d = pd.Timestamp(split_date)
    for field in ("adj_close", "close"):
        s = panel.field(field)[ticker]
        prev = s.loc[:d].iloc[-2]
        cur = s.loc[d]
        # a 1:10 or 1:4 split would show as -90% / -75%; real daily moves are far smaller
        assert 0.85 < cur / prev < 1.15, (ticker, field, prev, cur)
        window = s.loc[d - pd.Timedelta(days=20): d + pd.Timedelta(days=20)]
        assert window.pct_change().abs().max() < 0.15


def test_real_cache_shape_and_no_holdout_by_default():
    panel = real_panel_or_skip()
    assert panel.adj_close.shape[1] >= 490
    assert panel.dates.min() <= pd.Timestamp("2005-01-05")
    assert panel.spy["adj_close"].notna().all()
    from data.loader import load_panel
    dev = load_panel()
    assert dev.dates.max() < config.HOLDOUT_START


def test_ffill_at_most_5_days(synth_long):
    panel = to_panel(synth_long, benchmark="NONE")
    s = panel.adj_close["T02"]
    raw = synth_long[synth_long.ticker == "T02"].set_index("date")["adj_close"]
    dates = panel.dates
    # short gap (3 days) is filled with the last value
    gap = dates[100:103]
    assert s.loc[gap].notna().all()
    assert (s.loc[gap] == raw.loc[dates[99]]).all()
    # long gap (10 days): first 5 filled, rest NaN
    long_gap = dates[400:410]
    assert s.loc[long_gap[:5]].notna().all()
    assert s.loc[long_gap[5:]].isna().all()


def test_no_backfill_before_listing(synth_panel):
    s = synth_panel.adj_close["T01"]
    assert s.iloc[:300].isna().all() and s.iloc[300:].notna().all()


def test_universe(synth_panel):
    m = universe_mask(synth_panel, members=synth_panel.tickers)
    d0 = synth_panel.dates[10]
    u = get_universe(d0, synth_panel, members=synth_panel.tickers)
    assert "T01" not in u and "T00" in u
    assert len(get_universe(synth_panel.dates[-1], synth_panel, members=synth_panel.tickers)) == 30
    assert m.dtypes.eq(bool).all()
