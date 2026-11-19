"""S3: labels use only t..t+5 prices, last 5 dates are NaN, daily mean is 0."""
import numpy as np
import pandas as pd

import config
from data.universe import universe_mask
from labels import make_labels
from tests.test_features import corrupt_after


def _labels(panel):
    return make_labels(panel, universe_mask(panel, panel.tickers))


def test_label_definition(synth_panel):
    lab = _labels(synth_panel)
    adj = synth_panel.adj_close
    t = synth_panel.dates[200]
    i = adj.index.get_loc(t)
    fwd = adj.iloc[i + 5] / adj.iloc[i] - 1
    assert np.allclose(lab.xs(t, level="date").sort_index(), (fwd - fwd.mean()).dropna().sort_index())


def test_label_uses_only_next_5_days(synth_panel):
    h = config.HORIZON
    t_idx = 400
    t = synth_panel.dates[t_idx]
    a = _labels(synth_panel)
    # corrupt everything after t+h: labels up to t must not change
    b = _labels(corrupt_after(synth_panel, synth_panel.dates[t_idx + h]))
    sel = lambda s: s[s.index.get_level_values("date") <= t]
    pd.testing.assert_series_equal(sel(a), sel(b))
    # corrupting t+h itself must change the label at t (it is used)
    c = _labels(corrupt_after(synth_panel, synth_panel.dates[t_idx + h - 1]))
    assert not np.allclose(a.xs(t, level="date"), c.xs(t, level="date"))


def test_last_5_days_nan_not_zero(synth_panel):
    lab = _labels(synth_panel)
    last = synth_panel.dates[-config.HORIZON:]
    tail = lab[lab.index.get_level_values("date").isin(last)]
    assert len(tail) > 0 and tail.isna().all()
    prev = lab[lab.index.get_level_values("date") == synth_panel.dates[-config.HORIZON - 1]]
    assert prev.notna().any()


def test_daily_mean_is_zero(synth_panel):
    lab = _labels(synth_panel).dropna()
    m = lab.groupby(level="date").mean()
    assert np.abs(m).max() < 1e-12
