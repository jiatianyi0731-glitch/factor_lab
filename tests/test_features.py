"""S2: look-ahead tests for every feature (总则第 2 条) and basic sanity."""
import numpy as np
import pandas as pd
import pytest

import features as F
from data.loader import Panel
from data.universe import universe_mask


def corrupt_after(panel: Panel, t: pd.Timestamp, seed: int = 1) -> Panel:
    """Replace every value strictly after date t by random numbers."""
    rng = np.random.default_rng(seed)
    out = {}
    for f in ("open", "high", "low", "close", "adj_close", "volume", "spy"):
        df = getattr(panel, f).copy()
        after = df.index > t
        df.loc[after] = rng.uniform(1, 1000, size=df.loc[after].shape)
        out[f] = df
    return Panel(**out)


PUBLIC = [F.ret_1m, F.ret_3m, F.mom_12_1, F.ret_1w, F.vol_20, F.vol_60, F.volume_ratio, F.dist_52w_high]


def test_public_function_per_feature():
    assert [f.__name__ for f in PUBLIC] == F.FEATURE_NAMES


@pytest.mark.parametrize("func", PUBLIC, ids=lambda f: f.__name__)
@pytest.mark.parametrize("t_idx", [260, 450, 650])
def test_feature_no_lookahead(synth_panel, func, t_idx):
    t = synth_panel.dates[t_idx]
    a = func(synth_panel)
    b = func(corrupt_after(synth_panel, t))
    a, b = a[a.index.get_level_values("date") <= t], b[b.index.get_level_values("date") <= t]
    pd.testing.assert_series_equal(a, b)
    assert a.notna().any()
    # and the corruption does change the future (the test is not vacuous)
    fa, fb = func(synth_panel), func(corrupt_after(synth_panel, t))
    later = fa.index.get_level_values("date") > t + pd.Timedelta(days=40)
    assert not np.allclose(fa[later].fillna(0), fb[later].fillna(0))


@pytest.mark.parametrize("t_idx", [300, 600])
def test_normalised_matrix_no_lookahead(synth_panel, t_idx):
    t = synth_panel.dates[t_idx]
    members = synth_panel.tickers
    X1 = F.build_features(synth_panel, universe_mask(synth_panel, members))
    p2 = corrupt_after(synth_panel, t)
    X2 = F.build_features(p2, universe_mask(p2, members))
    m1 = X1.index.get_level_values("date") <= t
    m2 = X2.index.get_level_values("date") <= t
    pd.testing.assert_frame_equal(X1[m1], X2[m2])


def test_rank_in_unit_interval_and_mask(synth_panel):
    mask = universe_mask(synth_panel, synth_panel.tickers)
    X = F.build_features(synth_panel, mask)
    vals = X.to_numpy()
    vals = vals[~np.isnan(vals)]
    assert vals.min() > 0 and vals.max() < 1
    # rows outside the universe are not present
    assert not X.index.isin([(synth_panel.dates[10], "T01")]).any()
    # per-date mean rank is 0.5
    m = X.groupby(level="date").mean().dropna()
    assert np.allclose(m.to_numpy(), 0.5)


def test_feature_definitions(synth_panel):
    adj = synth_panel.adj_close["T00"]
    t = synth_panel.dates[400]
    i = synth_panel.dates.get_loc(t)
    s = lambda f: f(synth_panel).xs("T00", level="ticker")
    assert np.isclose(s(F.ret_1w)[t], adj.iloc[i] / adj.iloc[i - 5] - 1)
    assert np.isclose(s(F.mom_12_1)[t], adj.iloc[i - 21] / adj.iloc[i - 252] - 1)
    assert np.isclose(s(F.dist_52w_high)[t], adj.iloc[i] / adj.iloc[i - 251:i + 1].max() - 1)
    lr = np.log(adj).diff()
    assert np.isclose(s(F.vol_20)[t], lr.iloc[i - 19:i + 1].std() * np.sqrt(252))
    v = synth_panel.volume["T00"]
    assert np.isclose(s(F.volume_ratio)[t], v.iloc[i - 19:i + 1].mean() / v.iloc[i - 119:i + 1].mean())
