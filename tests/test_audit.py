import numpy as np
import pandas as pd
import pytest

from backtest import backtest_long_only
from capstone.portfolio import daily_long_only


@pytest.mark.parametrize("every", [1, 2])
def test_future_gaps_preserve_nav(every):
    dates = pd.bdate_range("2019-02-01", periods=7)
    rebal = dates[::3]
    prices = pd.DataFrame({"x": [100., 110, 120, 130, 140, 150, 160], "y": 100.}, index=dates)
    pred = pd.DataFrame({"x": [1., 0, 0], "y": [0., 1, 1]}, index=rebal)
    old = daily_long_only(pred, prices, rebal, every=every)
    prices.loc[dates[2:5], "x"] = np.nan
    new = daily_long_only(pred, prices, rebal, every=every)
    assert (1+new.daily.iloc[:1]).cumprod().equals((1+old.daily.iloc[:1]).cumprod())
    assert new.baskets.iloc[1].x == 1
    assert new.daily.iloc[4] == pytest.approx(150/110-1)
    assert new.weekly.iloc[0] == pytest.approx(1.1*.999-1)
    weekly = backtest_long_only(pred, prices, rebal, every=every).returns
    np.testing.assert_allclose((1+new.daily.values.reshape(2, 3)).prod(axis=1)-1, weekly)
    np.testing.assert_allclose(new.weekly, weekly)


def test_cash_weekend_and_excess():
    from capstone.rates import cash_returns
    from metrics import perf_stats
    from vol.targeting import apply_positions
    dates = pd.to_datetime(["2021-01-08", "2021-01-11", "2021-01-12"])
    quotes = pd.Series([3.6, 1.8, 9.], pd.to_datetime(["2021-01-07", *dates[:2]]))
    rf = cash_returns(dates, quotes)
    first, second = .9909**(-3/91)-1, .99545**(-1/91)-1
    np.testing.assert_allclose(rf, [first, second])
    r = pd.Series([0., .01, -.02], dates)
    result = apply_positions(r, pd.Series(.5, dates), cost_bps=0, risk_free=rf)
    assert result.returns.iloc[0] == pytest.approx(.005 + first/2)
    assert result.weights.iloc[1] == pytest.approx(.505 / (1.005 + first/2))
    a, b = .01-first, -.02-second
    assert perf_stats(r.iloc[1:], 252, rf)["sharpe"] == pytest.approx(
        np.sqrt(252)*(a+b)/2 / (abs(a-b)/np.sqrt(2)))
    with pytest.raises(ValueError):
        cash_returns(dates, quotes.iloc[1:])
    with pytest.raises(ValueError):
        perf_stats(r, 252, rf)


def test_comparison_on_synthetic_bundle():
    from capstone.data import Bundle
    from data.loader import to_panel
    from data.universe import universe_mask
    from experiments.irx_comparison import development_comparison
    from pipeline import Dataset
    from tests.conftest import make_synthetic_long
    raw = make_synthetic_long(6, 400).replace({"ticker": {"T00": "SPY"}})
    panel = to_panel(raw)
    mask = universe_mask(panel, panel.tickers)
    dates = panel.dates
    ds = Dataset(panel, mask, None, None, dates)
    cons = pd.DataFrame(dict(ticker=panel.tickers, date_added=dates[0]))
    bundle = Bundle("dev", ds, pd.Timestamp("2024-11-01"), constituents=cons, splits=[])
    pred = mask.iloc[160:].astype(float).where(mask).stack()
    quotes = pd.Series(3.6, index=dates - pd.Timedelta(days=1))
    result = development_comparison(bundle, pred, quotes)
    assert result.loc["SPY", "CAGR_zero"] == result.loc["SPY", "CAGR_IRX"]
    assert result.loc["SPY", "Sharpe_IRX"] < result.loc["SPY", "Sharpe_zero"]
    assert result.loc["main", "CAGR_IRX"] != result.loc["main", "CAGR_zero"]
