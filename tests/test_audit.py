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
