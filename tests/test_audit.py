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


def test_prediction_cache_identity(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from capstone import engine
    from capstone.data import Bundle
    monkeypatch.setattr(engine.config, "DATA_DIR", tmp_path)
    manifest = tmp_path / "prices_manifest.csv"
    manifest.write_text("one")
    dates = pd.bdate_range("2019-01-01", periods=6)
    idx = pd.MultiIndex.from_product([dates, ["A"]], names=["date", "ticker"])
    ds = SimpleNamespace(X=pd.DataFrame({"x": range(6)}, index=idx),
                         y=pd.Series(range(6), index=idx))
    bundle = Bundle("dev", ds, pd.Timestamp("2024-11-01"),
                    splits=[(dates[:2], dates[4:])], cache_dir=tmp_path)
    calls = []

    def fit(*args):
        calls.append(1)
        return ds.y.iloc[4:].rename("pred"), []

    monkeypatch.setattr(engine, "walk_forward_predict", fit)

    def predict():
        return engine.predictions(bundle, "lgbm", "price")

    assert predict().equals(predict()) and len(calls) == 1
    manifest.write_text("two")
    predict()
    monkeypatch.setattr(engine.spec, "spec_hash", lambda: "new")
    predict()
    bundle.splits = [(dates[:3], dates[4:])]
    predict()
    ds.X.iloc[0, 0] = 10
    predict()
    assert len(calls) == 5
    import hashlib
    import json
    monkeypatch.setitem(engine.config.LGBM_PARAMS, "num_leaves", 123)
    predict()
    assert len(calls) == 6
    for path in tmp_path.glob("*.parquet"):
        frame = pd.read_parquet(path)
        frame.iloc[0, 0] += 1
        frame.to_parquet(path)
    with pytest.raises(ValueError, match="checksum"):
        predict()
    for path in tmp_path.glob("*.parquet"):
        ds.y.iloc[:2].to_frame("pred").to_parquet(path)
        meta = path.with_suffix(".json")
        data = json.loads(meta.read_text())
        data["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        meta.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="dates"):
        predict()
    for path in tmp_path.glob("*.json"):
        path.write_text("{}")
    with pytest.raises(ValueError, match="identity"):
        predict()
