"""S5/S6: model interface, metrics and backtest mechanics on synthetic data."""
import numpy as np
import pandas as pd
import pytest

from backtest import backtest_long_only, benchmark_returns, long_short_returns
from cv import walk_forward_splits, week_end_dates
from metrics import cross_sectional_ic, ic_summary, max_drawdown, perf_stats
from models import LGBMModel, MomentumModel, RandomModel, RidgeModel, shuffle_within_date, walk_forward_predict


def _toy(n_dates=400, n_tickers=60, signal=0.3, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2015-01-01", periods=n_dates)
    idx = pd.MultiIndex.from_product([dates, [f"T{i}" for i in range(n_tickers)]], names=["date", "ticker"])
    X = pd.DataFrame(rng.uniform(size=(len(idx), 3)), index=idx, columns=["mom_12_1", "a", "b"])
    y = pd.Series(signal * (X["a"] - 0.5) + rng.normal(0, 1, len(idx)) * 0.3, index=idx, name="label")
    return X, y


def test_ic_and_summary():
    X, y = _toy()
    ic = cross_sectional_ic(X["a"], y)
    s = ic_summary(ic)
    assert s["mean"] > 0.2 and s["pct_pos"] > 0.9
    assert np.isclose(s["t_stat"], s["mean"] / (s["std"] / np.sqrt(s["n"])))
    perfect = cross_sectional_ic(y, y)
    assert np.allclose(perfect, 1.0)


@pytest.mark.parametrize("model_cls", [MomentumModel, RidgeModel, LGBMModel, RandomModel])
def test_model_interface(model_cls):
    X, y = _toy()
    m = model_cls().fit(X, y)
    p = m.predict(X)
    assert isinstance(p, np.ndarray) and p.shape == (len(X),)


def test_ridge_and_lgbm_find_signal():
    X, y = _toy(n_dates=500)
    dates = X.index.get_level_values("date").unique()
    splits = walk_forward_splits(dates, train_years=1, test_months=6, test_end=None)
    for cls in (RidgeModel, LGBMModel):
        pred, info = walk_forward_predict(cls, X, y, splits)
        assert ic_summary(cross_sectional_ic(pred, y))["mean"] > 0.15
        # placebo: with shuffled labels the model only fits noise.  With 2 folds and 3
        # features a noise fit points in a random direction, so the IC is not ~0 per run;
        # require it to be far below the true-signal IC on average over seeds.
        true_ic = ic_summary(cross_sectional_ic(pred, y))["mean"]
        shuf = [ic_summary(cross_sectional_ic(walk_forward_predict(cls, X, y, splits, shuffle_labels=True,
                                                                   seed=s)[0], y))["mean"] for s in range(5)]
        assert abs(np.mean(shuf)) < 0.3 * true_ic


def test_shuffle_within_date_is_permutation():
    X, y = _toy(n_dates=20)
    s = shuffle_within_date(y, 1)
    for d, g in y.groupby(level="date"):
        assert np.allclose(np.sort(g.to_numpy()), np.sort(s.loc[d].to_numpy()))
    assert not np.allclose(s.to_numpy(), y.to_numpy())
    # the shuffled label no longer correlates with the informative feature
    assert abs(np.corrcoef(s, X["a"])[0, 1]) < 0.03 < np.corrcoef(y, X["a"])[0, 1]


def _price_panel(n_dates=120, n=40, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_dates)
    adj = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.02, (n_dates, n)), axis=0)),
                       index=dates, columns=[f"T{i}" for i in range(n)])
    return adj


def test_backtest_mechanics():
    adj = _price_panel()
    rebal = week_end_dates(adj.index)
    # perfect foresight on period returns -> top decile must beat the average
    fwd = adj.loc[rebal].shift(-1) / adj.loc[rebal] - 1
    res0 = backtest_long_only(fwd, adj, rebal, cost_bps=0)
    ew = (adj.loc[rebal].shift(-1) / adj.loc[rebal] - 1).mean(axis=1).iloc[:-1]
    assert res0.gross.mean() > ew.mean()
    assert (res0.n_holdings == 4).all()
    # costs: net < gross, initial build charged on 100% notional
    res = backtest_long_only(fwd, adj, rebal, cost_bps=10)
    assert np.isclose((1 + res.gross.iloc[0]) * (1 - 0.001) - 1, res.returns.iloc[0])
    assert (res.returns <= res.gross + 1e-12).all()
    assert 0 <= res.avg_turnover <= 1
    # a constant signal never trades after the build
    const = pd.DataFrame(np.tile(np.arange(adj.shape[1]), (len(rebal), 1)), index=rebal, columns=adj.columns, dtype=float)
    rc = backtest_long_only(const, adj, rebal)
    assert np.allclose(rc.turnover.iloc[1:], 0, atol=0.05)  # only drift re-equalisation
    # biweekly trades less, buffer trades less
    rnd = pd.DataFrame(np.random.default_rng(3).normal(size=fwd.shape), index=rebal, columns=adj.columns)
    base = backtest_long_only(rnd, adj, rebal)
    assert backtest_long_only(rnd, adj, rebal, every=2).avg_turnover < base.avg_turnover
    assert backtest_long_only(rnd, adj, rebal, buffer_frac=0.2).avg_turnover < base.avg_turnover


def test_long_short_and_benchmark():
    adj = _price_panel()
    rebal = week_end_dates(adj.index)
    fwd = adj.loc[rebal].shift(-1) / adj.loc[rebal] - 1
    ls = long_short_returns(fwd, adj, rebal)
    assert (ls.dropna() > 0).all()
    ls_neg = long_short_returns(-fwd, adj, rebal)
    assert np.allclose(ls.dropna(), -ls_neg.dropna())
    b = benchmark_returns(adj["T0"], rebal)
    assert np.isclose((1 + b).prod(), adj["T0"].loc[rebal[-1]] / adj["T0"].loc[rebal[0]])


def test_perf_stats():
    r = pd.Series([0.01, -0.02, 0.03, 0.0] * 52)
    s = perf_stats(r, 52)
    assert np.isclose(s["sharpe"], r.mean() / r.std() * np.sqrt(52))
    assert s["max_drawdown"] <= 0
    assert np.isclose(max_drawdown(pd.Series([0.1, -0.5])), -0.5)


def test_ties_are_not_broken_alphabetically():
    from backtest import _rank_order, _tie_keys
    pred = np.zeros(100)
    order = _rank_order(pred, _tie_keys((1, 100))[0])
    assert sorted(order) == list(range(100))
    assert set(order[:10]) != set(range(10))
    # real differences still dominate the tie-break key
    pred[7] = 1.0
    assert _rank_order(pred, _tie_keys((1, 100))[0])[0] == 7
