"""第 2 步 V5：波动率目标仓位的时间对齐、不调整区间、成本，以及选股组合的日收益重建。"""
import numpy as np
import pandas as pd
import pytest

from backtest import backtest_long_only
from cv import week_end_dates
from tests.test_features import corrupt_after
from vol.portfolio import basket_vol_features, daily_portfolio_returns, weekly_targets
from vol.targeting import apply_positions, buy_and_hold, vol_target_returns, vol_target_weights


@pytest.fixture
def rets():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2015-01-01", periods=400)
    return pd.Series(rng.normal(0.0004, 0.01, 400), idx)


def test_signal_applies_to_next_day(rets):
    w = pd.Series(0.0, rets.index)
    w.iloc[100] = 1.0           # 只在第 100 天收盘决定满仓一天
    w.iloc[101:] = 0.0
    res = apply_positions(rets, w, band=0.0, cost_bps=0.0)
    assert res.weights.loc[rets.index[101]] == 1.0
    assert res.weights.loc[rets.index[100]] == 0.0
    assert np.isclose(res.returns.loc[rets.index[101]], rets.iloc[101])
    assert res.returns.drop(rets.index[101]).abs().max() == 0


def test_future_forecasts_do_not_change_past(rets):
    f = pd.Series(np.linspace(0.1, 0.3, 400), rets.index)
    a = vol_target_returns(rets, f, 0.12)
    f2 = f.copy()
    t = rets.index[250]
    f2[f2.index > t] = np.random.default_rng(1).uniform(0.05, 0.6, (f2.index > t).sum())
    b = vol_target_returns(rets, f2, 0.12)
    # 第 t 天的预测决定第 t+1 天的仓位，所以到第 t+1 天为止的收益都不变
    upto = rets.index[251]
    pd.testing.assert_series_equal(a.returns[:upto], b.returns[:upto])
    assert not a.returns[upto:].iloc[1:].equals(b.returns[upto:].iloc[1:])


def test_weight_rule_and_cap():
    f = pd.Series([0.06, 0.12, 0.24, np.nan])
    w = vol_target_weights(f, 0.12)
    assert w.iloc[0] == 1.0 and w.iloc[1] == 1.0 and np.isclose(w.iloc[2], 0.5) and np.isnan(w.iloc[3])


def test_band_and_costs(rets):
    tw = pd.Series(0.5, rets.index)
    tw.iloc[50:] = 0.53     # 变化 3 个百分点 < 5，不调
    tw.iloc[100:] = 0.60    # 相对漂移后的仓位变化 > 5，调
    res = apply_positions(rets, tw, band=0.05, cost_bps=10)
    trades = res.turnover[res.turnover > 0]
    assert res.cost.iloc[0] == pytest.approx(0.5 * 10 / 1e4)  # 初始建仓计成本
    assert res.turnover.iloc[0] == 0                          # 但不计入换手
    assert (trades.index >= rets.index[101]).all()
    assert (res.turnover[(res.turnover > 0)] >= 0.05 - 1e-12).all()
    # 不调仓的日子仓位随价格漂移
    i = 60
    w0, r = res.weights.iloc[i - 1], rets.loc[res.weights.index[i - 1]]  # 前一天持有 w0、赚了 r
    assert np.isclose(res.weights.iloc[i], w0 * (1 + r) / (1 + w0 * r))


def test_buy_and_hold_equals_asset(rets):
    res = buy_and_hold(rets, cost_bps=0.0)
    pd.testing.assert_series_equal(res.returns.rename(None), rets.iloc[1:].rename(None), check_freq=False)
    assert (res.weights == 1).all() and res.stats()["turnover_per_year"] == 0


def test_low_forecast_means_full_position_high_forecast_less(rets):
    f = pd.Series(0.3, rets.index)
    f.iloc[200:] = 0.08
    res = vol_target_returns(rets, f, 0.15, band=0.0, cost_bps=0)
    assert np.isclose(res.weights.iloc[100], 0.5)
    assert res.weights.iloc[-1] == 1.0


def test_daily_portfolio_compounds_to_weekly_backtest(synth_panel):
    p = synth_panel
    rng = np.random.default_rng(5)
    pred = pd.DataFrame(rng.normal(size=p.adj_close.shape), index=p.dates, columns=p.tickers)
    pred = pred.where(p.adj_close.notna())
    rebal = week_end_dates(p.dates)[2:]
    daily, targets, weekly = daily_portfolio_returns(pred, p.adj_close, rebal, cost_bps=10)
    wk = (1 + daily).groupby(np.searchsorted(rebal, daily.index, side="left")).prod() - 1
    assert np.allclose(wk.to_numpy(), weekly.returns.to_numpy(), atol=1e-12)
    ref = backtest_long_only(pred, p.adj_close, rebal, cost_bps=10)
    pd.testing.assert_series_equal(weekly.returns, ref.returns)
    assert np.allclose(targets.sum(axis=1), 1)


def test_basket_features_no_lookahead(synth_panel):
    p = synth_panel
    rng = np.random.default_rng(6)
    pred = pd.DataFrame(rng.normal(size=p.adj_close.shape), index=p.dates, columns=p.tickers)
    pred = pred.where(p.adj_close.notna())
    rebal = week_end_dates(p.dates)[30:]
    targets = weekly_targets(pred, p.adj_close, rebal)
    t = p.dates[450]
    a = basket_vol_features(targets, p.adj_close)
    b = basket_vol_features(targets, corrupt_after(p, t).adj_close)
    pd.testing.assert_frame_equal(a[a.index <= t], b[b.index <= t])
    assert a.index.is_unique and a.loc[a.index <= t].notna().all().all()
