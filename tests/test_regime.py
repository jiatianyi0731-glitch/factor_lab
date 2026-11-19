"""第 3 步（regime/）的测试：R1 输入、R2 拟合、R3 滤波不泄漏、R4 仓位和成本。"""
import numpy as np
import pandas as pd
import pytest

from regime import hmm, settings
from regime.features import Scaler, log_returns, observations, realized_vol
from regime.strategy import position_returns, regime_positions

from tests.conftest import real_panel_or_skip


# ----------------------------------------------------------------------------
# 合成数据：已知真实状态的两状态马尔可夫链
# ----------------------------------------------------------------------------
def make_regime_prices(n_days: int = 1600, seed: int = 0, start: str = "2005-01-03"):
    rng = np.random.default_rng(seed)
    A = np.array([[0.99, 0.01], [0.03, 0.97]])
    mu, sd = np.array([0.0005, -0.001]), np.array([0.007, 0.025])
    s = np.zeros(n_days, dtype=int)
    for t in range(1, n_days):
        s[t] = rng.choice(2, p=A[s[t - 1]])
    r = rng.normal(mu[s], sd[s])
    dates = pd.bdate_range(start, periods=n_days)
    price = pd.Series(100 * np.exp(np.cumsum(r)), index=dates)
    return price, pd.Series(s, index=dates)


@pytest.fixture(scope="module")
def synth():
    price, states = make_regime_prices()
    obs = observations(price)
    return price, states, obs


@pytest.fixture(scope="module")
def synth_fit(synth):
    _, _, obs = synth
    scaler = Scaler.fit(obs)
    params = hmm.fit_hmm(scaler.transform(obs), 2, n_init=3)
    return scaler, params


def _perturb_after(series: pd.Series, t, seed: int = 1) -> pd.Series:
    """把 t 之后的值全部换成随机数（保持为正的价格）。"""
    rng = np.random.default_rng(seed)
    out = series.copy()
    after = out.index > t
    out[after] = np.exp(rng.normal(4.0, 1.0, after.sum()))
    return out


# ----------------------------------------------------------------------------
# R1 输入
# ----------------------------------------------------------------------------
def test_observations_definition():
    p = pd.Series([100.0, 101.0, 99.0, 99.5, 102.0, 101.0],
                  index=pd.bdate_range("2020-01-01", periods=6))
    obs = observations(p, window=3)
    r = np.log(p / p.shift(1))
    expected_rv = np.sqrt((r.iloc[1:4] ** 2).mean() * 252)
    assert obs.index[0] == p.index[3]                       # 前 window 天没有完整波动率
    assert obs["ret"].iloc[0] == pytest.approx(r.iloc[3])
    assert obs["log_rv"].iloc[0] == pytest.approx(np.log(expected_rv))
    assert realized_vol(log_returns(p), 3).iloc[3] == pytest.approx(expected_rv)


def test_observations_no_lookahead(synth):
    price, _, obs = synth
    for t in [obs.index[30], obs.index[500], obs.index[-50]]:
        obs2 = observations(_perturb_after(price, t))
        pd.testing.assert_frame_equal(obs.loc[:t], obs2.loc[:t])


def test_scaler_uses_only_training_window(synth):
    _, _, obs = synth
    train = obs.iloc[:600]
    sc = Scaler.fit(train)
    assert np.allclose(sc.transform(train).mean(axis=0), 0, atol=1e-12)
    assert np.allclose(sc.transform(train).std(axis=0), 1)
    # 测试期数据变化不影响标准化参数
    sc2 = Scaler.fit(pd.concat([train, obs.iloc[600:] * 5]).iloc[:600])
    assert np.array_equal(sc.mean, sc2.mean) and np.array_equal(sc.std, sc2.std)


# ----------------------------------------------------------------------------
# R2 拟合
# ----------------------------------------------------------------------------
def test_fit_sorted_by_volatility_and_recovers_states(synth, synth_fit):
    _, states, obs = synth
    scaler, params = synth_fit
    v = params.covars[:, 0, 0]
    assert np.all(np.diff(v) > 0)                            # 状态 0 最平静
    assert params.transmat.diagonal().min() > 0.9
    assert len(params.info["init_logliks"]) == 3
    assert params.loglik == pytest.approx(max(params.info["init_logliks"]))
    filt = hmm.forward_filter(scaler.transform(obs), params)
    acc = ((filt[:, 1] > 0.5).astype(int) == states.reindex(obs.index).to_numpy()).mean()
    assert acc > 0.8      # log_rv 是 20 天窗口，本身滞后于真实状态，所以不会接近 100%


def test_relabelling_is_a_pure_permutation(synth, synth_fit):
    _, _, obs = synth
    scaler, params = synth_fit
    X = scaler.transform(obs)
    swapped = params.permuted([1, 0])
    f1, ll1 = hmm.forward_filter(X, params, return_loglik=True)
    f2, ll2 = hmm.forward_filter(X, swapped, return_loglik=True)
    assert ll1 == pytest.approx(ll2)
    assert np.allclose(f1, f2[:, ::-1])
    assert np.array_equal(swapped.sorted_by_vol().means, params.means)


# ----------------------------------------------------------------------------
# R3 前向滤波
# ----------------------------------------------------------------------------
def test_filter_matches_hmmlearn_likelihood_and_last_day(synth, synth_fit):
    _, _, obs = synth
    scaler, params = synth_fit
    X = scaler.transform(obs)
    filt, ll = hmm.forward_filter(X, params, return_loglik=True)
    m = params.to_hmmlearn()
    assert ll == pytest.approx(m.score(X), rel=1e-10)
    assert np.allclose(filt.sum(axis=1), 1.0)
    smooth = hmm.smoothed_probs(X, params)
    assert np.allclose(filt[-1], smooth[-1], atol=1e-10)     # 最后一天滤波 = 平滑
    for t in (50, 300, 700):                                 # 每个前缀的最后一天也一样
        assert np.allclose(filt[t], hmm.smoothed_probs(X[:t + 1], params)[-1], atol=1e-10)
    # 中间的日子平滑概率用了未来数据，和滤波概率不同
    assert np.abs(filt[:-1] - smooth[:-1]).max() > 0.1


@pytest.mark.parametrize("cut", [0, 1, 100, 777, 1200])
def test_filter_unchanged_when_future_appended(synth, synth_fit, cut):
    """R3 核心测试：在第 t 天之后追加任意数据，第 t 天及以前的滤波概率逐位不变。"""
    _, _, obs = synth
    scaler, params = synth_fit
    X = scaler.transform(obs)
    base = hmm.forward_filter(X[:cut + 1], params)
    rng = np.random.default_rng(cut)
    for extra in (rng.normal(0, 1, (1, 2)), rng.normal(0, 5, (300, 2)), X[cut + 1:]):
        longer = hmm.forward_filter(np.vstack([X[:cut + 1], extra]), params)
        assert np.array_equal(longer[:cut + 1], base)


def test_smoothed_probs_do_change_when_future_appended(synth, synth_fit):
    """反面对照：hmmlearn 的 predict_proba（平滑）在追加数据后会变，说明它不能用来回测。"""
    _, _, obs = synth
    scaler, params = synth_fit
    X = scaler.transform(obs)
    full = hmm.smoothed_probs(X, params)
    filt = hmm.forward_filter(X, params)
    # 在滤波概率还不确定（0.1–0.9）的日子截断：平滑概率在截断点上等于滤波概率，
    # 加上后面的数据后就变了
    cuts = np.where((filt[:-30, 1] > 0.1) & (filt[:-30, 1] < 0.9))[0][:20]
    assert len(cuts) >= 5
    diffs = [np.abs(hmm.smoothed_probs(X[:c + 1], params)[c] - full[c]).max() for c in cuts]
    assert max(diffs) > 0.2


def test_walk_forward_filter_is_point_in_time(synth):
    """整条流程（价格 -> 观测 -> 每年扩展窗口重新拟合 -> 滤波）：把 t 之后的价格改成随机数，
    第 t 天及以前的滤波概率逐位不变；标准化参数只用拟合年份之前的数据。"""
    price, _, _ = synth
    kw = dict(n_states=2, first_test_year=2007, n_init=2)
    base = hmm.walk_forward_filter(observations(price), **kw)
    assert base.filtered.index[0] >= pd.Timestamp("2007-01-01")
    for f in base.fits:
        assert f.train_end < pd.Timestamp(f"{f.year}-01-01")
        tr = observations(price).loc[:f.train_end]
        assert np.array_equal(f.scaler.mean, Scaler.fit(tr).mean)
    for t in [pd.Timestamp("2007-01-02"), pd.Timestamp("2007-06-29"), pd.Timestamp("2008-03-03")]:
        t = base.filtered.index[base.filtered.index.get_indexer([t], method="bfill")[0]]
        other = hmm.walk_forward_filter(observations(_perturb_after(price, t)), **kw)
        pd.testing.assert_frame_equal(base.filtered.loc[:t], other.filtered.loc[:t], check_exact=True)
        # 截断数据（只给到 t）结果也一样
        trunc = hmm.walk_forward_filter(observations(price.loc[:t]), **kw)
        pd.testing.assert_frame_equal(base.filtered.loc[:t], trunc.filtered, check_exact=True)


# ----------------------------------------------------------------------------
# R4 仓位和成本
# ----------------------------------------------------------------------------
def _p(vals):
    return pd.Series(vals, index=pd.bdate_range("2020-01-01", periods=len(vals)), dtype=float)


def test_positions_confirmation():
    p = _p([0.1, 0.9, 0.1, 0.9, 0.9, 0.9, 0.2, 0.9, 0.2, 0.2, 0.2])
    assert regime_positions(p, 0.5, 0.0, confirm=1).tolist() == \
        [1, 0, 1, 0, 0, 0, 1, 0, 1, 1, 1]
    assert regime_positions(p, 0.5, 0.0, confirm=2).tolist() == \
        [1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1]
    assert regime_positions(p, 0.5, 0.5, confirm=3).tolist() == \
        [1, 1, 1, 1, 1, 0.5, 0.5, 0.5, 0.5, 0.5, 1]
    assert regime_positions(p, 0.95, 0.0, confirm=1).eq(1).all()


def test_positions_no_lookahead():
    rng = np.random.default_rng(3)
    p = _p(rng.uniform(0, 1, 400))
    base = regime_positions(p, 0.7, 0.0, confirm=3)
    for cut in (0, 10, 199, 398):
        q = p.copy()
        q.iloc[cut + 1:] = rng.uniform(0, 1, len(q) - cut - 1)
        pd.testing.assert_series_equal(regime_positions(q, 0.7, 0.0, 3).iloc[:cut + 1],
                                       base.iloc[:cut + 1])


def test_position_returns_timing_and_cost():
    idx = pd.bdate_range("2020-01-01", periods=5)
    R = pd.Series([np.nan, 0.01, -0.02, 0.03, 0.01], index=idx)
    pos = pd.Series([1.0, 1.0, 0.0, 0.0, 0.5], index=idx)
    net = position_returns(pos, R, cost_bps=10)
    c = 10 / 1e4
    # day1: 持有 1 * 1%，加上第 0 天建仓成本；day2: 持有 1 * -2%，收盘卖出 1；day3: 现金；day4: 现金，收盘买 0.5
    expected = [0.01 - c, -0.02 - c, 0.0, 0.0 - 0.5 * c]
    assert net.index.tolist() == idx[1:].tolist()
    assert np.allclose(net.to_numpy(), expected)
    # 不扣成本时就是仓位乘次日收益
    assert np.allclose(position_returns(pos, R, 0).to_numpy(), [0.01, -0.02, 0.0, 0.0])


# ----------------------------------------------------------------------------
# 真实数据的冒烟测试（没有缓存就跳过）
# ----------------------------------------------------------------------------
def test_real_spy_high_vol_state_covers_crises():
    panel = real_panel_or_skip()
    spy = panel.spy["adj_close"]
    obs = observations(spy[spy.index < settings.DEV_END])
    _, params, filt, smooth = hmm.full_sample_fit(obs, 2, n_init=2)
    high = smooth["p1"]
    assert high.loc["2008-10-01":"2009-03-31"].gt(0.5).mean() > 0.9
    assert high.loc["2020-03-09":"2020-03-31"].gt(0.5).mean() > 0.9
    assert high.loc["2017-01-01":"2017-12-31"].gt(0.5).mean() < 0.1
    assert params.transmat.diagonal().min() > 0.95
