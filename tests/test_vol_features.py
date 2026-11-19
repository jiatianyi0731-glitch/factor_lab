"""第 2 步：目标、特征、基准的时间点正确性（未来数据测试，总则第 2 条）。"""
import numpy as np
import pandas as pd
import pytest

import config
from data.loader import FIELDS, Panel
from tests.test_features import corrupt_after
from vol import features as VF
from vol import settings as S
from vol.baselines import HARModel, ewma_vol, hist_vol
from vol.data import filled_mask, load_vix, log_returns
from vol.target import forward_rv, log_forward_rv, trailing_rv


def with_spy(panel: Panel, ticker: str = "T00") -> Panel:
    """合成面板没有 SPY：拿一只股票当 SPY。"""
    spy = pd.DataFrame({f: getattr(panel, f)[ticker] for f in FIELDS})
    return Panel(**{f: getattr(panel, f) for f in FIELDS}, spy=spy)


def _upto(x, t):
    d = x.index.get_level_values(0)
    return x[d <= t]


def _assert_same_upto(a, b, t):
    a, b = _upto(a, t), _upto(b, t)
    if isinstance(a, pd.DataFrame):
        pd.testing.assert_frame_equal(a, b)
    else:
        pd.testing.assert_series_equal(a, b)
    assert np.isfinite(np.asarray(a, float)).any()


SPY_FEATURES = {
    "har_d": lambda p: VF.har_d(p.spy["adj_close"]),
    "har_w": lambda p: VF.har_w(p.spy["adj_close"]),
    "har_m": lambda p: VF.har_m(p.spy["adj_close"]),
    "abs_ret": lambda p: VF.abs_ret(p.spy["adj_close"]),
    "parkinson": lambda p: VF.parkinson(p.spy["high"], p.spy["low"]),
    "volume_chg": lambda p: VF.volume_chg(p.spy["volume"]),
    "neg_ret": lambda p: VF.neg_ret(p.spy["adj_close"]),
    "log_vix": lambda p: VF.log_vix(p.spy["close"] / 5),  # 合成「VIX」：任意正序列
    "hist_vol": lambda p: hist_vol(p.spy["adj_close"]),
    "ewma_vol": lambda p: ewma_vol(p.spy["adj_close"]),
    "build_spy_features": lambda p: VF.build_spy_features(p.spy, p.spy["close"] / 5),
}

STOCK_FEATURES = {
    "har_m_wide": lambda p: VF.har_m(p.adj_close),
    "parkinson_wide": lambda p: VF.parkinson(p.high, p.low),
    "volume_chg_wide": lambda p: VF.volume_chg(p.volume),
    "hist_vol_wide": lambda p: hist_vol(p.adj_close),
    "ewma_vol_wide": lambda p: ewma_vol(p.adj_close),
    "filled_mask": lambda p: filled_mask(p),
    "build_stock_features": lambda p: VF.build_stock_features(p),
}


def test_every_feature_column_is_covered():
    assert set(VF.SPY_COLS) <= set(SPY_FEATURES)
    assert set(VF.BASE_COLS) <= set(SPY_FEATURES)


@pytest.mark.parametrize("name", list(SPY_FEATURES))
@pytest.mark.parametrize("t_idx", [120, 400, 650])
def test_spy_feature_no_lookahead(synth_panel, name, t_idx):
    p = with_spy(synth_panel)
    t = p.dates[t_idx]
    f = SPY_FEATURES[name]
    a, b = f(p), f(with_spy(corrupt_after(synth_panel, t)))
    _assert_same_upto(a, b, t)
    later = a.index > t + pd.Timedelta(days=40)
    assert not np.allclose(np.nan_to_num(np.asarray(a[later], float)), np.nan_to_num(np.asarray(b[later], float)))


@pytest.mark.parametrize("name", list(STOCK_FEATURES))
@pytest.mark.parametrize("t_idx", [150, 500])
def test_stock_feature_no_lookahead(synth_panel, name, t_idx):
    p = with_spy(synth_panel)
    t = p.dates[t_idx]
    f = STOCK_FEATURES[name]
    _assert_same_upto(f(p), f(with_spy(corrupt_after(synth_panel, t))), t)


def test_target_uses_only_t_to_t_plus_5(synth_panel):
    adj = synth_panel.adj_close["T00"]
    lr = log_returns(adj)
    y = forward_rv(lr)
    i = 300
    expected = np.sqrt(np.mean(lr.iloc[i + 1:i + 6] ** 2) * 252)
    assert np.isclose(y.iloc[i], expected)
    t = adj.index[i]
    # 第 t+5 天之后的数据改了，第 t 天的目标不变；第 t+1 天的改了，目标就变
    p_far = corrupt_after(synth_panel, adj.index[i + 5])
    p_near = corrupt_after(synth_panel, t)
    y_far = forward_rv(log_returns(p_far.adj_close["T00"]))
    y_near = forward_rv(log_returns(p_near.adj_close["T00"]))
    assert y_far.iloc[i] == y.iloc[i]
    assert y_near.iloc[i] != y.iloc[i]
    # 第 t-1 天的目标不含第 t+5 天（只到 t+4）
    assert y_far.iloc[i - 1] == y.iloc[i - 1]
    # 最后 5 天没有完整的未来窗口 -> NaN，不是 0
    assert y.iloc[-5:].isna().all() and y.iloc[-6:-5].notna().all()
    assert log_forward_rv(lr).iloc[-5:].isna().all()


def test_trailing_rv_definition(synth_panel):
    lr = log_returns(synth_panel.adj_close["T00"])
    i = 200
    assert np.isclose(trailing_rv(lr, 22).iloc[i], np.sqrt(np.mean(lr.iloc[i - 21:i + 1] ** 2) * 252))
    assert np.isclose(np.exp(VF.har_d(synth_panel.adj_close["T00"]).iloc[i]),
                      max(abs(lr.iloc[i]) * np.sqrt(252), S.RV_FLOOR))


def test_ewma_recursion(synth_panel):
    adj = synth_panel.adj_close["T00"]
    r2 = log_returns(adj) ** 2
    e = ewma_vol(adj) ** 2 / 252
    i = 300
    assert np.isclose(e.iloc[i], S.EWMA_LAMBDA * e.iloc[i - 1] + (1 - S.EWMA_LAMBDA) * r2.iloc[i])


def test_parkinson_definition(synth_panel):
    h, l = synth_panel.high["T00"], synth_panel.low["T00"]
    v = np.exp(VF.parkinson(h, l).iloc[50])
    assert np.isclose(v, np.sqrt(np.log(h.iloc[50] / l.iloc[50]) ** 2 / (4 * np.log(2)) * 252))


def test_filled_days_detected_and_excluded(synth_panel):
    # 合成数据里 T02 的第 100-102 天被删掉，loader 向前填充了 -> 这 3 天应被识别
    fm = filled_mask(synth_panel)["T02"]
    d = synth_panel.dates
    assert fm.loc[d[100]:d[102]].all() and not fm.loc[d[103]]
    assert fm.sum() <= 3 + 5 + 1
    valid = VF.stock_valid_mask(synth_panel, synth_panel.adj_close.notna())["T02"]
    assert not valid.loc[d[95]:d[102 + 21]].any()   # 未来 5 天或过去 22 天里有填充日
    assert valid.loc[d[130]]


def test_har_recovers_coefficients():
    rng = np.random.default_rng(0)
    n = 5000
    X = pd.DataFrame(rng.normal(-2, 0.5, (n, 3)), columns=VF.HAR_COLS)
    beta = np.array([-0.3, 0.1, 0.3, 0.5])
    y = pd.Series(beta[0] + X.to_numpy() @ beta[1:] + rng.normal(0, 0.1, n))
    m = HARModel().fit(X, y)
    assert np.allclose(m.coef_, beta, atol=0.02)
    assert np.allclose(m.predict(X), beta[0] + X.to_numpy() @ beta[1:], atol=0.05)


def test_vix_cache_excludes_holdout():
    if not S.VIX_PATH.exists():
        pytest.skip("VIX 缓存不存在（python -m vol.data --download-vix）")
    v = load_vix()
    assert v.index.max() < config.HOLDOUT_START
    assert v.between(5, 100).all()
    full = load_vix(include_holdout=True)
    assert full.index.max() >= config.HOLDOUT_START
