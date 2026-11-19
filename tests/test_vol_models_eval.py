"""第 2 步：walk-forward 预测的时间点正确性、校准，以及 V4 评估指标。"""
import numpy as np
import pandas as pd
import pytest

from cv import walk_forward_splits
from models import LGBMModel
from tests.test_features import corrupt_after
from tests.test_vol_features import with_spy
from vol import features as VF
from vol.baselines import HARModel
from vol.evaluation import loss_table, mean_nw_t, mincer_zarnowitz, mse_log, qlike
from vol.models import HARBoost, variance_scale, walk_forward_vol


def small_lgbm():
    return LGBMModel(params=dict(num_leaves=4, min_data_in_leaf=20, learning_rate=0.1), max_rounds=50,
                     early_stopping=10, n_jobs=1)


MAKERS = {"har": HARModel, "lgbm": small_lgbm, "har_lgbm": lambda: HARBoost(small_lgbm)}


def _spy_xy(panel):
    X = VF.build_spy_features(panel.spy, panel.spy["close"] / 5)
    return X, VF.spy_target(panel.spy)


def _splits(panel):
    return walk_forward_splits(panel.dates[30:], train_years=1, test_months=6)


@pytest.mark.parametrize("name", list(MAKERS))
def test_walk_forward_predictions_no_lookahead(synth_panel, name):
    """把第 t 天之后的价格全改成随机数，第 t 天及以前的样本外预测（含方差缩放）完全不变。"""
    p = with_spy(synth_panel)
    sp = _splits(p)
    assert len(sp) >= 2
    t = sp[1][1][40]  # 第二个测试期中间的某天
    X, y = _spy_xy(p)
    a, info, _ = walk_forward_vol(MAKERS[name], X, y, sp)
    p2 = with_spy(corrupt_after(synth_panel, t))
    X2, y2 = _spy_xy(p2)
    b, _, _ = walk_forward_vol(MAKERS[name], X2, y2, sp)
    pd.testing.assert_frame_equal(a[a.index <= t], b[b.index <= t])
    assert not np.allclose(a.loc[a.index > t, "log_pred"], b.loc[b.index > t, "log_pred"])


def test_training_targets_end_before_test(synth_panel):
    """训练窗口最后一天的目标用到 train_end+5 天的价格，必须早于测试期第一天。"""
    p = with_spy(synth_panel)
    X, y = _spy_xy(p)
    _, info, _ = walk_forward_vol(HARModel, X, y, _splits(p))
    d = p.dates
    for rec in info:
        assert d.get_loc(rec["train_end"]) + 5 < d.get_loc(rec["test_start"])


def test_stock_panel_walk_forward_runs(synth_panel):
    p = with_spy(synth_panel)
    X, y = VF.stock_dataset(p, p.adj_close.notna())
    pred, info, _ = walk_forward_vol(HARModel, X, y, _splits(p))
    assert isinstance(pred.index, pd.MultiIndex) and pred["log_pred"].notna().all()
    assert all(r["var_scale"] > 0 for r in info)


def test_shuffled_labels_destroy_fit(synth_panel):
    p = with_spy(synth_panel)
    X, y = _spy_xy(p)
    sp = _splits(p)
    a, _, _ = walk_forward_vol(HARModel, X, y, sp)
    b, _, _ = walk_forward_vol(HARModel, X, y, sp, shuffle_labels=True)
    yy = y.reindex(a.index)
    assert np.nanmean(mse_log(yy, a.log_pred)) < np.nanmean(mse_log(yy, b.log_pred))


def test_variance_scale_is_qlike_optimal():
    rng = np.random.default_rng(1)
    y = rng.normal(-2, 0.4, 20000)
    p = y + rng.normal(0, 0.3, 20000) - 0.1
    c = variance_scale(y, p)
    q = lambda k: qlike(y, k * np.exp(2 * p)).mean()
    assert q(c) <= min(q(c * 0.9), q(c * 1.1))


def test_qlike_and_mse():
    y = np.log(np.array([0.1, 0.2, 0.3]))
    assert np.allclose(qlike(y, np.exp(2 * y)), 0)
    assert np.allclose(mse_log(y, y), 0)
    # 同样的对数误差，低估的 QLIKE 惩罚更大
    under = qlike(y, np.exp(2 * (y - 0.3)))
    over = qlike(y, np.exp(2 * (y + 0.3)))
    assert (under > over).all() and (over > 0).all()


def test_mincer_zarnowitz():
    rng = np.random.default_rng(2)
    f = rng.normal(-2, 0.5, 3000)
    perfect = mincer_zarnowitz(f, f)
    assert np.isclose(perfect["a"], 0, atol=1e-9) and np.isclose(perfect["b"], 1) and np.isclose(perfect["r2"], 1)
    actual = 0.5 + 0.8 * f + rng.normal(0, 0.2, 3000)
    mz = mincer_zarnowitz(actual, f)
    assert abs(mz["b"] - 0.8) < 3 * mz["se_b"] and mz["t_b_eq_1"] < -3


def test_newey_west_mean_t():
    rng = np.random.default_rng(3)
    m, t = mean_nw_t(rng.normal(0, 1, 5000))
    assert abs(t) < 4
    m, t = mean_nw_t(rng.normal(0.2, 1, 5000))
    assert t > 5


def test_loss_table():
    rng = np.random.default_rng(4)
    idx = pd.date_range("2020-01-01", periods=500)
    y = pd.Series(rng.normal(-2, 0.4, 500), idx)
    good = y + rng.normal(0, 0.1, 500)
    bad = y + rng.normal(0, 0.4, 500)
    tab = loss_table(y, {"har": (bad, np.exp(2 * bad)), "good": (good, np.exp(2 * good))}, benchmark="har")
    assert tab.loc["har", "MSE 相对 HAR"] == 0
    assert tab.loc["good", "MSE 相对 HAR"] > 0.5 and tab.loc["good", "MSE DM t"] > 3
