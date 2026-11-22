"""评审后的稳健性补充（capstone/robust_*.py）的测试：只用合成数据和开发期数据，不读保留集。

A. 次日开盘成交（``capstone.robust_exec``）
   1. 复权开盘价在拆股日是连续的（真实数据：NVDA 2024-06-10、AAPL 2020-08-31）；
   2. 收盘成交时和原来的 ``daily_long_only`` / ``vol_target_returns`` 逐位相同；
   3. 次日开盘成交：周收益 = 选中股票「t+1 开盘 → 下一次 t'+1 开盘」的简单平均（独立的朴素算法）；
      信号后的隔夜跳空归旧持仓；改掉第 t 天收盘之后的价格，第 t 天及以前的收益不变；
   4. 隔夜 + 日内 = 总收益（对数可加）。
B. 多重检验（``capstone.robust_stats``）
   5. DSR 复现 Bailey & López de Prado (2014) 的数值例子；PSR、最大夏普期望在已知分布上用蒙特卡洛检查；
   6. Bonferroni / Holm / BH 的手算例子，BH 和 scipy 一致，全局原假设下 Holm 的族错误率 ≤ 5%；
   7. SPA / Reality Check：原假设下拒绝率接近名义水平，有真实超额时能拒绝。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import config
from capstone import robust_exec as rx
from capstone import robust_stats as rs
from capstone.portfolio import basket_ewma, daily_long_only
from data.loader import load_prices
from vol.targeting import vol_target_returns


# ----------------------------------------------------------------------------
# 合成数据：有隔夜跳空的 OHLC
# ----------------------------------------------------------------------------
def synth_ohlc(n_days=600, n_tickers=30, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2012-01-02", periods=n_days)
    on = rng.normal(0.0002, 0.008, (n_days, n_tickers))
    idr = rng.normal(0.0002, 0.012, (n_days, n_tickers))
    logc = np.cumsum(on + idr, axis=0)
    close = 50 * np.exp(logc)
    open_ = 50 * np.exp(logc - idr)
    cols = [f"T{j:02d}" for j in range(n_tickers)]
    C = pd.DataFrame(close, dates, cols)
    O = pd.DataFrame(open_, dates, cols)
    C.iloc[:40, 1] = np.nan          # 晚上市
    O.iloc[:40, 1] = np.nan
    return O, C


@pytest.fixture(scope="module")
def ohlc():
    return synth_ohlc()


def rand_pred(C, seed=1):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(size=C.shape), C.index, C.columns).where(C.notna())


# ----------------------------------------------------------------------------
# A1. 复权开盘价
# ----------------------------------------------------------------------------
@pytest.fixture(scope="module")
def real_prices():
    if not config.PRICES_PATH.exists():
        pytest.skip("没有价格缓存")
    return load_prices()   # 只读 HOLDOUT_START 之前


@pytest.mark.parametrize("ticker,split_day,ratio", [("NVDA", "2024-06-10", 10), ("AAPL", "2020-08-31", 4)])
def test_adjusted_open_continuous_across_splits(real_prices, ticker, split_day, ratio):
    d = real_prices[real_prices["ticker"] == ticker].set_index("date").sort_index()
    t = pd.Timestamp(split_day)
    assert t < config.HOLDOUT_START
    ao = rx.adjusted_open(d["open"], d["close"], d["adj_close"])
    prev = d.index[d.index.get_loc(t) - 1]
    # 拆股当天：复权开盘 / 前一天复权收盘 接近 1（真实隔夜跳空几个百分点以内），而不是 1/ratio
    gap = ao.loc[t] / d.loc[prev, "adj_close"] - 1
    assert abs(gap) < 0.05, gap
    # 前后一周也都连续（门槛 10%：AAPL 2020-09-08 有一次真实的 −5.8% 跳空；漏调拆股会是 −75% / −90%）
    win = d.loc[t - pd.Timedelta(days=8): t + pd.Timedelta(days=8)]
    g = rx.adjusted_open(win["open"], win["close"], win["adj_close"]) / win["adj_close"].shift(1) - 1
    assert g.dropna().abs().max() < 0.10
    assert g.dropna().abs().max() < 1 - 1 / ratio - 0.5
    # 日内段的比例不受复权影响
    np.testing.assert_allclose((d["adj_close"] / ao).loc[win.index], (d["close"] / d["open"]).loc[win.index])
    # 如果缓存里的 open 没按拆股调整（拆股前是 ratio 倍），这个检查会失败：拆股前一天的 open 必须和 close 同量级
    assert 0.7 < d.loc[prev, "open"] / d.loc[prev, "close"] < 1.3


def test_adjusted_open_with_unadjusted_open_and_dividend():
    """合成：open/close 不含分红调整，adj_close 含。复权开盘价算出的隔夜收益 = open / (前收盘 − 分红)。"""
    close = pd.Series([100.0, 101.0, 99.0])
    open_ = pd.Series([99.5, 100.5, 98.0])          # 第 2 天除息 2 元
    factor = pd.Series([1 - 2 / 101.0, 1 - 2 / 101.0, 1.0])  # 除息日（第 2 天）之前的复权因子
    adj = close * factor
    ao = rx.adjusted_open(open_, close, adj)
    assert ao.iloc[2] / adj.iloc[1] - 1 == pytest.approx(98.0 / (101.0 - 2.0) - 1)


# ----------------------------------------------------------------------------
# A2. 收盘成交 = 原来的实现
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("every,buffer", [(1, None), (2, None), (1, 0.2)])
def test_close_execution_matches_daily_long_only(ohlc, every, buffer):
    O, C = ohlc
    pred = rand_pred(C)
    rebal = C.index[60::5]
    ref = daily_long_only(pred, C, rebal, top_frac=0.2, cost_bps=10, every=every, buffer_frac=buffer)
    p = rx.exec_long_only(pred, O, C, rebal, top_frac=0.2, cost_bps=10, every=every, buffer_frac=buffer,
                          execution="close")
    pd.testing.assert_series_equal(p.daily.reindex(ref.daily.index), ref.daily, check_names=False, atol=1e-14,
                                   rtol=0)
    np.testing.assert_allclose(p.weekly.to_numpy(), ref.weekly.to_numpy(), atol=1e-14)
    np.testing.assert_allclose(p.turnover.to_numpy(), ref.turnover.to_numpy())
    pd.testing.assert_frame_equal(p.baskets, ref.baskets)


def test_close_execution_overlay_matches_vol_target_returns(ohlc):
    O, C = ohlc
    pred = rand_pred(C, 2)
    rebal = C.index[60::5]
    port = rx.exec_long_only(pred, O, C, rebal, top_frac=0.2, every=2, execution="close")
    ref_port = daily_long_only(pred, C, rebal, top_frac=0.2, every=2)
    f = basket_ewma(ref_port.baskets, C)
    ref = vol_target_returns(ref_port.daily, f, target_vol=0.15, band=0.05, cost_bps=10)
    ov = rx.exec_overlay(port.steps, rx.vol_target_weights(f, 0.15), C.index, "close", band=0.05, cost_bps=10)
    pd.testing.assert_series_equal(ov.daily.reindex(ref.returns.index), ref.returns, check_names=False,
                                   atol=1e-14, rtol=0)
    assert ov.stats()["avg_weight"] == pytest.approx(ref.stats()["avg_weight"])
    assert ov.stats()["turnover_per_year"] == pytest.approx(ref.stats()["turnover_per_year"])


# ----------------------------------------------------------------------------
# A3. 次日开盘成交
# ----------------------------------------------------------------------------
def test_next_open_weekly_equals_naive_open_to_open(ohlc):
    O, C = ohlc
    pred = rand_pred(C, 3)
    rebal = C.index[60:-1:5]
    p = rx.exec_long_only(pred, O, C, rebal, top_frac=0.2, cost_bps=0, every=1, execution="next_open")
    from backtest import _rank_order, _tie_keys
    P = pred.reindex(index=rebal).to_numpy()
    keys = _tie_keys(P.shape)
    dates = C.index
    for k in range(len(rebal) - 1):
        o = _rank_order(P[k], keys[k])
        sel = C.columns[o[:max(1, int(round(0.2 * len(o))))]]
        i0, i1 = dates.get_loc(rebal[k]), dates.get_loc(rebal[k + 1])
        naive = (O.iloc[i1 + 1][sel] / O.iloc[i0 + 1][sel] - 1).mean()
        assert p.weekly.iloc[k] == pytest.approx(naive, abs=1e-13)


def test_next_open_overnight_gap_belongs_to_old_basket():
    """信号日收盘之后的隔夜跳空：收盘成交时归新持仓，次日开盘成交时归旧持仓。"""
    dates = pd.bdate_range("2020-01-06", periods=12)
    C = pd.DataFrame(100.0, dates, ["A", "B"])
    O = C.copy()
    # 第 5 天（信号日）收盘后 B 隔夜跳涨 10%，之后不动
    O.iloc[6:, 1] = 110.0
    C.iloc[6:, 1] = 110.0
    pred = pd.DataFrame({"A": [1.0] * 12, "B": [0.0] * 12}, index=dates)
    pred.iloc[5] = [0.0, 1.0]           # 第 5 天收盘信号：换成 B
    rebal = dates[[0, 5, 10]]
    close = rx.exec_long_only(pred, O, C, rebal, top_frac=0.5, cost_bps=0, execution="close")
    nxt = rx.exec_long_only(pred, O, C, rebal, top_frac=0.5, cost_bps=0, execution="next_open")
    assert close.daily.loc[dates[6]] == pytest.approx(0.10)      # 收盘成交：新持仓 B 赚到隔夜跳空
    assert nxt.daily.loc[dates[6]] == pytest.approx(0.0)         # 次日开盘：隔夜仍是 A，B 在 110 买入
    assert nxt.overnight.loc[dates[6]] == pytest.approx(0.0)
    assert close.overnight.loc[dates[6]] == pytest.approx(0.10)
    assert close.first_overnight_after_signal().loc[dates[6]] == pytest.approx(0.10)


def test_next_open_overlay_trades_at_open():
    """波动率目标：第 t 天收盘的目标仓位在 t+1 开盘生效，t → t+1 的隔夜段仍是旧仓位。"""
    dates = pd.bdate_range("2020-01-06", periods=6)
    steps = pd.Series(0.0, index=np.arange(1, 12))
    steps.loc[2 * 3] = 0.05       # 第 3 天的隔夜段 +5%
    steps.loc[2 * 3 + 1] = 0.02   # 第 3 天的日内段 +2%
    w = pd.Series([1.0, 1.0, 0.5, 0.5, 0.5, 0.5], index=dates)   # 第 2 天收盘决定减到 0.5
    nxt = rx.exec_overlay(steps, w, dates, "next_open", band=0.0, cost_bps=0.0)
    cls = rx.exec_overlay(steps, w, dates, "close", band=0.0, cost_bps=0.0)
    d3 = dates[3]
    assert nxt.overnight.loc[d3] == pytest.approx(0.05)                 # 隔夜还是满仓
    assert nxt.intraday.loc[d3] == pytest.approx(0.5 * 0.02)            # 开盘调到 0.5
    assert cls.overnight.loc[d3] == pytest.approx(0.5 * 0.05)           # 收盘成交：隔夜已经是 0.5


def test_next_open_no_future_data(ohlc):
    """改掉第 t 天收盘以后的所有价格（包括 t+1 开盘），第 t 天及以前的组合收益完全不变。"""
    O, C = ohlc
    pred = rand_pred(C, 4)
    rebal = C.index[60:-1:5]
    t = C.index[300]
    rng = np.random.default_rng(9)
    O2, C2 = O.copy(), C.copy()
    after = C.index > t
    C2.loc[after] *= np.exp(rng.normal(0, 0.05, C2.loc[after].shape))
    O2.loc[after] *= np.exp(rng.normal(0, 0.05, O2.loc[after].shape))
    pred2 = pred.copy()
    pred2.loc[after] = rng.normal(size=pred2.loc[after].shape)
    for every in (1, 2):
        a = rx.exec_long_only(pred, O, C, rebal, top_frac=0.2, every=every, execution="next_open")
        b = rx.exec_long_only(pred2, O2, C2, rebal, top_frac=0.2, every=every, execution="next_open")
        pd.testing.assert_series_equal(a.daily.loc[:t], b.daily.loc[:t])
        fa, fb = basket_ewma(a.baskets, C), basket_ewma(b.baskets, C2)
        oa = rx.exec_overlay(a.steps, rx.vol_target_weights(fa, 0.15), C.index, "next_open")
        ob = rx.exec_overlay(b.steps, rx.vol_target_weights(fb, 0.15), C.index, "next_open")
        pd.testing.assert_series_equal(oa.daily.loc[:t], ob.daily.loc[:t])
        assert not np.allclose(a.daily.loc[t:].iloc[2:30], b.daily.loc[t:].iloc[2:30])


def test_steps_compound_to_close_to_close(ohlc):
    O, C = ohlc
    pred = rand_pred(C, 5)
    rebal = C.index[60::5]
    for ex in rx.EXECUTIONS:
        p = rx.exec_long_only(pred, O, C, rebal, top_frac=0.2, cost_bps=10, execution=ex)
        np.testing.assert_allclose((1 + p.overnight) * (1 + p.intraday) - 1, p.daily, atol=1e-15)
    # 单只股票：两段复利 = 收盘到收盘
    st = rx.half_day_path(O[["T00"]], C[["T00"]])[:, 0]
    r = pd.Series(st[1:] / st[:-1] - 1, index=np.arange(1, len(st)))
    d, on, idr = rx.steps_to_daily(r, C.index)
    np.testing.assert_allclose(d.iloc[1:], C["T00"].pct_change().iloc[1:], atol=1e-12)


def test_decompose_adds_up(ohlc):
    from capstone.robust_open import decompose
    O, C = ohlc
    pred = rand_pred(C, 6)
    rebal = C.index[60::5]
    p = rx.exec_long_only(pred, O, C, rebal, top_frac=0.2, cost_bps=0, execution="close")
    ones = C.notna().astype(float).where(C.notna())
    ew = rx.exec_long_only(ones, O, C, rebal, top_frac=1.0, cost_bps=0, execution="close")
    idx = p.daily.index
    d = decompose(p.overnight, p.intraday, ew.overnight, ew.intraday, idx, p.all_dates[p.signal_days + 1])
    total = (np.log1p(p.daily) - np.log1p(ew.daily.reindex(idx))).sum() / (len(idx) / 252)
    assert d["隔夜段"] + d["日内段"] == pytest.approx(d["总超额(对数,年化)"])
    assert d["总超额(对数,年化)"] == pytest.approx(total)
    assert d["其中：信号后第一个隔夜"] + d["其余隔夜"] == pytest.approx(d["隔夜段"])


# ----------------------------------------------------------------------------
# B5. PSR / DSR
# ----------------------------------------------------------------------------
def test_dsr_reproduces_paper_example():
    """Bailey & López de Prado (2014) 第 4 节的例子：年化 SR 2.5，T = 1250 天（每年 250 天），
    偏度 −3、峰度 10，N = 100，各试验年化夏普的方差 0.5 → DSR ≈ 0.90。"""
    sr = 2.5 / np.sqrt(250)
    var = 0.5 / 250
    out = rs.deflated_sharpe(sr, 1250, -3.0, 10.0, 100, var)
    assert out["sr0"] * np.sqrt(250) == pytest.approx(1.7878, abs=2e-3)
    assert out["dsr"] == pytest.approx(0.9004, abs=3e-3)


def test_psr_is_calibrated_under_null():
    """真实夏普 = 0 的正态收益：PSR(0) 应该近似均匀分布，P(PSR > 0.95) ≈ 5%。"""
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.01, (4000, 500))
    m = x.mean(1) / x.std(1, ddof=1)
    vals = np.array([rs.psr(s, 0.0, 500) for s in m])
    assert abs(np.mean(vals > 0.95) - 0.05) < 0.012
    assert abs(np.mean(vals > 0.5) - 0.5) < 0.03


def test_psr_with_true_positive_sharpe():
    """真实每期夏普 0.1、T = 400：PSR(0.1) 也应该近似均匀（检验位置不在 0 也对）。"""
    rng = np.random.default_rng(1)
    x = rng.normal(0.001, 0.01, (4000, 400))
    m = x.mean(1) / x.std(1, ddof=1)
    vals = np.array([rs.psr(s, 0.1, 400) for s in m])
    assert abs(np.mean(vals > 0.95) - 0.05) < 0.012


def test_expected_max_sr_matches_monte_carlo():
    """N 个真实夏普为 0 的策略：最大样本夏普的平均值 ≈ SR0（方差用 1/T）。"""
    rng = np.random.default_rng(2)
    T, N = 250, 100
    mx = []
    for _ in range(300):
        x = rng.normal(0, 1, (N, T))
        mx.append((x.mean(1) / x.std(1, ddof=1)).max())
    sr0 = rs.expected_max_sr(N, 1.0 / T)
    assert np.mean(mx) == pytest.approx(sr0, rel=0.05)
    assert rs.expected_max_sr(1, 0.01) == 0.0
    # N 越大门槛越高
    assert rs.expected_max_sr(1000, 0.01) > rs.expected_max_sr(10, 0.01) > 0


def test_dsr_rejects_selected_maximum_under_null():
    """全局原假设下，从 N 个里挑出夏普最大的那个：未折算的 PSR(0) 常常 > 0.95，DSR 只有约 5% 的时候 > 0.95。"""
    rng = np.random.default_rng(3)
    T, N = 500, 50
    psr_hit, dsr_hit = 0, 0
    reps = 300
    for _ in range(reps):
        x = rng.normal(0, 0.01, (N, T))
        s = x.mean(1) / x.std(1, ddof=1)
        best = s.max()
        psr_hit += rs.psr(best, 0.0, T) > 0.95
        dsr_hit += rs.deflated_sharpe(best, T, 0.0, 3.0, N, s.var(ddof=1))["dsr"] > 0.95
    assert psr_hit / reps > 0.5
    assert dsr_hit / reps < 0.12


def test_sharpe_moments_on_known_distribution():
    rng = np.random.default_rng(4)
    x = rng.standard_t(5, 200_000) * 0.01 + 0.0005
    m = rs.sharpe_moments(x)
    assert m["kurt"] == pytest.approx(9.0, rel=0.25)   # t(5) 的峰度 = 3 + 6/(5−4) = 9
    assert abs(m["skew"]) < 0.1
    assert m["T"] == 200_000


# ----------------------------------------------------------------------------
# B6. p 值折算
# ----------------------------------------------------------------------------
def test_bonferroni_holm_bh_hand_example():
    p = np.array([0.01, 0.04, 0.03, 0.005])
    np.testing.assert_allclose(rs.bonferroni(p), [0.04, 0.16, 0.12, 0.02])
    # Holm：排序 0.005, 0.01, 0.03, 0.04 → ×4, ×3, ×2, ×1 = 0.02, 0.03, 0.06, 0.04 → 累计最大 0.02, 0.03, 0.06, 0.06
    np.testing.assert_allclose(rs.holm(p), [0.03, 0.06, 0.06, 0.02])
    # BH：p×4/rank = 0.02, 0.02, 0.04, 0.04 → 从后往前累计最小
    np.testing.assert_allclose(rs.benjamini_hochberg(p), [0.02, 0.04, 0.04, 0.02])
    # 补齐没列出的试验（按 p = 1）：Bonferroni 乘 n_total
    np.testing.assert_allclose(rs.bonferroni([0.01], n_total=50), [0.5])
    np.testing.assert_allclose(rs.holm([0.01], n_total=50), [0.5])
    np.testing.assert_allclose(rs.benjamini_hochberg([0.01], n_total=50), [0.5])
    with pytest.raises(ValueError):
        rs.holm([0.1, 0.2], n_total=1)


def test_bh_matches_scipy():
    rng = np.random.default_rng(5)
    p = np.concatenate([rng.uniform(size=40), rng.uniform(0, 0.01, 10)])
    np.testing.assert_allclose(rs.benjamini_hochberg(p), stats.false_discovery_control(p, method="bh"))


def test_holm_controls_fwer_under_global_null():
    rng = np.random.default_rng(6)
    reps, n = 4000, 30
    p = rng.uniform(size=(reps, n))
    fwer_holm = np.mean([(rs.holm(row) < 0.05).any() for row in p])
    fwer_raw = np.mean((p < 0.05).any(axis=1))
    assert fwer_holm <= 0.06
    assert fwer_raw > 0.7   # 不折算时几乎总会「发现」点什么


def test_p_from_t():
    assert rs.p_from_t(1.6449) == pytest.approx(0.05, abs=1e-4)
    assert rs.p_from_t(1.96, one_sided=False) == pytest.approx(0.05, abs=1e-3)
    assert rs.p_from_t(2.0, df=10) == pytest.approx(stats.t.sf(2.0, 10))


# ----------------------------------------------------------------------------
# B7. Reality Check / SPA
# ----------------------------------------------------------------------------
def test_stationary_bootstrap_block_length():
    rng = np.random.default_rng(7)
    idx = rs.stationary_bootstrap_indices(2000, 50, 10.0, rng)
    breaks = (np.diff(idx, axis=1) % 2000 != 1).mean()
    assert breaks == pytest.approx(0.1, abs=0.01)
    assert idx.min() >= 0 and idx.max() < 2000


def test_spa_size_under_null():
    """K = 10 个相关的策略，期望超额都是 0：p 值 < 5% 的比例接近 5%（300 次模拟的抽样误差约 ±2.5%）。"""
    rng = np.random.default_rng(8)
    reps, T, K = 300, 500, 10
    rej = {"rc": 0, "spa_c": 0, "spa_u": 0}
    for i in range(reps):
        common = rng.normal(0, 0.01, (T, 1))
        d = 0.6 * common + rng.normal(0, 0.008, (T, K))
        out = rs.spa_test(d, n_boot=300, block=5.0, seed=i)
        for k in rej:
            rej[k] += out[k] < 0.05
    for k, v in rej.items():
        assert v / reps < 0.10, (k, v / reps)


def test_spa_power_and_poor_models():
    """一个策略日均超额 0.15%（年化约 38%）、其余 19 个很差：SPA 能拒绝；
    SPA_c ≤ SPA_u（差策略不会稀释检验），RC 也拒绝。"""
    rng = np.random.default_rng(9)
    T, K = 750, 20
    d = rng.normal(0, 0.01, (T, K))
    d[:, 0] += 0.0015
    d[:, 1:] -= 0.002
    out = rs.spa_test(d, n_boot=500, block=10.0, seed=0)
    assert out["best"] == 0
    assert out["spa_c"] < 0.01 and out["rc"] < 0.01
    assert out["spa_l"] <= out["spa_c"] + 1e-12 <= out["spa_u"] + 2e-12


def test_spa_all_bad_models_not_rejected():
    rng = np.random.default_rng(10)
    d = rng.normal(-0.0005, 0.01, (500, 15))
    out = rs.spa_test(d, n_boot=400, seed=1)
    assert out["spa_c"] > 0.3 and out["rc"] > 0.3
