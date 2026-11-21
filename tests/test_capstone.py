"""收尾步骤（capstone/）的测试：只用合成数据和开发期数据，不读保留集。

检查四件事：
1. 日收益重建和第 1 步 ``backtest_long_only`` 的周收益逐期一致（每周、每两周、缓冲区）；
2. ``run_holdout`` 没有确认参数、设定被改过、结果已存在、工作区不干净时都拒绝运行，
   命令行没有任何可调参数，运行时用的是 spec.py 的设定，跑完重新上锁；
3. 保留集在没解锁时读不到（价格、打分），开发期入口读不到 HOLDOUT_START 之后的任何数据；
4. 在合成数据上把「保留集」那条路走一遍：所有评估日期都在保留集起点之后，
   而且改掉某天之后的价格，那天及以前的策略收益完全不变（没有用到未来数据）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import config
from backtest import backtest_long_only
from capstone import data as cdata
from capstone import engine, run_holdout, spec
from capstone.portfolio import basket_ewma, daily_long_only
from data.loader import to_panel
from data.universe import universe_mask
from features import build_features
from labels import make_labels
from pipeline import Dataset
from tests.conftest import make_synthetic_long

SYN_HOLDOUT = pd.Timestamp("2017-01-02")


# ----------------------------------------------------------------------------
# 合成数据
# ----------------------------------------------------------------------------
def synth_long(n_tickers=40, n_days=2000, seed=3, perturb_after=None):
    long = make_synthetic_long(n_tickers=n_tickers, n_days=n_days, seed=seed)
    rng = np.random.default_rng(seed + 1)
    dates = long.loc[long["ticker"] == "T00", "date"]
    r = rng.normal(0.0003, 0.011, len(dates))
    spy = pd.DataFrame({"date": dates.to_numpy(), "ticker": "SPY"})
    spy["adj_close"] = 100 * np.exp(np.cumsum(r))
    for c in ("open", "high", "low", "close"):
        spy[c] = spy["adj_close"]
    spy["volume"] = 1e7
    long = pd.concat([long, spy], ignore_index=True)
    if perturb_after is not None:
        m = long["date"] > pd.Timestamp(perturb_after)
        f = np.exp(rng.normal(0, 0.05, m.sum()))
        for c in ("open", "high", "low", "close", "adj_close"):
            long.loc[m, c] = long.loc[m, c].to_numpy() * f
    return long


def synth_bundle(period="synthetic_holdout", perturb_after=None):
    panel = to_panel(synth_long(perturb_after=perturb_after), benchmark="SPY")
    mask = universe_mask(panel, members=panel.tickers)
    X = build_features(panel, mask)
    y = make_labels(panel, mask).reindex(X.index)
    ds = Dataset(panel, mask, X, y, panel.dates[config.FEATURE_WARMUP_DAYS:])
    tick = list(panel.tickers)
    cons = pd.DataFrame({"ticker": tick,
                         "date_added": ["2016-06-01" if i % 7 == 0 else ("2017-03-01" if i % 5 == 0 else "2000-01-01")
                                        for i in range(len(tick))]})
    return cdata.Bundle(period, ds, SYN_HOLDOUT, constituents=cons)


@pytest.fixture(scope="module")
def ho_bundle():
    return synth_bundle()


@pytest.fixture(scope="module")
def ho_pred(ho_bundle):
    return engine.predictions(ho_bundle, "lgbm", "price")


# ----------------------------------------------------------------------------
# 1. 日收益重建
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("every,buffer", [(1, None), (2, None), (1, 0.2), (3, None)])
def test_daily_returns_compound_to_step1_backtest(synth_panel, every, buffer):
    rng = np.random.default_rng(0)
    adj = synth_panel.adj_close
    pred = pd.DataFrame(rng.normal(size=adj.shape), index=adj.index, columns=adj.columns).where(adj.notna())
    rebal = adj.index[300::5]
    port = daily_long_only(pred, adj, rebal, top_frac=0.2, cost_bps=10, every=every, buffer_frac=buffer)
    ref = backtest_long_only(pred, adj, rebal, top_frac=0.2, cost_bps=10, every=every, buffer_frac=buffer)
    comp = (1 + port.daily).groupby(np.searchsorted(rebal[1:], port.daily.index)).prod() - 1
    np.testing.assert_allclose(comp.to_numpy(), ref.returns.to_numpy(), atol=1e-12)
    np.testing.assert_allclose(port.weekly.to_numpy(), ref.returns.to_numpy(), atol=1e-12)
    assert port.avg_turnover == pytest.approx(ref.avg_turnover)
    assert port.daily.index.min() > rebal[0] and port.daily.index.max() == rebal[-1]
    # 篮子在不交易的周保持不变
    held = port.baskets.gt(0)
    if every > 1 and buffer is None:
        for k in range(len(rebal) - 1):
            if k % every:
                assert (held.iloc[k] == held.iloc[k - 1]).all()


def test_basket_ewma_uses_only_past_prices(synth_panel):
    adj = synth_panel.adj_close
    rng = np.random.default_rng(1)
    pred = pd.DataFrame(rng.normal(size=adj.shape), index=adj.index, columns=adj.columns).where(adj.notna())
    rebal = adj.index[300::5]
    port = daily_long_only(pred, adj, rebal, top_frac=0.2, every=2)
    f = basket_ewma(port.baskets, adj)
    t = adj.index[450]
    adj2 = adj.copy()
    adj2.loc[adj2.index > t] *= np.exp(rng.normal(0, 0.1, adj2.loc[adj2.index > t].shape))
    port2 = daily_long_only(pred, adj2, rebal, top_frac=0.2, every=2)
    f2 = basket_ewma(port2.baskets, adj2)
    pd.testing.assert_series_equal(f.loc[:t], f2.loc[:t])
    assert not np.allclose(f.loc[t:].iloc[5:20], f2.loc[t:].iloc[5:20])
    # 每个决策日都有预测（包括最后一周）
    assert f.loc[rebal[0]:rebal[-1]].notna().all()


# ----------------------------------------------------------------------------
# 2. run_holdout 的守卫
# ----------------------------------------------------------------------------
@pytest.fixture
def no_data(monkeypatch):
    """任何读数据的尝试都直接报错。"""
    def boom(*a, **k):
        raise AssertionError("不应该读数据")
    monkeypatch.setattr(cdata, "load_bundle", boom)
    monkeypatch.setattr(cdata, "build_dataset", boom)
    monkeypatch.setattr(run_holdout, "run_all", boom)


def test_spec_hash_is_frozen():
    assert spec.spec_hash() == run_holdout.FROZEN_SPEC_HASH, "spec.py 改过了：预先登记的设定不能改"


def test_spec_is_what_was_preregistered():
    m = spec.MAIN
    assert (m.model, m.features, m.every, m.buffer_frac, m.top_frac) == ("lgbm", "price", 2, None, 0.10)
    assert (m.vol_target, m.vol_forecast, m.band, m.max_weight) == (0.15, "ewma", 0.05, 1.0)
    assert len(spec.VARIANTS) <= 4
    assert spec.COST_BPS == 10 and tuple(spec.COST_GRID_BPS) == (0, 10, 20, 30)
    assert spec.TRAIN_YEARS == config.HOLDOUT_TRAIN_YEARS == 5
    with pytest.raises(Exception):
        spec.MAIN.every = 1  # frozen dataclass


def test_cli_has_no_tuning_parameters():
    ap_dests = set(vars(run_holdout.parse_args([])))
    assert ap_dests == {"confirm"}
    for bad in (["--every", "1"], ["--vol-target", "0.2"], ["--cost", "5"], ["--conf", cdata.CONFIRM_TOKEN]):
        with pytest.raises(SystemExit):
            run_holdout.parse_args(bad)


@pytest.mark.parametrize("argv", [[], ["--confirm", "yes"], ["--confirm", "run-holdout-once"]])
def test_refuses_without_exact_confirmation(no_data, argv, capsys):
    assert run_holdout.main(argv) == 2
    assert "确认参数" in capsys.readouterr().err
    assert not cdata.holdout_unlocked()


def test_refuses_when_spec_changed(no_data, monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(run_holdout, "git_state", lambda: ("abc", ""))
    monkeypatch.setattr(spec, "COST_BPS", 5.0)
    assert run_holdout.main(["--confirm", cdata.CONFIRM_TOKEN]) == 2
    assert "哈希" in capsys.readouterr().err


def test_refuses_when_results_exist(no_data, monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(run_holdout, "git_state", lambda: ("abc", ""))
    (tmp_path / "capstone_holdout.json").write_text("{}")
    assert run_holdout.main(["--confirm", cdata.CONFIRM_TOKEN]) == 2
    assert "只跑一次" in capsys.readouterr().err


def test_refuses_with_uncommitted_changes(no_data, monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(run_holdout, "git_state", lambda: ("abc", " M capstone/spec.py"))
    assert run_holdout.main(["--confirm", cdata.CONFIRM_TOKEN]) == 2
    assert "未提交" in capsys.readouterr().err


def test_main_unlocks_only_during_run_and_relocks(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(run_holdout, "git_state", lambda: ("abc", ""))
    seen = {}

    def fake_run_all(head):
        seen["unlocked"] = cdata.holdout_unlocked()
        seen["head"] = head
        raise RuntimeError("模拟中途崩溃")

    monkeypatch.setattr(run_holdout, "run_all", fake_run_all)
    with pytest.raises(RuntimeError):
        run_holdout.main(["--confirm", cdata.CONFIRM_TOKEN])
    assert seen == {"unlocked": True, "head": "abc"}
    assert not cdata.holdout_unlocked()
    assert (tmp_path / "capstone_holdout.attempts.log").read_text().count("commit=abc") == 1
    assert not (tmp_path / "capstone_holdout.json").exists()


def test_run_all_uses_only_spec_settings(monkeypatch):
    """run_all 只接收提交号；评估用的策略、成本、股票池都来自 spec / 默认值。"""
    import inspect
    assert list(inspect.signature(run_holdout.run_all).parameters) == ["head"]
    calls = {}
    monkeypatch.setattr(cdata, "load_bundle", lambda p: calls.setdefault("period", p) and "B")

    def fake_eval(b, **kw):
        calls["eval"] = kw
        return {}
    monkeypatch.setattr(run_holdout, "evaluate_period", fake_eval)
    monkeypatch.setattr(run_holdout.secondary, "t4_event_study", lambda b: {})
    monkeypatch.setattr(run_holdout.secondary, "spy_vol_eval", lambda b: {})

    class FakeBundle:
        def holdout_additions(self):
            return []
    monkeypatch.setattr(cdata, "load_bundle", lambda p: (calls.__setitem__("period", p), FakeBundle())[1])
    run_holdout.run_all("abc")
    assert calls["period"] == "holdout"
    assert calls["eval"] == {"universes": (None, "pit", "drop"), "subperiods": None}
    sig = inspect.signature(engine.evaluate_period).parameters
    assert sig["strategies"].default is spec.STRATEGIES
    assert sig["cost_grid"].default == spec.COST_GRID_BPS


# ----------------------------------------------------------------------------
# 3. 锁
# ----------------------------------------------------------------------------
def test_holdout_locked_by_default():
    assert not cdata.holdout_unlocked()
    with pytest.raises(cdata.HoldoutLocked):
        cdata.load_bundle("holdout")
    with pytest.raises(cdata.HoldoutLocked):
        cdata.unlock_holdout("wrong")
    assert not cdata.holdout_unlocked()


def test_holdout_scores_locked(ho_bundle):
    with pytest.raises(cdata.HoldoutLocked):
        cdata.load_scores(ho_bundle, spec.QWEN_RAW, ["x"])


def test_dev_entry_reads_nothing_after_holdout_start():
    if not config.PRICES_PATH.exists():
        pytest.skip("没有价格缓存")
    b = cdata.load_bundle("dev")
    assert b.ds.panel.dates.max() < config.HOLDOUT_START
    assert b.ds.X.index.get_level_values("date").max() < config.HOLDOUT_START
    assert b.test_dates.max() < config.HOLDOUT_START and len(b.splits) == 28
    from text import config as tcfg
    if not tcfg.FILINGS_TABLE.exists():
        return
    f = cdata.load_filings(b)
    assert f["available_date"].max() < config.HOLDOUT_START
    try:
        ev = cdata.qwen_events(b, spec.QWEN_RAW)
    except FileNotFoundError:
        pytest.skip("没有 Qwen 打分")
    assert ev["available_date"].max() < config.HOLDOUT_START
    full = pd.read_parquet(tcfg.FILINGS_TABLE, columns=["accession", "available_date"])
    late = set(full.loc[full["available_date"] >= config.HOLDOUT_START, "accession"])
    sc = cdata.load_scores(b, spec.QWEN_RAW, f["accession"])
    assert late and not (set(sc["accession"]) & late)


# ----------------------------------------------------------------------------
# 4. 合成数据上走一遍「保留集」路径
# ----------------------------------------------------------------------------
def test_synthetic_holdout_path(ho_bundle, ho_pred):
    b = ho_bundle
    assert b.is_holdout and b.splits[0][1][0] >= SYN_HOLDOUT
    assert ho_pred.index.get_level_values("date").min() >= SYN_HOLDOUT
    strategies = (spec.MAIN, spec.VARIANTS[0], spec.VARIANTS[1])
    out = engine.evaluate_period(b, strategies=strategies, universes=(None, "pit", "drop"), cost_grid=(10.0,),
                                 preds={("lgbm", "price"): ho_pred})
    for u in ("full", "pit", "drop"):
        d = out["daily"][u]
        assert d.index.min() > SYN_HOLDOUT
        assert d.notna().all().all()
        assert set(out["table"][u]) >= {s.label for s in strategies}
    # 「drop」去掉了保留集期间新纳入的股票，「pit」在纳入日之前去掉
    adds = b.holdout_additions()
    assert adds
    drop = b.universe("drop")
    assert not drop[adds].any().any()
    pit = b.universe("pit")
    assert not pit.loc[:"2017-02-27", adds].any().any() and pit.loc["2017-03-01":, adds].any().any()
    # 主策略确实加了波动率目标、变体 2 没加
    assert out["table"]["full"][spec.MAIN.label]["平均仓位"] < 1.0
    assert out["table"]["full"][spec.VARIANTS[1].label]["平均仓位"] == 1.0


def test_synthetic_holdout_no_future_data(ho_bundle, ho_pred):
    t = pd.Timestamp("2017-04-03")
    b2 = synth_bundle(perturb_after=t)
    p2 = engine.predictions(b2, "lgbm", "price")
    pd.testing.assert_series_equal(ho_pred.loc[:t], p2.loc[:t])
    for s in (spec.MAIN, spec.VARIANTS[0]):
        r1 = engine.run_strategy(ho_bundle, s, ho_pred).daily
        r2 = engine.run_strategy(b2, s, p2).daily
        pd.testing.assert_series_equal(r1.loc[:t], r2.loc[:t])
        assert not np.allclose(r1.loc[t:].iloc[1:30], r2.loc[t:].iloc[1:30])


def _synthetic_events(bundle, seed=0):
    """合成的「业绩公告」事件表（每只股票大约每季度一份）。"""
    rng = np.random.default_rng(seed)
    dates = bundle.ds.panel.dates
    rows = []
    for t in bundle.ds.panel.tickers:
        for i in range(70, len(dates) - 1, 63):
            d = dates[i + int(rng.integers(0, 20)) % (len(dates) - i - 1)]
            rows.append({"ticker": t, "accession": f"{t}-{i}", "available_date": d, "reaction_date": d,
                         "is_earnings": True, "acceptance_et": d, "score": float(rng.normal(0.4, 0.3))})
    return pd.DataFrame(rows)


def test_run_holdout_end_to_end_on_synthetic_data(monkeypatch, tmp_path, ho_bundle, ho_pred):
    """把 main() 从头到尾走一遍（解锁 → 评估全部策略和三个股票池 → 写结果 → 上锁），只是数据换成合成的。"""
    dev_json = config.RESULTS_DIR / "capstone_dev.json"
    if not dev_json.exists():
        pytest.skip("还没有 capstone_dev.json")
    dev = __import__("json").loads(dev_json.read_text(encoding="utf-8"))
    (tmp_path / "capstone_dev.json").write_text(dev_json.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(config, "FIGURES_DIR", tmp_path / "fig")
    monkeypatch.setattr(run_holdout, "git_state", lambda: ("abc123", ""))
    seen = {}

    def fake_load(period):
        seen["period"], seen["unlocked"] = period, cdata.holdout_unlocked()
        return ho_bundle
    monkeypatch.setattr(cdata, "load_bundle", fake_load)
    ev = _synthetic_events(ho_bundle)
    monkeypatch.setattr(engine, "qwen_events", lambda b, d: ev)
    monkeypatch.setattr(run_holdout.secondary, "t4_event_study", lambda b: dev["t4"])
    monkeypatch.setattr(run_holdout.secondary, "spy_vol_eval", lambda b: dev["spy_vol"])
    assert run_holdout.main(["--confirm", cdata.CONFIRM_TOKEN]) == 0
    assert seen == {"period": "holdout", "unlocked": True}
    assert not cdata.holdout_unlocked()
    res = __import__("json").loads((tmp_path / "capstone_holdout.json").read_text(encoding="utf-8"))
    assert res["spec_hash"] == run_holdout.FROZEN_SPEC_HASH and res["commit"] == "abc123" and res["attempts"] == 1
    assert set(res["table"]) == {"full", "pit", "drop"}
    for u in res["table"]:
        assert set(res["table"][u]) >= {s.label for s in spec.STRATEGIES}
    assert (tmp_path / "capstone_holdout.md").read_text(encoding="utf-8").startswith("# 收尾 · 保留集结果")
    assert (tmp_path / "fig" / "capstone_holdout_equity.png").exists()
    # 第二次运行被拒绝
    assert run_holdout.main(["--confirm", cdata.CONFIRM_TOKEN]) == 2
