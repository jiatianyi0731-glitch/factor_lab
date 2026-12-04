"""断网、数据源出错、断联告警、月报（paper/run.py、prices.py、alert.py、monthly.py）。合成数据，不联网。

1. 维基百科连不上：调仓时按规则用之前最近的名单，记下 method；一份名单都没有时干净地拒绝，不写任何东西；
2. yfinance 连不上：抛错、账本和缓存一个字节都不变，下一次（下一个小时）网络恢复就照常补上；
3. 连续几天断网：恢复后按正确的日子补算，截止时间已过的标 late，没过的仍然准时；
4. 持仓股票临时没下载到：先不记录（下一个小时再试），离截止不到 30 分钟才按最后价格结算；
5. 数据源只返回一小段历史：不覆盖缓存；
6. 断联告警：落后 >= 2 个交易日才提醒，4 小时内不重复，恢复后提醒一次；
7. 月报只读：不改账本，能查出漏记；每月 1 日起自动生成一次，已存在就不重写。
"""
from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from paper import alert, gitops, monthly, prices
from paper.run import run
from paper.universe import SnapshotStore
from tests.test_paper_run import Clock, _bytes, _read, make_ctx, synth_long, synth_universe

ET = __import__("paper.tradingcal", fromlist=["ET"]).ET


@pytest.fixture(scope="module")
def long0():
    return synth_long()


def _down(*a, **k):
    raise ConnectionError("Failed to resolve 'en.wikipedia.org'")


def _prices_down(*a, **k):
    raise prices.PriceFetchError("yfinance 行情下载失败，多半是网络不通")


def _at(s):
    return dt.datetime.fromisoformat(s).replace(tzinfo=ET)


# ----------------------------------------------------------------------------
# 1. 维基百科
# ----------------------------------------------------------------------------
def test_wikipedia_down_on_rebalance_uses_latest_earlier_snapshot(tmp_path, long0):
    clock = Clock(None)
    ref = make_ctx(tmp_path, long0, clock, "ref")
    clock.set("2026-11-27T17:20:00")
    run(ref)
    ctx = make_ctx(tmp_path, long0, clock, "down")
    SnapshotStore(ctx.root).record(synth_universe(), _at("2026-11-20T18:00:00"))   # 一周前抓到的名单
    ctx.fetch_universe = _down
    out = run(ctx)
    assert out["new_rebalances"] == ["2026-11-27"]
    r, r0 = _read(ctx)[0][0], _read(ref)[0][0]
    assert r["late"] is False and r["universe"]["method"].startswith("抓取失败")
    assert r["universe"]["fetched_at"].startswith("2026-11-20T23:00")
    assert r["positions"] == r0["positions"]          # 名单内容一样，结果就一样


def test_no_snapshot_at_all_refuses_cleanly(tmp_path, long0):
    clock = Clock(None)
    clock.set("2026-11-27T17:20:00")
    ctx = make_ctx(tmp_path, long0, clock)
    ctx.fetch_universe = _down
    with pytest.raises(ConnectionError):
        run(ctx)
    assert not (ctx.root / "ledger").exists()


# ----------------------------------------------------------------------------
# 2–3. 行情连不上
# ----------------------------------------------------------------------------
def test_price_outage_leaves_state_untouched_then_recovers(tmp_path, long0):
    clock = Clock(None)
    ctx = make_ctx(tmp_path, long0, clock)
    clock.set("2026-11-27T17:20:00")
    run(ctx)
    good = ctx.fetch_prices
    before = _bytes(ctx)
    cache = (ctx.root / "cache" / "prices.parquet").read_bytes()
    log_before = (ctx.root / "universe" / "fetch_log.jsonl").read_bytes()
    ctx.fetch_prices, ctx.fetch_universe = _prices_down, _down
    clock.set("2026-11-30T17:20:00")
    with pytest.raises(prices.PriceFetchError):
        run(ctx)
    assert _bytes(ctx) == before
    assert (ctx.root / "cache" / "prices.parquet").read_bytes() == cache
    assert (ctx.root / "universe" / "fetch_log.jsonl").read_bytes() == log_before
    ctx.fetch_prices, ctx.fetch_universe = good, synth_universe
    clock.set("2026-11-30T18:20:00")                 # 一小时后网络恢复
    out = run(ctx)
    assert out["new_days"] == ["2026-11-30"]
    assert _read(ctx)[1][-1]["late"] is False


def test_multi_day_outage_backfills_with_correct_late_flags(tmp_path, long0):
    clock = Clock(None)
    ctx = make_ctx(tmp_path, long0, clock)
    clock.set("2026-11-27T17:20:00")
    run(ctx)
    good = ctx.fetch_prices
    ctx.fetch_prices, ctx.fetch_universe = _prices_down, _down
    msgs = []
    for t in ("2026-11-30T17:20:00", "2026-12-01T17:20:00", "2026-12-01T19:20:00", "2026-12-02T17:20:00"):
        clock.set(t)
        with pytest.raises(prices.PriceFetchError):
            run(ctx)
        alert.check(ctx.root, clock(), "error", notifier=lambda m, s="": msgs.append((t, m, s)))
    # 11-30 晚上落后 1 天不提醒；12-01 晚上落后 2 天开始提醒；4 小时内不重复
    assert [m[0] for m in msgs] == ["2026-12-01T17:20:00", "2026-12-02T17:20:00"]
    assert msgs[0][1] == "模拟盘数据抓取失败，请打开 VPN" and "已有 2 个交易日没更新" in msgs[0][2]
    assert alert.lag(ctx.root, clock())[0] == 3
    ctx.fetch_prices, ctx.fetch_universe = good, synth_universe
    clock.set("2026-12-03T08:00:00")                 # 周四早上（美东开盘前）恢复
    out = run(ctx)
    assert out["new_days"] == ["2026-11-30", "2026-12-01", "2026-12-02"]
    late = {r["date"]: r["late"] for r in _read(ctx)[1]}
    assert late == {"2026-11-27": False, "2026-11-30": True, "2026-12-01": True, "2026-12-02": False}
    assert alert.check(ctx.root, clock(), "ok", notifier=lambda m, s="": msgs.append(m)) == "模拟盘已恢复正常更新"
    assert alert.check(ctx.root, clock(), "ok", notifier=lambda m, s="": msgs.append(m)) is None


def test_backfilled_rebalance_during_outage_is_late(tmp_path, long0):
    clock = Clock(None)
    ctx = make_ctx(tmp_path, long0, clock)
    ctx.fetch_prices = _prices_down
    clock.set("2026-11-27T17:20:00")
    with pytest.raises(prices.PriceFetchError):
        run(ctx)
    assert not (ctx.root / "ledger" / "positions.jsonl").exists()
    ctx.fetch_prices = make_ctx(tmp_path, long0, clock).fetch_prices
    ctx.fetch_universe = _down                       # 恢复时维基百科仍然不通：用 11-27 当晚抓到的那份
    clock.set("2026-11-30T10:00:00")
    out = run(ctx)
    r = _read(ctx)[0][0]
    assert out["new_rebalances"] == ["2026-11-27"] and r["late"] is True
    assert r["universe"]["method"] == "当天收盘后的名单"     # 11-27 当晚那次运行已经存下了名单


# ----------------------------------------------------------------------------
# 4–5. 行情不完整
# ----------------------------------------------------------------------------
def test_missing_held_stock_defers_until_near_deadline(tmp_path, long0):
    clock = Clock(None)
    ctx = make_ctx(tmp_path, long0, clock)
    clock.set("2026-11-27T17:20:00")
    run(ctx)
    held = _read(ctx)[0][0]["positions"][0]["ticker"]
    good = ctx.fetch_prices

    def flaky(tickers, start):              # 这只持仓在 11-30 临时没有数据（不管单独重试几次）
        d = good(tickers, start)
        return d[~((d["ticker"] == held) & (d["date"] >= pd.Timestamp("2026-11-30")))]

    ctx.fetch_prices = flaky
    clock.set("2026-11-30T17:20:00")
    out = run(ctx)
    assert out["status"] == "data_incomplete" and out["missing"] == [held]
    assert len(_read(ctx)[1]) == 1
    clock.set("2026-12-01T09:05:00")       # 离截止（12-01 9:30）不到 30 分钟：按最后价格结算，照常记录
    out = run(ctx)
    assert out["new_days"] == ["2026-11-30"] and _read(ctx)[1][-1]["late"] is False


def test_missing_held_stock_recovers_on_retry(tmp_path, long0):
    clock = Clock(None)
    ctx = make_ctx(tmp_path, long0, clock)
    clock.set("2026-11-27T17:20:00")
    run(ctx)
    held = _read(ctx)[0][0]["positions"][0]["ticker"]
    good, calls = ctx.fetch_prices, []

    def first_call_drops(tickers, start):
        calls.append(sorted(tickers))
        d = good(tickers, start)
        return d[d["ticker"] != held] if len(calls) == 1 else d

    ctx.fetch_prices = first_call_drops
    clock.set("2026-11-30T17:20:00")
    out = run(ctx)
    assert out["new_days"] == ["2026-11-30"] and calls[1] == [held]     # 单独重试了这一只


def test_truncated_download_does_not_overwrite_cache(tmp_path, long0):
    cache = prices.PriceCache(tmp_path)
    full = lambda t, s: long0[long0["ticker"].isin(t)]   # noqa: E731
    cache.update(["S00", "S01", "SPY"], "2019-01-01", "2026-12-04", full)

    def short(t, s):
        d = long0[long0["ticker"].isin(t)]
        return d[(d["ticker"] != "S00") | (d["date"] >= pd.Timestamp("2026-12-04"))]   # S00 只返回 1 天

    df, info = cache.update(["S00", "S01", "SPY"], "2019-01-01", "2026-12-04", short)
    assert info["truncated"] == ["S00"]
    assert df.loc[df["ticker"] == "S00", "date"].min() == pd.Timestamp("2019-01-02")


# ----------------------------------------------------------------------------
# 6. 告警
# ----------------------------------------------------------------------------
def test_alert_refused_and_rate_limit(tmp_path):
    got = []
    n = lambda m, s="": got.append(m)    # noqa: E731
    t = _at("2026-12-10T18:00:00")
    assert alert.check(tmp_path, t, alert.REFUSED, "设定哈希不对", notifier=n) == "模拟盘拒绝运行，请看 paper/logs/run.log"
    assert alert.check(tmp_path, t + dt.timedelta(hours=1), alert.REFUSED, "x", notifier=n) is None
    assert alert.check(tmp_path, t + dt.timedelta(hours=5), alert.REFUSED, "x", notifier=n) is not None
    assert len(got) == 2
    assert alert.check(tmp_path / "w", _at("2026-11-21T18:00:00"), "waiting", notifier=n) is None   # 首个调仓日前不提醒


def test_notify_is_silenced_in_tests(monkeypatch):
    monkeypatch.setenv("PAPER_NO_NOTIFY", "1")
    assert alert.notify("x") is False


# ----------------------------------------------------------------------------
# 7. 月报
# ----------------------------------------------------------------------------
@pytest.fixture()
def tracked(tmp_path, long0):
    clock = Clock(None)
    ctx = make_ctx(tmp_path, long0, clock)
    for d in ("2026-11-27", "2026-11-30", "2026-12-01", "2026-12-02", "2026-12-03"):
        clock.set(f"{d}T17:20:00")
        run(ctx)
    return ctx


def test_monthly_is_read_only_and_reports(tracked, monkeypatch):
    commits = []
    monkeypatch.setattr(gitops, "commit_paths", lambda repo, paths, msg, **k: commits.append((paths, msg)) or "abc")
    before = _bytes(tracked)
    log_before = (tracked.root / "universe" / "fetch_log.jsonl").read_bytes()
    now = _at("2026-12-01T10:00:00")
    p = monthly.write("2026-11", tracked.root, now, repo=tracked.root, notifier=None)
    text = p.read_text()
    assert p.name == "2026-11.md" and (p.parent / "2026-11.png").exists()
    assert "全部记了" in text and "证明不了策略有效" in text and "调仓：准时 / 补跑 | 1 / 0" in text
    assert _bytes(tracked) == before
    assert (tracked.root / "universe" / "fetch_log.jsonl").read_bytes() == log_before
    assert [sorted(x.name for x in c[0]) for c in commits] == [["2026-11.md", "2026-11.png"]]
    assert monthly.write("2026-11", tracked.root, now, repo=tracked.root) is None     # 已存在不重写


def test_monthly_flags_missing_days(tracked):
    lines = (tracked.root / "ledger" / "daily.jsonl").read_text().splitlines()
    (tracked.root / "ledger" / "daily.jsonl").write_text("\n".join(lines[:-1]) + "\n")   # 链仍然完好，只是少了 12-03
    text, _ = monthly.build("2026-12", tracked.root, _at("2026-12-03T20:00:00"), repo=tracked.root)
    assert "漏记 1 天：2026-12-03" in text and "预览" in text


def test_monthly_auto_runs_once_after_month_end(tracked, monkeypatch):
    monkeypatch.setattr(gitops, "commit_paths", lambda *a, **k: "abc")
    got = []
    n = lambda m, s="": got.append((m, s))    # noqa: E731
    assert monthly.auto(_at("2026-11-30T20:00:00"), tracked.root, tracked.root, n) is None   # 月份还没结束
    p = monthly.auto(_at("2026-12-01T06:20:00"), tracked.root, tracked.root, n)
    assert p is not None and p.name == "2026-11.md"
    assert got == [("11 月模拟盘月报已生成", "paper/monthly/2026-11.md")]
    assert monthly.auto(_at("2026-12-01T07:20:00"), tracked.root, tracked.root, n) is None
