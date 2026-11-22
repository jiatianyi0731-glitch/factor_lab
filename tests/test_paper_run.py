"""模拟盘主流程（paper/run.py）：只用合成数据、假时钟、临时目录，不联网、不碰真实账本。

检查：
1. 首个调仓日之前只写「等待」状态；
2. 准时运行：调仓记录和日净值 late=false；同一天重复运行是幂等的（账本一个字节都不变）；
3. 补跑：错过的调仓按正确的调仓日补算，标 late=true，写明实际生成时间；补跑的持仓和准时的完全相同；
4. 第 t 天的持仓只用到 t 及以前的数据：改掉 t 以后的全部价格，t 的预测和持仓不变；
   盘中下载到的当天不完整数据不会被用到；t 之后才纳入指数的股票不在 t 的股票池里；
5. 设定哈希不一致时拒绝运行，不写任何记录；
6. git：只提交自己的路径，别人暂存的改动原样留着；生成代码有未提交改动时拒绝写账本。
"""
from __future__ import annotations

import datetime as dt
import json
import subprocess

import numpy as np
import pandas as pd
import pytest

from capstone import spec
from paper import frozen, gitops, tradingcal
from paper.run import Context, DirtyCode, ledgers, run

ET = tradingcal.ET
N_TICKERS = 60
LATE_ADD = "S59"      # 2026-12-01 才纳入指数
NON_MEMBER = "S58"    # 不在名单里


# ----------------------------------------------------------------------------
# 合成数据
# ----------------------------------------------------------------------------
def synth_dates(end="2027-02-26"):
    d = pd.bdate_range("2019-01-02", end)
    return pd.DatetimeIndex([x for x in d if x.year < 2026 or tradingcal.is_trading_day(x.date())])


def synth_long(seed=0, perturb_after=None, end="2027-02-26", delist=None) -> pd.DataFrame:
    """60 只股票 + SPY 的日线。``perturb_after``：这天以后的收益全部换成另一组随机数。"""
    dates = synth_dates(end)
    rng = np.random.default_rng(seed)
    rng2 = np.random.default_rng(seed + 999)
    n = len(dates)
    after = np.zeros(n, bool) if perturb_after is None else (dates > pd.Timestamp(perturb_after))
    mkt = rng.normal(0.0003, 0.01, n)
    mkt2 = rng2.normal(0.0, 0.02, n)
    mkt = np.where(after, mkt2, mkt)
    rows = []
    for j in range(N_TICKERS + 1):
        tic = "SPY" if j == N_TICKERS else f"S{j:02d}"
        beta = 1.0 if tic == "SPY" else rng.uniform(0.5, 1.5)
        idio = rng.normal(0.0, 0.0 if tic == "SPY" else 0.015, n)
        idio2 = rng2.normal(0.0, 0.03, n)
        r = beta * mkt + np.where(after, idio2, idio)
        adj = 40 * np.exp(np.cumsum(r))
        close = adj / 0.97
        gap = rng.normal(0, 0.004, n)
        open_ = np.r_[close[0], close[:-1]] * np.exp(gap)
        df = pd.DataFrame({"date": dates, "ticker": tic, "open": open_, "high": close * 1.01,
                           "low": close * 0.99, "close": close, "adj_close": adj,
                           "volume": rng.integers(1e5, 1e6, n).astype(float)})
        if tic == delist:
            df = df[df["date"] <= pd.Timestamp("2026-12-03")]
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


def synth_universe():
    tick = [f"S{j:02d}" for j in range(N_TICKERS) if f"S{j:02d}" != NON_MEMBER]
    added = ["2026-12-01" if t == LATE_ADD else "2010-01-01" for t in tick]
    return pd.DataFrame({"ticker": tick, "name": tick, "sector": "X", "sub_industry": "Y", "date_added": added})


class Clock:
    def __init__(self, t):
        self.t = t

    def set(self, s):     # 美东时间
        self.t = dt.datetime.fromisoformat(s).replace(tzinfo=ET).astimezone(tradingcal.UTC)

    def __call__(self):
        return self.t


class FakeBackend:
    """确定的小模型（线性回归），训练数据不同结果就不同，所以能检查有没有用到未来数据。"""

    name = "fake"

    def fit(self, X, y):
        A = np.c_[np.ones(len(X)), X.fillna(0.5).to_numpy()]
        b = np.linalg.lstsq(A, y.to_numpy(), rcond=None)[0]
        return json.dumps([float(v) for v in b]), {"best_iteration": 0}

    def predictor(self, text):
        b = np.array(json.loads(text))

        class P:
            def predict(self, X):
                return b[0] + X.fillna(0.5).to_numpy() @ b[1:]
        return P()


def make_ctx(tmp_path, long, clock, name="paper", backend=None, git=False, repo=None):
    def fetch_prices(tickers, start):
        today = clock().astimezone(ET)
        d = long[long["ticker"].isin(tickers) & (long["date"] >= pd.Timestamp(start))
                 & (long["date"] <= pd.Timestamp(today.date()))].copy()
        if today.time() < dt.time(16, 0):     # 盘中下载：当天是不完整的数据（这里故意放一个离谱的价格）
            m = d["date"] == pd.Timestamp(today.date())
            d.loc[m, ["close", "adj_close"]] *= 1.5
        return d

    return Context(root=tmp_path / name, repo=repo or tmp_path, now=clock, fetch_prices=fetch_prices,
                   fetch_universe=synth_universe, backend=backend or FakeBackend(), git=git)


@pytest.fixture(scope="module")
def long0():
    return synth_long()


def _read(ctx):
    pos, daily = ledgers(ctx.root)
    return pos.verify(), daily.verify()


def _bytes(ctx):
    return {p.name: p.read_bytes() for p in (ctx.root / "ledger").glob("*.jsonl")}


# ----------------------------------------------------------------------------
# 日历
# ----------------------------------------------------------------------------
def test_calendar_rules():
    assert tradingcal.first_rebalance_date() == dt.date(2026, 11, 27)      # 感恩节那周的周五（半天交易）
    assert not tradingcal.is_trading_day(dt.date(2026, 11, 26))
    assert tradingcal.is_last_trading_day_of_week(dt.date(2026, 12, 24))   # 圣诞节是周五
    assert tradingcal.planned_rebalances(dt.date(2026, 11, 1), 3) == [dt.date(2026, 11, 27), dt.date(2026, 12, 11),
                                                                       dt.date(2026, 12, 24)]
    c = Clock(None)
    c.set("2026-11-27T16:59:00")
    assert tradingcal.latest_completed(c()) == dt.date(2026, 11, 25)
    c.set("2026-11-27T17:00:00")
    assert tradingcal.latest_completed(c()) == dt.date(2026, 11, 27)
    c.set("2026-11-29T03:00:00")
    assert tradingcal.latest_completed(c()) == dt.date(2026, 11, 27)
    assert tradingcal.deadline(dt.date(2026, 11, 27)) == dt.datetime(2026, 11, 30, 9, 30, tzinfo=ET)
    # Mac 时区不是美东也一样：芝加哥 16:20 = 美东 17:20
    chi = dt.datetime(2026, 12, 11, 16, 20, tzinfo=dt.timezone(dt.timedelta(hours=-6)))
    assert tradingcal.latest_completed(chi) == dt.date(2026, 12, 11)
    with pytest.raises(tradingcal.CalendarExpired):
        tradingcal.is_trading_day(dt.date(2029, 1, 2))


# ----------------------------------------------------------------------------
# 等待、准时、幂等
# ----------------------------------------------------------------------------
def test_waiting_before_first_rebalance(tmp_path, long0):
    clock = Clock(None)
    clock.set("2026-11-21T20:00:00")
    ctx = make_ctx(tmp_path, long0, clock)
    out = run(ctx)
    assert out["status"] == "waiting" and out["first_rebalance"] == "2026-11-27"
    assert _read(ctx) == ([], [])
    assert "等待首个调仓日" in (ctx.root / "REPORT.md").read_text()
    rep = (ctx.root / "REPORT.md").read_bytes()
    clock.set("2026-11-27T16:30:00")          # 调仓日收盘后、但还没到美东 17:00
    assert run(ctx)["status"] == "waiting"
    assert (ctx.root / "REPORT.md").read_bytes() == rep   # 每小时空跑不改文件（也就不会产生提交）


def test_on_time_run_and_idempotent(tmp_path, long0):
    clock = Clock(None)
    clock.set("2026-11-27T17:20:00")
    ctx = make_ctx(tmp_path, long0, clock)
    out = run(ctx)
    assert out["new_rebalances"] == ["2026-11-27"] and out["new_days"] == ["2026-11-27"]
    recs, drecs = _read(ctx)
    r = recs[0]
    assert r["late"] is False and r["spec_hash"] == frozen.FROZEN_SPEC_HASH
    assert r["data_cutoff"] == "2026-11-27" and r["generated_at_et"].startswith("2026-11-27T17:20")
    n_members = N_TICKERS - 2                   # 去掉非成员和 12-01 才纳入的
    assert r["universe"]["n_members"] == n_members and LATE_ADD in r["universe"]["excluded_added_after"]
    assert r["n_selected"] == round(0.1 * r["n_scored"]) and r["n_scored"] == n_members
    assert abs(sum(p["weight"] for p in r["positions"]) - 1) < 1e-12
    assert r["model"]["trained_on"] == "2026-11-27" and r["model"]["train_end"] < "2026-11-20"
    assert drecs[0]["close"]["nav"] == {"main": 1.0, "v2": 1.0, "spy": 1.0, "spy_vt": 1.0}

    before = _bytes(ctx)
    for t in ("2026-11-27T17:20:00", "2026-11-28T10:00:00", "2026-11-30T09:00:00"):
        clock.set(t)
        assert run(ctx)["status"] == "up_to_date"
        assert _bytes(ctx) == before            # 重复运行一个字节都不变

    clock.set("2026-11-30T18:20:00")
    out = run(ctx)
    assert out["new_rebalances"] == [] and out["new_days"] == ["2026-11-30"]
    recs, drecs = _read(ctx)
    assert len(recs) == 1 and len(drecs) == 2 and drecs[1]["late"] is False
    nav = drecs[1]["close"]["nav"]
    assert nav["main"] == 1.0                   # 主策略第一天空仓（和 capstone 的写法一致）
    assert nav["v2"] != 1.0 and nav["spy"] != 1.0
    before = _bytes(ctx)
    assert run(ctx)["status"] == "up_to_date" and _bytes(ctx) == before


# ----------------------------------------------------------------------------
# 补跑 + 只用过去的数据
# ----------------------------------------------------------------------------
@pytest.fixture(scope="module")
def on_time_path(tmp_path_factory, long0):
    """从 11-27 到 12-15 每个交易日美东 17:20 准时运行。"""
    tmp = tmp_path_factory.mktemp("ontime")
    clock = Clock(None)
    ctx = make_ctx(tmp, long0, clock)
    for d in tradingcal.trading_days("2026-11-27", "2026-12-15"):
        clock.set(f"{d}T17:20:00")
        run(ctx)
    return _read(ctx)


def test_backfill_marks_late_and_matches_on_time(tmp_path, long0, on_time_path):
    clock = Clock(None)
    clock.set("2026-12-16T11:00:00")         # Mac 关机两周多，周三上午（盘中）才开机
    ctx = make_ctx(tmp_path, long0, clock)
    out = run(ctx)
    assert out["latest_completed"] == "2026-12-15"
    assert out["new_rebalances"] == ["2026-11-27", "2026-12-11"]
    recs, drecs = _read(ctx)
    ref_recs, ref_drecs = on_time_path
    assert all(r["late"] for r in recs) and all(r["late"] for r in drecs)
    assert not any(r["late"] for r in ref_recs) and not any(r["late"] for r in ref_drecs)
    for r in recs:
        assert r["generated_at_et"].startswith("2026-12-16T11:00")
        assert r["data_cutoff"] == r["rebalance_date"]
        assert r["universe"]["method"].startswith("补跑")
    for a, b in zip(recs, ref_recs):
        assert a["rebalance_date"] == b["rebalance_date"]
        assert a["positions"] == b["positions"] and a["scores"] == b["scores"]
        assert a["model"]["sha256"] == b["model"]["sha256"]
    assert [r["date"] for r in drecs] == [r["date"] for r in ref_drecs]
    for a, b in zip(drecs, ref_drecs):
        for blk in ("close", "next_open"):
            for k, v in b[blk]["nav"].items():
                assert abs(a[blk]["nav"][k] - v) < 1e-12, (a["date"], blk, k)
    rep = (ctx.root / "REPORT.md").read_text()
    assert "补跑 2 次" in rep and f"补跑 {len(drecs)} 天" in rep


def test_positions_only_use_data_up_to_t(tmp_path, long0):
    clock = Clock(None)
    clock.set("2026-12-16T18:00:00")
    a = make_ctx(tmp_path, long0, clock, "a")
    b = make_ctx(tmp_path, synth_long(perturb_after="2026-11-27"), clock, "b")
    run(a)
    run(b)
    ra, rb = _read(a)[0], _read(b)[0]
    assert ra[0]["rebalance_date"] == rb[0]["rebalance_date"] == "2026-11-27"
    assert ra[0]["scores"] == rb[0]["scores"] and ra[0]["positions"] == rb[0]["positions"]
    assert ra[1]["rebalance_date"] == "2026-12-11" and ra[1]["scores"] != rb[1]["scores"]


def test_intraday_partial_bar_is_not_used(tmp_path, long0):
    clock = Clock(None)
    clock.set("2026-11-30T12:00:00")        # 周一盘中补跑上周五的调仓：下载到的周一数据是不完整的
    ctx = make_ctx(tmp_path, long0, clock)
    out = run(ctx)
    assert out["latest_completed"] == "2026-11-27"
    recs, drecs = _read(ctx)
    assert [r["date"] for r in drecs] == ["2026-11-27"]
    assert recs[0]["late"] is True           # 周一 9:30 开盘前没写进账本，算补跑
    cache = pd.read_parquet(ctx.root / "cache" / "prices.parquet")
    assert pd.to_datetime(cache["date"]).max() == pd.Timestamp("2026-11-27")


def test_delisted_holding_is_settled_at_last_price(tmp_path, long0):
    clock = Clock(None)
    clock.set("2026-11-27T17:20:00")
    probe = make_ctx(tmp_path, long0, clock, "probe")
    run(probe)
    held = _read(probe)[0][0]["positions"][0]["ticker"]
    long1 = synth_long(delist=held)          # 这只持仓 12-03 以后没有数据（退市）
    clock.set("2026-12-14T18:00:00")
    ctx = make_ctx(tmp_path, long1, clock, "d")
    run(ctx)
    recs, drecs = _read(ctx)
    assert held in [p["ticker"] for p in recs[0]["positions"]]
    assert held not in [p["ticker"] for p in recs[1]["positions"]]   # 12-11 照常卖出
    assert held not in recs[1]["scores"]
    assert all(np.isfinite(r["close"]["nav"]["v2"]) for r in drecs)


# ----------------------------------------------------------------------------
# 设定哈希
# ----------------------------------------------------------------------------
def test_refuses_when_spec_hash_differs(tmp_path, long0, monkeypatch):
    clock = Clock(None)
    clock.set("2026-11-27T17:20:00")
    ctx = make_ctx(tmp_path, long0, clock)
    monkeypatch.setattr(spec, "COST_BPS", 20.0)
    assert spec.spec_hash() != frozen.FROZEN_SPEC_HASH
    with pytest.raises(frozen.SpecHashMismatch):
        run(ctx)
    assert not (ctx.root / "ledger").exists()
    monkeypatch.undo()
    assert frozen.check_spec() == frozen.FROZEN_SPEC_HASH


def test_cli_has_no_parameters():
    from paper.run import main
    assert main(["--top-frac", "0.2"]) == 2


# ----------------------------------------------------------------------------
# git
# ----------------------------------------------------------------------------
def _git(repo, *a):
    return subprocess.run(["git", *a], cwd=repo, capture_output=True, text=True, check=True).stdout


def _repo(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    (repo / "paper").mkdir()
    (repo / "paper" / "code.py").write_text("x = 1\n")
    (repo / "other.txt").write_text("a\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "init")
    return repo


def test_git_commits_only_own_paths(tmp_path, long0):
    repo = _repo(tmp_path)
    (repo / "other.txt").write_text("别的会话的改动\n")
    _git(repo, "add", "other.txt")                     # 别人已经暂存
    (repo / "untracked.txt").write_text("u\n")
    clock = Clock(None)
    clock.set("2026-11-27T17:20:00")
    ctx = make_ctx(tmp_path, long0, clock, git=True, repo=repo)
    ctx.root = repo / "paper"
    run(ctx)
    log = _git(repo, "log", "--format=%s")
    assert "2026-11-27 调仓目标持仓（准时" in log and "日净值" in log
    changed = set(_git(repo, "diff", "--name-only", "HEAD~2", "HEAD").split())
    assert "other.txt" not in changed and "paper/ledger/positions.jsonl" in changed
    assert not any(c.startswith("paper/cache") for c in changed)  # 正式仓库里由 .gitignore 挡住；这里本来就没加
    assert _git(repo, "diff", "--cached", "--name-only").split() == ["other.txt"]
    assert (repo / "untracked.txt").exists()
    # 调仓记录先单独提交（提交时间就是「事先记录」的证明）
    first = _git(repo, "show", "--name-only", "--format=", "HEAD~1").split()
    assert "paper/ledger/positions.jsonl" in first and "paper/ledger/daily.jsonl" not in first


def test_refuses_with_uncommitted_code(tmp_path, long0):
    repo = _repo(tmp_path)
    (repo / "paper" / "code.py").write_text("x = 2\n")
    clock = Clock(None)
    clock.set("2026-11-27T17:20:00")
    ctx = make_ctx(tmp_path, long0, clock, git=True, repo=repo)
    ctx.root = repo / "paper"
    assert gitops.dirty_code(repo) == ["paper/code.py"]
    with pytest.raises(DirtyCode):
        run(ctx)
    assert not (repo / "paper" / "ledger").exists()


# ----------------------------------------------------------------------------
# 真模型（LightGBM）走一遍
# ----------------------------------------------------------------------------
def test_end_to_end_with_lightgbm(tmp_path, long0):
    clock = Clock(None)
    clock.set("2026-12-14T18:00:00")
    ctx = make_ctx(tmp_path, long0, clock, backend=None)
    from paper.model import LGBMBackend
    ctx.backend = LGBMBackend()
    run(ctx)
    recs, drecs = _read(ctx)
    assert [r["rebalance_date"] for r in recs] == ["2026-11-27", "2026-12-11"]
    assert recs[0]["model"]["sha256"] == recs[1]["model"]["sha256"]       # 同一个模型期只训练一次
    assert recs[0]["model"]["trained_in_this_run"] and recs[0]["model"]["best_iteration"] >= 1
    assert (ctx.root / recs[0]["model"]["file"]).exists()
    assert drecs[-1]["date"] == "2026-12-14"
