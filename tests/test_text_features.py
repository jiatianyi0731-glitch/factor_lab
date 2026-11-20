"""T6 情绪特征（未来数据、衰减、中性）、T5 事件研究、EDGAR 客户端（离线模拟）。"""
import gzip
import json
import time

import numpy as np
import pandas as pd
import pytest

from text.event_study import event_returns, quintile_table
from text.features import center_scores, decayed_sum, sentiment_features, shuffle_scores

CAL = pd.bdate_range("2020-01-01", periods=300)
TICK = [f"T{i}" for i in range(30)]


def _events(seed=0, n=400):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "accession": [f"acc{i}" for i in range(n)],
        "ticker": rng.choice(TICK, n),
        "available_date": CAL[rng.integers(0, len(CAL), n)],
        "score": rng.normal(0.2, 0.3, n),
    })


def _mask():
    return pd.DataFrame(True, index=CAL, columns=pd.Index(TICK, name="ticker")).rename_axis("date")


def test_decay_and_neutral():
    e = pd.DataFrame({"accession": ["a"], "ticker": ["T0"], "available_date": [CAL[10]], "centered": [1.0]})
    s = decayed_sum(e, CAL, TICK, half_life=10)
    assert (s.iloc[:10] == 0).all().all()              # 可用日之前为 0
    assert s.loc[CAL[10], "T0"] == 1.0                  # 可用日当天收盘进入
    assert s.loc[CAL[20], "T0"] == pytest.approx(0.5)   # 一个半衰期后减半
    assert (s.drop(columns="T0") == 0).all().all()     # 没有公告 = 0（中性）


def test_center_scores_point_in_time():
    e = _events()
    c1 = center_scores(e, CAL)
    e2 = e.copy()
    late = e2["available_date"] > CAL[150]
    e2.loc[late, "score"] = 100.0  # 改动未来的分数
    c2 = center_scores(e2, CAL)
    early = ~late
    assert np.allclose(c1[early], c2[early])


def test_sentiment_features_no_lookahead():
    """未来数据测试：第 t 天之后可用的公告全部改成随机数（或删掉），t 及以前的特征完全不变。"""
    e = _events()
    t = CAL[180]
    f1 = sentiment_features(e, CAL, _mask())
    e2 = e.copy()
    fut = e2["available_date"] > t
    rng = np.random.default_rng(1)
    e2.loc[fut, "score"] = rng.normal(0, 5, fut.sum())
    e2.loc[fut, "ticker"] = rng.choice(TICK, fut.sum())
    f2 = sentiment_features(e2, CAL, _mask())
    f3 = sentiment_features(e[~fut], CAL, _mask())
    d = f1.index.get_level_values("date") <= t
    pd.testing.assert_frame_equal(f1[d], f2[d])
    pd.testing.assert_frame_equal(f1[d], f3[d])
    assert not f1[~d].equals(f2[~d])


def test_filing_never_before_available_date():
    """单份公告：特征只在可用日（含）之后偏离中性。"""
    e = _events(n=60)
    e.loc[0, ["ticker", "available_date", "score"]] = ["T0", CAL[100], 5.0]
    e = e[(e["ticker"] != "T0") | (e.index == 0)]
    f = sentiment_features(e, CAL, _mask(), half_lives=(10,))
    s = decayed_sum(e.assign(centered=center_scores(e, CAL)), CAL, TICK, 10)["T0"]
    assert (s[s.index < CAL[100]] == 0).all() and s[CAL[100]] > 0
    assert f.loc[(CAL[100], "T0"), "sent_h10"] == f.xs(CAL[100], level="date")["sent_h10"].max()


def test_ranks_in_unit_interval_and_mask():
    m = _mask()
    m.iloc[:, :5] = False
    f = sentiment_features(_events(), CAL, m)
    assert f.notna().all().all()
    assert ((f > 0) & (f < 1)).all().all()
    assert not f.index.get_level_values("ticker").isin(TICK[:5]).any()


def test_shuffle_scores_keeps_distribution():
    e = _events()
    s = shuffle_scores(e)
    assert sorted(s["score"]) == sorted(e["score"]) and not s["score"].equals(e["score"])


def test_event_returns_and_quintiles():
    rng = np.random.default_rng(0)
    adj = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (len(CAL), len(TICK))), axis=0)),
                       index=CAL, columns=TICK)
    spy = pd.Series(100.0, index=CAL)
    e = _events(n=500)
    e["reaction_date"] = e["available_date"]
    # 人为制造：高分公告之后第 1–5 天上涨 2%
    ev = e.copy()
    pos = CAL.get_indexer(ev["available_date"])
    hi = ev["score"] > ev["score"].quantile(0.8)
    for i in np.flatnonzero(hi.to_numpy()):
        p, tk = pos[i], ev["ticker"].iloc[i]
        if p + 5 < len(CAL):
            adj.iloc[p + 1:, adj.columns.get_loc(tk)] *= 1.004 ** np.minimum(np.arange(1, len(CAL) - p), 5)
    out = event_returns(ev, adj, spy)
    # 手算一个
    k = 0
    r, a, tk = CAL.get_loc(out["reaction_date"].iloc[k]), CAL.get_loc(out["available_date"].iloc[k]), out["ticker"].iloc[k]
    if 1 <= r and a + 5 < len(CAL):
        assert out["day0"].iloc[k] == pytest.approx(adj[tk].iloc[r] / adj[tk].iloc[r - 1] - 1)
        assert out["car_1_5"].iloc[k] == pytest.approx(adj[tk].iloc[a + 5] / adj[tk].iloc[a] - 1)
    tab = quintile_table(out)
    assert tab.loc["Q5−Q1", "car_1_5"] > 0.01
    assert tab.loc["t (Welch)", "car_1_5"] > 3


# ----------------------------------------------------------------------------
# EDGAR 客户端（不联网：模拟 session）
# ----------------------------------------------------------------------------
class _Resp:
    def __init__(self, code, content=b""):
        self.status_code, self.content = code, content


class _Session:
    def __init__(self, plan):
        self.plan, self.calls, self.headers = plan, [], {}

    def get(self, url, timeout=None):
        self.calls.append((url, time.monotonic()))
        return self.plan.pop(0) if self.plan else _Resp(200, b"{}")


def test_client_cache_retry_and_rate(tmp_path, monkeypatch):
    import text.edgar as ed

    monkeypatch.setattr(ed.time, "sleep", lambda s: None)  # 退避不真等
    sess = _Session([_Resp(403), _Resp(200, b'{"a": 1}')])
    c = ed.EdgarClient(user_agent="Test User test@example.com", cache_dir=tmp_path, session=sess)
    url = "https://data.sec.gov/submissions/CIK0000320193.json"
    assert c.get_json(url) == {"a": 1}
    assert len(sess.calls) == 2  # 403 之后重试成功
    assert c.get_json(url) == {"a": 1} and len(sess.calls) == 2  # 第二次读缓存
    with gzip.open(c.cache_path(url)) as fh:
        assert json.loads(fh.read()) == {"a": 1}
    with pytest.raises(ValueError):
        ed.EdgarClient(user_agent="x y@z", max_per_sec=20, cache_dir=tmp_path, session=sess)


def test_rate_limiter_spacing(tmp_path):
    import text.edgar as ed

    for lock in (None, tmp_path / ".ratelimit"):
        rl = ed.RateLimiter(8.0, lock)
        t = []
        for _ in range(9):
            rl.wait()
            t.append(time.monotonic())
        assert t[-1] - t[0] >= 8 / 8.0 - 0.02  # 9 次请求至少跨 1 秒


def _worker(lock, n, q):
    import text.edgar as ed

    rl = ed.RateLimiter(8.0, lock)
    for _ in range(n):
        rl.wait()
        q.put(time.time())


def test_rate_limiter_across_processes(tmp_path):
    """两个进程共用同一个锁文件：合起来的频率仍不超过上限。"""
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    lock = tmp_path / ".ratelimit"
    ps = [ctx.Process(target=_worker, args=(lock, 6, q)) for _ in range(2)]
    for p in ps:
        p.start()
    for p in ps:
        p.join(60)
    ts = sorted(q.get() for _ in range(12))
    gaps = np.diff(ts)
    assert gaps.min() >= 1 / 8.0 - 0.01


def test_user_agent_required(tmp_path, monkeypatch):
    import text.edgar as ed

    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    with pytest.raises(RuntimeError):
        ed.load_user_agent(tmp_path / "missing.local")
    (tmp_path / "ua.local").write_text("Jane Doe jane@example.com\n")
    assert ed.load_user_agent(tmp_path / "ua.local") == "Jane Doe jane@example.com"


INDEX_HTML = b"""<html><body>
<div class="formGrouping"><div class="infoHead">Filing Date</div><div class="info">2023-08-03</div>
<div class="infoHead">Accepted</div><div class="info">2023-08-03 16:30:44</div></div>
<table class="tableFile" summary="Document Format Files">
<tr><th>Seq</th><th>Description</th><th>Document</th><th>Type</th><th>Size</th></tr>
<tr><td>1</td><td>8-K</td><td><a href="/ix?doc=/Archives/edgar/data/320193/000032019323000077/aapl-20230803.htm">aapl-20230803.htm</a></td><td>8-K</td><td>40000</td></tr>
<tr><td>2</td><td>PRESS RELEASE</td><td><a href="/Archives/edgar/data/320193/000032019323000077/a8-kex991q3202307012023.htm">a8-kex991q3202307012023.htm</a></td><td>EX-99.01</td><td>90000</td></tr>
</table></body></html>"""


def test_filing_index_and_download(tmp_path):
    import text.edgar as ed

    base = "https://www.sec.gov/Archives/edgar/data/320193/000032019323000077"
    pages = {f"{base}/0000320193-23-000077-index.htm": INDEX_HTML,
             f"{base}/aapl-20230803.htm": b"<html><p>Item 2.02 Results</p></html>",
             f"{base}/a8-kex991q3202307012023.htm": b"<html><p>Record revenue.</p></html>"}

    class S(_Session):
        def get(self, url, timeout=None):
            self.calls.append((url, 0))
            return _Resp(200, pages[url]) if url in pages else _Resp(404)

    sess = S([])
    c = ed.EdgarClient(user_agent="Test User test@example.com", cache_dir=tmp_path, session=sess)
    docs, header = ed.filing_index(c, 320193, "0000320193-23-000077")
    assert header["Accepted"] == "2023-08-03 16:30:44"
    assert list(docs["type_norm"]) == ["8-K", "EX-99.1"]
    f = {"cik": 320193, "accession": "0000320193-23-000077", "primary_doc": "aapl-20230803.htm"}
    out = ed.download_filing(c, f)
    assert out["EX-99.1"] == "a8-kex991q3202307012023.htm" and out["accepted"] == "2023-08-03 16:30:44"
    n = len(sess.calls)
    assert ed.download_filing(c, f) == out and len(sess.calls) == n  # 断点续传：不再请求


def test_load_version_dedupes_and_reports(tmp_path):
    from text.store import ScoreStore, duplicate_report, load_version

    st = ScoreStore("m/x", "rev", "v1", root=tmp_path)
    st.append(pd.DataFrame({"accession": ["a", "b"], "score": [0.1, 0.2], "label": ["up", "down"]}))
    # 模拟另一个进程写了重复的分块：a 相同，b 不一致
    extra = pd.DataFrame({"accession": ["a", "b"], "score": [0.1, 0.5], "label": ["up", "down"],
                          "model": "m/x", "model_revision": "rev", "prompt_version": "v1", "variant": "raw",
                          "scored_at": pd.Timestamp.now() + pd.Timedelta("1h")})
    extra.to_parquet(st.dir / "part-00001.parquet")
    raw = load_version(st.dir.name, root=tmp_path, dedupe=False)
    assert len(raw) == 4
    assert duplicate_report(raw) == {"rows": 2, "accessions": 2, "inconsistent": 1}
    d = load_version(st.dir.name, root=tmp_path)
    assert list(d["accession"]) == ["a", "b"] and d.loc[d.accession == "b", "score"].item() == 0.2


def test_read_meta_utf8_and_gbk(tmp_path):
    """meta.json 按 UTF-8 写；早先在 Windows 上没指定编码写出的 GBK 文件也能读。"""
    import json
    from text.store import read_meta, write_meta
    info = {"chunk_aggregation": "按段长（token）加权平均", "n": 2}
    write_meta(tmp_path / "a.json", info)
    assert (tmp_path / "a.json").read_bytes().decode("utf-8")
    assert read_meta(tmp_path / "a.json") == info
    (tmp_path / "b.json").write_bytes(json.dumps(info, ensure_ascii=False).encode("gbk"))
    assert read_meta(tmp_path / "b.json") == info
