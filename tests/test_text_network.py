"""第 5 步：10-K Item 1 抽取、切段、近邻、时点网络、关联特征的未来数据测试（离线，合成数据）。"""
import numpy as np
import pandas as pd
import pytest

from text import network_config as ncfg
from text.network_embed import chunk_words, mean_vector
from text.network_features import (cik_tickers, gics_peer_returns, network_peer_returns, peer_features,
                                   to_long, window_returns)
from text.network_graph import annual_network, change_dates, latest_per_cik, pit_networks, random_vectors, top_k
from text.tenk_parse import clean, extract_item1

# ---------------------------------------------------------------------------
# Item 1 抽取
# ---------------------------------------------------------------------------
BODY = "We design and sell widgets to industrial customers worldwide. " * 60


def test_item1_skips_table_of_contents():
    txt = ("TABLE OF CONTENTS\nItem 1. Business 3\nItem 1A. Risk Factors 9\nItem 2. Properties 15\n"
           f"PART I\nItem 1. Business\n{BODY}\nItem 1A. Risk Factors\nRisks here.\nItem 2. Properties\nx")
    it, m = extract_item1(txt)
    assert m == "main" and it.startswith("We design") and "Risk" not in it


@pytest.mark.parametrize("head", ["ITEM 1.—BUSINESS", "Part I. Item 1. Business", "Items 1 and 2. Business and Properties",
                                  "Item 1.\nBUSINES\nS", "ITEM 1 - DESCRIPTION OF BUSINESS", "Item 1\nBusiness"])
def test_item1_heading_variants(head):
    txt = f"Item 1 Business 3\nItem 1A Risk Factors 5\n{head}\n{BODY}\nITEM 1A RISK FACTORS\nrisk"
    it, m = extract_item1(txt)
    assert m == "main" and "industrial customers" in it and "risk" not in it.lower()


def test_item1_not_confused_with_1a():
    txt = f"Item 1A. Business risks\n{BODY}\nItem 2. Properties"
    _, m = extract_item1(txt)
    assert m == "whole_doc"   # 只有 1A，没有 Item 1 → 退回整份文件


def test_item1_fail_when_too_short():
    _, m = extract_item1("Item 1. Business\nshort.\nItem 2. Properties")
    assert m == "fail"


def test_clean_drops_page_numbers():
    assert clean("Hello   world\n12\nPage 3\nTable of Contents\nnext line") == "Hello world\nnext line"


def test_chunking():
    t = " ".join(f"w{i}" for i in range(1000))
    cs = chunk_words(t, size=300, max_chunks=40)
    assert [len(c.split()) for c in cs] == [300, 300, 300, 100]   # 最后 100 词 ≥ 50，单独成段
    cs2 = chunk_words(" ".join(f"w{i}" for i in range(630)), size=300)
    assert [len(c.split()) for c in cs2] == [300, 330]         # 最后 30 词并进前一段
    assert len(chunk_words(" ".join(["a"] * 30000), size=300, max_chunks=40)) == 40


def test_mean_vector_normalized():
    v = mean_vector(np.array([[1.0, 0.0], [0.0, 1.0]]))
    assert np.allclose(v, [2 ** -0.5, 2 ** -0.5])


# ---------------------------------------------------------------------------
# 近邻与网络
# ---------------------------------------------------------------------------
def test_top_k_excludes_self_and_orders():
    v = np.array([[1, 0], [0.9, 0.1], [0, 1], [0.1, 0.9], [0.7, 0.7]], float)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    nb, sim = top_k(v, 2)
    assert (nb != np.arange(5)[:, None]).all()
    assert nb[0, 0] == 1 and nb[2, 0] == 3
    assert (np.diff(sim, axis=1) <= 1e-12).all()


CAL = pd.bdate_range("2015-01-01", periods=600)


def _index(seed=0, n_cik=25, n_year=3):
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(n_cik):
        for y in range(n_year):
            d = CAL[min(40 + 200 * y + int(rng.integers(0, 60)), len(CAL) - 1)]
            rows.append({"cik": 1000 + c, "tickers": f"T{c}" + (f",T{c}B" if c == 0 else ""),
                         "accession": f"a{c}_{y}", "filing_date": str((d - pd.Timedelta(days=1)).date()),
                         "available_date": d, "acceptance_et": d - pd.Timedelta(hours=20)})
    idx = pd.DataFrame(rows)
    vec = random_vectors(len(idx), 16, seed)
    return idx, vec


def test_latest_per_cik_point_in_time_and_stale():
    idx, _ = _index()
    d = CAL[300]
    rows = latest_per_cik(idx, d)
    assert (idx.loc[rows.to_numpy(), "available_date"] <= d).all()
    # 每家公司取的是 ≤ d 的最新一份
    for cik, r in rows.items():
        sub = idx[(idx.cik == cik) & (idx.available_date <= d)]
        assert idx.loc[r, "available_date"] == sub["available_date"].max()
    far = idx["available_date"].max() + pd.Timedelta(days=ncfg.STALE_DAYS + 1)
    assert latest_per_cik(idx, far).empty


def test_annual_network_shape():
    idx, vec = _index()
    net = annual_network(idx, vec, CAL[250].year)
    assert (net["cik"] != net["nbr"]).all()
    assert net.groupby("cik").size().max() <= ncfg.TOP_K


def test_pit_network_uses_only_available_filings():
    """生效日为 d 的网络只用到 available_date ≤ d 的年报：改掉之后才可用的年报的向量，d 及以前的网络不变。"""
    idx, vec = _index()
    nets = pit_networks(idx, vec, CAL)
    t = CAL[330]
    vec2 = vec.copy()
    fut = (idx["available_date"] > t).to_numpy()
    vec2[fut] = random_vectors(int(fut.sum()), vec.shape[1], 99)
    nets2 = pit_networks(idx, vec2, CAL)
    for d in nets:
        if d <= t:
            pd.testing.assert_frame_equal(nets[d], nets2[d])
    # 第一个网络不早于最早的可用日
    assert min(nets) >= idx["available_date"].min()


def test_change_dates_include_availability():
    idx, _ = _index()
    cd = change_dates(idx, CAL)
    assert set(idx["available_date"]).issubset(set(cd))


# ---------------------------------------------------------------------------
# 关联特征
# ---------------------------------------------------------------------------
def _prices(seed=0, tickers=None):
    rng = np.random.default_rng(seed)
    tickers = tickers or [f"T{c}" for c in range(25)] + ["T0B"]
    r = rng.normal(0, 0.02, (len(CAL), len(tickers)))
    adj = pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=CAL, columns=tickers)
    adj.index.name, adj.columns.name = "date", "ticker"
    return adj


def _features(idx, vec, adj):
    nets = pit_networks(idx, vec, CAL)
    rep, t2c = cik_tickers(idx, adj)
    groups = pd.DataFrame({"sub_industry": [f"s{i % 7}" for i in range(len(adj.columns))],
                           "sector": [f"S{i % 3}" for i in range(len(adj.columns))]}, index=adj.columns)
    f = peer_features(adj, lambda R: network_peer_returns(R, nets, rep, t2c), "net")
    f.update(peer_features(adj, lambda R: gics_peer_returns(R, groups, rep, t2c), "gics"))
    return f


def test_network_peer_return_is_neighbor_mean():
    idx, vec = _index()
    adj = _prices()
    nets = pit_networks(idx, vec, CAL)
    rep, t2c = cik_tickers(idx, adj)
    R = window_returns(adj, 5)
    P = network_peer_returns(R, nets, rep, t2c)
    d0 = sorted(nets)[len(nets) // 2]
    t = CAL[CAL.get_loc(d0)]
    nt = nets[d0]
    assert 1003 in set(nt.cik)
    nb = nt[nt.cik == 1003]["nbr"]
    assert len(nb) == ncfg.TOP_K
    expect = R.loc[t, [rep[c] for c in nb]].mean()
    assert P.loc[t, "T3"] == pytest.approx(expect)
    # 同一家公司的两个股票代码得到同样的值，而且不会互为近邻
    assert np.allclose(P["T0"].dropna(), P["T0B"].dropna())
    assert (nt["cik"] != nt["nbr"]).all()
    # 第一个网络生效之前没有值
    assert P.loc[: min(nets) - pd.Timedelta(days=1)].isna().all().all()


def test_gics_leave_one_out():
    adj = _prices().iloc[:, :6]
    idx = pd.DataFrame({"cik": range(6), "tickers": adj.columns})
    rep, t2c = cik_tickers(idx, adj)
    groups = pd.DataFrame({"sub_industry": ["a", "a", "a", "b", "c", "c"],
                           "sector": ["X", "X", "X", "X", "Y", "Y"]}, index=adj.columns)
    R = window_returns(adj, 5)
    P = gics_peer_returns(R, groups, rep, t2c)
    t = CAL[50]
    assert P.loc[t, "T0"] == pytest.approx(R.loc[t, ["T1", "T2"]].mean())          # 不含自己
    assert P.loc[t, "T3"] == pytest.approx(R.loc[t, ["T0", "T1", "T2"]].mean())    # 子行业只有自己 → 同板块
    assert P.loc[t, "T4"] == pytest.approx(R.loc[t, "T5"])


def test_peer_features_no_lookahead():
    """未来数据测试：t 之后的价格全部改成随机数、t 之后才可用的年报全部换掉（或删掉），t 及以前的特征完全不变。"""
    idx, vec = _index()
    adj = _prices()
    t = CAL[350]
    f1 = _features(idx, vec, adj)
    adj2 = adj.copy()
    adj2.loc[adj2.index > t] = np.random.default_rng(5).uniform(1, 500, adj2.loc[adj2.index > t].shape)
    fut = (idx["available_date"] > t).to_numpy()
    vec2 = vec.copy()
    vec2[fut] = random_vectors(int(fut.sum()), vec.shape[1], 7)
    f2 = _features(idx, vec2, adj2)
    idx3 = idx[~fut]
    f3 = _features(idx3, vec[~fut], adj2)
    for k in f1:
        a = f1[k].loc[:t]
        pd.testing.assert_frame_equal(a, f2[k].loc[:t], check_exact=False)
        if k.startswith("net"):
            pd.testing.assert_frame_equal(a, f3[k].loc[:t], check_exact=False)


def test_new_filing_takes_effect_on_available_date():
    """一份年报只从它的可用日（含）起改变特征，可用日前一天不变。"""
    idx, vec = _index()
    adj = _prices()
    acc = idx.sort_values("available_date").iloc[40]
    d = acc["available_date"]
    f1 = _features(idx, vec, adj)["net_raw_1w"]
    vec2 = vec.copy()
    vec2[acc.name] = random_vectors(1, vec.shape[1], 123)[0]
    f2 = _features(idx, vec2, adj)["net_raw_1w"]
    before = f1.index < d
    pd.testing.assert_frame_equal(f1[before], f2[before])
    assert not np.allclose(f1.loc[d].fillna(0), f2.loc[d].fillna(0))


def test_to_long_rank_and_fill():
    adj = _prices().iloc[:, :5]
    mask = adj.notna()
    mask.iloc[:, 0] = False
    w = {"x": window_returns(adj, 5)}
    index = mask.stack().loc[lambda s: s].index
    out = to_long(w, mask, index)
    assert out["x"].between(0, 1).all()
    assert (out["x"].groupby(level=0).count() == 4).all()
    assert (out.loc[CAL[2]]["x"] == 0.5).all()   # 前 5 天没有收益 → 中性


# ---------------------------------------------------------------------------
# 真实数据（缓存不存在时跳过）
# ---------------------------------------------------------------------------
def _real_or_skip():
    import config
    if not (ncfg.TENK_TABLE.exists() and config.PRICES_PATH.exists()):
        pytest.skip("10-K 列表或价格缓存不存在（先运行 python -m text.tenk_download）")
    return pd.read_parquet(ncfg.TENK_TABLE)


def test_real_10k_alignment():
    """10-K 的可用日：严格晚于美东接收日期、是交易日、最多晚 5 天；夏令时 / 冬令时的 UTC 偏移正确。"""
    from text.align import trading_calendar

    tk = _real_or_skip()
    cal = trading_calendar()
    et_day = tk["acceptance_et"].dt.tz_localize(None).dt.normalize()
    ok = tk["available_date"].notna()
    assert (tk.loc[ok, "available_date"] > et_day[ok]).all()
    assert tk.loc[ok, "available_date"].isin(cal).all()
    assert ((tk.loc[ok, "available_date"] - et_day[ok]).dt.days <= 5).all()
    off = tk["acceptance_et"].map(lambda x: x.utcoffset().total_seconds() / 3600)
    m = tk["acceptance_et"].dt.month
    assert (off[m == 7] == -4).all() and (off[m == 1] == -5).all()
    # UTC 字符串换算：例如 2016-02-26T21:05:00Z = 美东 16:05（EST）→ 下一个交易日（周一 2016-02-29）收盘可用
    from text.align import align_filings
    one = align_filings(pd.DataFrame({"acceptance_raw": ["2016-02-26T21:05:00.000Z", "2016-07-29T20:30:00.000Z"]}), cal)
    assert one["acceptance_et"].iloc[0].hour == 16 and one["available_date"].iloc[0] == pd.Timestamp("2016-02-29")
    assert one["acceptance_et"].iloc[1].hour == 16 and one["available_date"].iloc[1] == pd.Timestamp("2016-08-01")


def test_real_features_no_lookahead():
    """真实数据上的未来数据测试：价格截到 t、删掉 t 之后才可用的 10-K，t 及以前的关联特征完全不变。"""
    tk = _real_or_skip()
    from text.network_embed import load_vectors, paths
    if not paths()[1].exists():
        pytest.skip("还没有向量（先运行 python -m text.network_embed）")
    from data.loader import load_panel

    panel = load_panel()
    adj = panel.adj_close.loc["2014-01-01":"2017-12-31"]
    idx, vec = load_vectors()
    keep = (idx["available_date"] <= adj.index[-1]).to_numpy()
    idx, vec = idx[keep].reset_index(drop=True), vec[keep]
    rep, t2c = cik_tickers(tk, adj)
    t = pd.Timestamp("2016-03-31")

    def feats(idx_, vec_, adj_):
        nets = pit_networks(idx_, vec_, adj_.index)
        return peer_features(adj_, lambda R: network_peer_returns(R, nets, rep, t2c), "net")

    f1 = feats(idx, vec, adj)
    fut = (idx["available_date"] > t).to_numpy()
    f2 = feats(idx[~fut], vec[~fut], adj.loc[:t])
    for k in f1:
        pd.testing.assert_frame_equal(f1[k].loc[:t], f2[k].loc[:t])
    # 而且 t 之后确实有新年报改变了网络（测试不是空转）
    assert fut.sum() > 100


def test_item1_ignores_cross_reference_without_end():
    """MD&A 里行首的交叉引用（后面没有 Item 1A/2 收尾）不能盖过真正的 Item 1。"""
    mdna = "Revenue grew because of pricing and volume in our segments. " * 400
    txt = (f"Item 1. Business\n{BODY}\nItem 1A. Risk Factors\nrisks\nItem 7. MD&A\n"
           f"“Item 1. Business – Regulation” for details.\n{mdna}\nItem 8. Financial Statements\n{mdna}")
    it, m = extract_item1(txt)
    assert m == "main" and it.startswith("We design") and "Revenue grew" not in it
    txt2 = f"Item 7. MD&A\nItem 1. Business – Regulation, for details.\n{mdna}"
    it2, m2 = extract_item1(txt2)           # 没有别的段时，才用没收尾的段
    assert m2 == "main" and "Revenue grew" in it2
