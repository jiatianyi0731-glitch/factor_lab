"""行情清单：分红导致的整段复权价重新缩放不算差异；缺股票、日期覆盖不同、个别天收益不同都要被发现。"""
import numpy as np
import pandas as pd

from data.manifest import build, compare


def _prices(scale=1.0, drop_last=False, bump=False):
    d = pd.bdate_range("2020-01-01", periods=50)
    rows = []
    for t, seed in (("AAA", 1), ("BBB", 2)):
        px = 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0, 0.01, len(d))))
        if t == "AAA":
            px = px * scale
            if bump:
                px[20:] = px[20:] * 1.02
        for i, (dt, p) in enumerate(zip(d, px)):
            if drop_last and t == "BBB" and i == len(d) - 1:
                continue
            rows.append({"date": dt, "ticker": t, "adj_close": p})
    return pd.DataFrame(rows)


def _status(mine, ref):
    m, r = build(mine), build(ref)
    m["first"], r["first"] = m["first"].astype(str), r["first"].astype(str)
    return dict(zip(*compare(m, r)[["ticker", "status"]].T.values))


def test_rescaled_prices_are_same():
    assert _status(_prices(scale=0.97), _prices()) == {"AAA": "same", "BBB": "same"}


def test_detects_coverage_return_and_missing():
    s = _status(_prices(drop_last=True, bump=True), _prices())
    assert s["BBB"] == "different date coverage"
    assert s["AAA"] == "same dates, some daily returns differ"
    ref = _prices()
    s2 = _status(ref[ref["ticker"] == "AAA"], ref)
    assert s2["BBB"] == "missing in your download"
