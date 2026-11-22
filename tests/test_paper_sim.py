"""模拟盘净值（paper/sim.py）和收尾代码完全一致；次日开盘口径在「开盘价 = 前一天收盘价」时退化成收盘口径；
停牌 / 退市按最后价格结算。全部用合成数据。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from capstone.portfolio import basket_ewma, daily_long_only
from paper import prices, tradingcal
from paper.sim import basket_forecast, compute_nav, stock_sleeve
from tests.test_paper_run import synth_long
from vol.targeting import vol_target_returns

LAST = pd.Timestamp("2027-02-26")


def _setup(long=None):
    long = synth_long() if long is None else long
    mkt = prices.build_market(long, LAST)
    rng = np.random.default_rng(5)
    wk = tradingcal.week_ends(mkt.dates, LAST)
    wk = wk[wk >= pd.Timestamp("2026-11-27")]
    pred = pd.DataFrame(rng.normal(size=(len(wk), mkt.panel.adj_close.shape[1])), index=wk,
                        columns=mkt.panel.adj_close.columns)
    rebal = wk[::2]
    recs = []
    for d in rebal:
        top = pred.loc[d].nlargest(6).index
        recs.append({"rebalance_date": str(d.date()), "positions": [{"ticker": t, "weight": 1 / 6} for t in sorted(top)]})
    return mkt, pred, wk, recs


def test_close_fill_matches_capstone():
    mkt, pred, wk, recs = _setup()
    adj = mkt.panel.adj_close
    port = daily_long_only(pred, adj, wk, top_frac=0.1, cost_bps=10.0, every=2)
    days = mkt.dates[(mkt.dates >= wk[0]) & (mkt.dates <= LAST)]
    sc = stock_sleeve(recs, mkt, days, "close")
    common = port.daily.index
    assert np.allclose(sc.ret.reindex(common).to_numpy(), port.daily.to_numpy(), atol=1e-12)
    # 篮子 EWMA：和 capstone.portfolio.basket_ewma（第 2 步的 basket_vol_features）在最后一周之前完全一致
    f_ref = basket_ewma(port.baskets, adj)
    f = basket_forecast(recs, mkt, days)
    inner = f_ref.index[f_ref.index < wk[-1]]
    assert np.allclose(f.reindex(inner).to_numpy(), f_ref.reindex(inner).to_numpy(), atol=1e-12, equal_nan=False)
    # 波动率目标叠加后也一样
    ov_ref = vol_target_returns(port.daily, f_ref, target_vol=0.15, band=0.05, cost_bps=10.0).returns
    nav = compute_nav(recs, mkt, wk[-1])
    idx = ov_ref.index[ov_ref.index <= wk[-1]]
    assert np.allclose(nav.close["main"].reindex(idx).to_numpy(), ov_ref.reindex(idx).to_numpy(), atol=1e-12)
    assert np.allclose(nav.close["v2"].reindex(common).to_numpy(), port.daily.to_numpy(), atol=1e-12)


def test_next_open_equals_close_when_open_is_previous_close():
    long = synth_long()
    long = long.sort_values(["ticker", "date"]).copy()
    prev_close = long.groupby("ticker")["close"].shift(1)
    long["open"] = prev_close.fillna(long["close"])
    mkt, _, _, recs = _setup(long)
    nav = compute_nav(recs, mkt, LAST)
    for k in ("main", "v2", "spy_vt"):
        assert np.allclose(nav.next_open[k].to_numpy(), nav.close[k].to_numpy(), atol=1e-12), k


def test_next_open_differs_from_close_in_general_and_spy_vt_exposure_is_sane():
    mkt, _, _, recs = _setup()
    nav = compute_nav(recs, mkt, LAST)
    assert not np.allclose(nav.next_open["v2"], nav.close["v2"])
    # 两种口径的仓位层用同样的目标，长期平均仓位应该接近
    eq_c, eq_o = (1 + nav.close["spy_vt"]).prod(), (1 + nav.next_open["spy_vt"]).prod()
    eq_spy = (1 + nav.close["spy"]).prod()
    assert abs(np.log(eq_c) - np.log(eq_o)) < 0.5 * abs(np.log(eq_spy)) + 0.02


def test_delisted_stock_is_flat_then_sold_at_next_rebalance():
    long = synth_long()
    mkt0, _, _, recs = _setup(long)
    gone = recs[0]["positions"][0]["ticker"]
    long = long[~((long["ticker"] == gone) & (long["date"] > pd.Timestamp("2026-12-03")))]
    mkt = prices.build_market(long, LAST)
    days = mkt.dates[(mkt.dates >= pd.Timestamp(recs[0]["rebalance_date"])) & (mkt.dates <= LAST)]
    recs2 = [recs[0], {"rebalance_date": recs[1]["rebalance_date"],
                       "positions": [p for p in recs[1]["positions"] if p["ticker"] != gone] or recs[1]["positions"]}]
    sc = stock_sleeve(recs2, mkt, days, "close")
    assert np.isfinite(sc.ret).all()
    assert (mkt.close[gone].loc["2026-12-04":] == mkt.close[gone].loc["2026-12-03"]).all()   # 按最后价格
    t1 = pd.Timestamp(recs[1]["rebalance_date"])
    nxt = days[days.get_loc(t1) + 1]
    assert sc.turnover.loc[nxt] > 0     # 下一个调仓日卖出（成本记在下一天）
