"""四条净值线：从账本里的持仓和行情，按预先登记的规则算日收益。

收盘成交（预先登记的主口径），和收尾 ``capstone/engine.py`` 一致：

* 选股组合：调仓日 t 收盘换成账本里的目标持仓（等权），之后随价格漂移；不调仓的那一周不交易。
  成本 = 单边 10bp × Σ|目标 − 漂移后权重|，记在 t 之后第一个交易日的收益里（和 ``capstone.portfolio.daily_long_only``
  相同）。停牌 / 退市的股票价格向前填，按最后可得价格结算，下一个调仓日照常卖出。
* 主策略的波动率目标：每天收盘用当前篮子的 EWMA（λ=0.94，和 ``vol.portfolio.basket_vol_features`` 同样的写法，
  每个周末交易日按篮子重新开窗）定仓位 min(1, 15% ÷ 预测)，直接调用 ``vol.targeting.vol_target_returns``
  （5 个百分点不调整区间、10bp），调用方式和 ``capstone.engine.run_strategy`` 一样。
* SPY + 波动率目标：SPY 自己的 ``vol.baselines.ewma_vol``，调用方式和 ``capstone.engine.spy_vol_target`` 一样。

次日开盘成交（补充口径）：同样的决定，在下一个交易日开盘价成交。每天拆成「隔夜」（前一天收盘到今天开盘）
和「日内」（开盘到收盘）两段，换仓和调仓位都发生在两段之间。如果开盘价恰好等于前一天收盘，两种口径完全相同
（测试检查）。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from capstone import spec
from paper import frozen, tradingcal
from paper.prices import Market
from vol import settings as VS
from vol.baselines import ewma_vol
from vol.portfolio import HISTORY_DAYS
from vol.targeting import vol_target_returns, vol_target_weights

COST = spec.COST_BPS / 1e4


def _weights(rec: dict) -> pd.Series:
    return pd.Series({p["ticker"]: float(p["weight"]) for p in rec["positions"]}, dtype=float)


@dataclass
class Sleeve:
    """选股组合（不缩放）。所有序列以收益日为索引（从第一个调仓日的下一个交易日开始）。"""

    ret: pd.Series      # 日收益（含成本）
    seg_on: pd.Series   # 隔夜段收益（收盘成交口径下 = 全天收益）
    seg_id: pd.Series   # 日内段收益（收盘成交口径下 = 0）
    holding: pd.Series  # 每天持有的是哪个调仓日的篮子
    turnover: pd.Series


def stock_sleeve(rebals: list[dict], mkt: Market, days: pd.DatetimeIndex, fill: str = "close") -> Sleeve:
    """``rebals``：账本里的调仓记录（按日期排好）；``days``：从第一个调仓日到最后一天的交易日。"""
    targets = {pd.Timestamp(r["rebalance_date"]): _weights(r) for r in rebals}
    tickers = sorted(set().union(*[set(w.index) for w in targets.values()]))
    C = mkt.close.reindex(index=days, columns=tickers)
    O = mkt.open.reindex(index=days, columns=tickers)
    h = pd.Series(0.0, index=tickers)
    pending_cost, pending_to, pending_target, pending_from, held_from = 0.0, 0.0, None, None, None
    out = {k: [] for k in ("ret", "on", "id", "holding", "to")}
    for i, t in enumerate(days):
        if i > 0:
            prev = days[i - 1]
            if fill == "close":
                rel = (C.loc[t] / C.loc[prev]).where(h > 0, 1.0).fillna(1.0)
                g = float((h * rel).sum()) - 1.0 if h.sum() > 0 else 0.0
                h = h * rel / (1 + g) if h.sum() > 0 else h
                r_on, r_id, to = (1 - pending_cost) * (1 + g) - 1, 0.0, pending_to
                pending_cost = 0.0
            else:
                rel1 = (O.loc[t] / C.loc[prev]).where(h > 0, 1.0).fillna(1.0)
                g1 = float((h * rel1).sum()) - 1.0 if h.sum() > 0 else 0.0
                h = h * rel1 / (1 + g1) if h.sum() > 0 else h
                cost, to = 0.0, 0.0
                if pending_target is not None:
                    tgt = pending_target.reindex(tickers).fillna(0.0)
                    to = float((tgt - h).abs().sum())
                    cost = to * COST
                    h, held_from, pending_target = tgt, pending_from, None
                rel2 = (C.loc[t] / O.loc[t]).where(h > 0, 1.0).fillna(1.0)
                g2 = float((h * rel2).sum()) - 1.0 if h.sum() > 0 else 0.0
                h = h * rel2 / (1 + g2) if h.sum() > 0 else h
                r_on, r_id = g1, (1 - cost) * (1 + g2) - 1
            out["ret"].append((1 + r_on) * (1 + r_id) - 1)
            out["on"].append(r_on)
            out["id"].append(r_id)
            out["holding"].append(held_from)
            out["to"].append(to)
        if t in targets:
            tgt = targets[t].reindex(tickers).fillna(0.0)
            if fill == "close":
                pending_to = float((tgt - h).abs().sum())
                pending_cost = pending_to * COST
                h, held_from = tgt, str(t.date())
            else:
                pending_target, pending_from = tgt, str(t.date())
    idx = days[1:]
    s = lambda k, name: pd.Series(out[k], index=idx, name=name)  # noqa: E731
    return Sleeve(s("ret", "ret").astype(float), s("on", "on").astype(float), s("id", "id").astype(float),
                  s("holding", "holding"), s("to", "turnover").astype(float))


def basket_forecast(rebals: list[dict], mkt: Market, days: pd.DatetimeIndex) -> pd.Series:
    """每天收盘当前篮子的 EWMA 年化波动率（索引 = 决策日，从第一个调仓日开始）。

    和 ``vol.portfolio.basket_vol_features`` 的 ``ewma`` 列写法相同：每个周末交易日 W 重新取篮子，
    用 W 之前 130 天起的篮子等权日收益做 EWMA 递推，一直用到下一个周末交易日之前。
    """
    adj = mkt.panel.adj_close
    ret = adj.pct_change(fill_method=None)
    dates = adj.index
    targets = {pd.Timestamp(r["rebalance_date"]): _weights(r) for r in rebals}
    last = days[-1]
    wk = tradingcal.week_ends(dates, last)
    wk = wk[wk >= days[0]]
    out = pd.Series(np.nan, index=days, name="ewma")
    basket = None
    for k, W in enumerate(wk):
        if W in targets:
            basket = list(targets[W].index[targets[W] > 0])
        i0 = dates.get_loc(W)
        i1 = dates.get_loc(wk[k + 1]) if k + 1 < len(wk) else dates.get_loc(last) + 1
        lo = max(0, i0 - HISTORY_DAYS)
        cols = [c for c in basket if c in ret.columns]
        br = ret.iloc[lo:i1][cols].mean(axis=1)
        lr = np.log1p(br)
        ew = np.sqrt((lr ** 2).ewm(alpha=1 - VS.EWMA_LAMBDA, adjust=False).mean() * VS.ANN)
        seg = ew.iloc[i0 - lo:]
        out.loc[seg.index] = seg.to_numpy()
    if days[0] not in wk:   # 第一个调仓日一定是周末交易日
        raise AssertionError("第一个调仓日不是周末交易日")
    return out


def overlay_open(seg_on: pd.Series, seg_id: pd.Series, target_w: pd.Series, band: float = frozen.MAIN.band,
                 cost: float = COST) -> tuple[pd.Series, pd.Series]:
    """次日开盘成交的仓位层：第 s 天收盘的目标仓位在 s+1 天开盘执行（漂移、不调整区间、成本和
    ``vol.targeting.apply_positions`` 相同）。返回 (日收益, 每天日内段持有的仓位)。"""
    tw = pd.Series(target_w, dtype=float).reindex(seg_on.index).shift(1)
    first = tw.first_valid_index()
    if first is None:
        return pd.Series(dtype=float), pd.Series(dtype=float)
    on, idd, T = seg_on.loc[first:], seg_id.loc[first:], tw.loc[first:]
    w, NET, W = 0.0, [], []
    for a, b, tgt in zip(on.to_numpy(), idd.to_numpy(), T.to_numpy()):
        g1 = w * a
        w = w * (1 + a) / (1 + g1) if (1 + g1) != 0 else w
        c = 0.0
        if np.isfinite(tgt) and abs(tgt - w) >= band - 1e-12 and (band > 0 or tgt != w):
            c, w = abs(tgt - w) * cost, tgt
        g2 = w * b
        NET.append((1 + g1) * (1 - c) * (1 + g2) - 1)
        W.append(w)
        w = w * (1 + b) / (1 + g2) if (1 + g2) != 0 else w
    return pd.Series(NET, index=on.index), pd.Series(W, index=on.index)


@dataclass
class NavResult:
    close: pd.DataFrame        # 收盘成交：main / v2 / spy / spy_vt 的日收益（索引 = 收益日，第一天 = 第一个调仓日，记 0）
    next_open: pd.DataFrame    # 次日开盘成交：main / v2 / spy_vt
    exposure: pd.DataFrame     # 收盘成交口径下每天持有的仓位（main、spy_vt）
    next_target: pd.DataFrame  # 每天收盘定下的、下一个交易日要用的目标仓位
    forecast: pd.DataFrame     # 篮子 EWMA、SPY EWMA
    holding: pd.Series         # 每天持有哪个调仓日的篮子（收盘成交口径）
    sleeve_turnover: pd.Series


def compute_nav(rebals: list[dict], mkt: Market, last) -> NavResult:
    """从第一个调仓日（收盘建仓）到 ``last`` 的四条线。"""
    start = pd.Timestamp(rebals[0]["rebalance_date"])
    days = mkt.dates[(mkt.dates >= start) & (mkt.dates <= pd.Timestamp(last))]
    idx = days[1:]
    # ---- 选股组合（变体 2 = 不缩放的组合）
    sc = stock_sleeve(rebals, mkt, days, "close")
    so = stock_sleeve(rebals, mkt, days, "open")
    # ---- 主策略：篮子 EWMA 波动率目标（和 capstone.engine.run_strategy 一样调用）
    f = basket_forecast(rebals, mkt, days)
    main_w = vol_target_weights(f, frozen.MAIN.vol_target, frozen.MAIN.max_weight)
    if len(idx) >= 2:    # 和 capstone 一样，第一个调仓日当天的预测不用，主策略第二个收益日才开始有仓位
        ov = vol_target_returns(sc.ret, f, target_vol=frozen.MAIN.vol_target, max_weight=frozen.MAIN.max_weight,
                                band=frozen.MAIN.band, cost_bps=spec.COST_BPS)
        main_c, main_exp = ov.returns.reindex(idx).fillna(0.0), ov.weights.reindex(idx).fillna(0.0)
        main_o, _ = overlay_open(so.seg_on, so.seg_id, main_w)
        main_o = main_o.reindex(idx).fillna(0.0)
    else:
        main_c = main_exp = main_o = pd.Series(0.0, index=idx)
    # ---- SPY 和 SPY + 波动率目标（和 capstone.engine.spy_vol_target 一样调用）
    spy_c = mkt.spy_close
    r = spy_c.pct_change()
    fs = ewma_vol(spy_c)
    spy_w = vol_target_weights(fs, spec.BENCH_VOL_TARGET)
    if len(idx):
        vt = vol_target_returns(r.loc[start:], fs.loc[start:], target_vol=spec.BENCH_VOL_TARGET,
                                band=frozen.MAIN.band, cost_bps=spec.COST_BPS)
        spy_vt_c, spy_exp = vt.returns.reindex(idx).fillna(0.0), vt.weights.reindex(idx).fillna(0.0)
        on = (mkt.spy_open / spy_c.shift(1) - 1).reindex(days)    # 含起点，和收盘口径一样保留起点当天的决定
        idr = (spy_c / mkt.spy_open - 1).reindex(days)
        spy_vt_o, _ = overlay_open(on, idr, spy_w.loc[start:])
        spy_vt_o = spy_vt_o.reindex(idx).fillna(0.0)
    else:
        spy_vt_c = spy_exp = spy_vt_o = pd.Series(0.0, index=idx)
    spy_ret = r.reindex(idx)

    def frame(d: dict) -> pd.DataFrame:
        df = pd.DataFrame(d, index=idx)
        first = pd.DataFrame({k: [0.0] for k in d}, index=days[:1])
        return pd.concat([first, df])

    close = frame({"main": main_c, "v2": sc.ret, "spy": spy_ret, "spy_vt": spy_vt_c})
    nopen = frame({"main": main_o, "v2": so.ret, "spy_vt": spy_vt_o})
    exposure = frame({"main": main_exp, "spy_vt": spy_exp})
    next_target = pd.DataFrame({"main": main_w.reindex(days), "spy_vt": spy_w.reindex(days)})
    forecast = pd.DataFrame({"basket_ewma": f.reindex(days), "spy_ewma": fs.reindex(days)})
    holding = pd.concat([pd.Series([str(start.date())], index=days[:1]), sc.holding])
    to = pd.concat([pd.Series([np.nan], index=days[:1]), sc.turnover])
    return NavResult(close, nopen, exposure, next_target, forecast, holding, to)
