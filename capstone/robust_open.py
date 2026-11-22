"""评审后的稳健性补充 A：次日开盘成交，开发期结果。

    .venv/bin/python -m capstone.robust_open

只读开发期数据（``load_bundle("dev")``，保留集保持锁定），用已经缓存的预测
（``experiments/results/preds/capstone_dev_lgbm_price.parquet``，不重新训练）。对象：
主策略、变体 1、变体 2（``capstone/spec.py``），以及第 1 步 LightGBM 信号的多空组合（IC 不变，只看组合）。
股票池：完整 / 只用已入指数（开发期没有「整段去掉」）。

只改成交时点：两种成交假设下，选股规则、调仓频率、波动率预测（EWMA，λ=0.94）、目标 15%、
5 个百分点不调整区间、不加杠杆、单边 10bp 全部相同。输出
``experiments/results/capstone_robust_open.md`` / ``.json``。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
from capstone import engine, report, spec
from capstone import robust_exec as rx
from capstone.portfolio import basket_ewma
from metrics import perf_stats
from pipeline import to_wide
from vol.baselines import ewma_vol

OUT = "capstone_robust_open"
STRATS = (spec.MAIN, spec.by_key("v1_step1_weekly"), spec.by_key("v2_no_voltarget"))
ANN = 252


# ----------------------------------------------------------------------------
# 一种成交假设下的全部日收益
# ----------------------------------------------------------------------------
def run_exec(bundle, pred: pd.Series, universe_kind: str | None, execution: str,
             cost_bps: float = spec.COST_BPS) -> dict:
    """返回 {key: ExecPortfolio / ExecOverlay}，外加 SPY、SPY+波动率目标、等权股票池、多空。"""
    panel = bundle.ds.panel
    ac, ao, dates = panel.adj_close, rx.panel_adj_open(panel), panel.dates
    uni = bundle.universe(universe_kind)
    p = engine.restrict(pred, uni)
    rebal = engine.rebal_dates(bundle, p)
    W = to_wide(p)
    out = {}
    for s in STRATS:
        port = rx.exec_long_only(W, ao, ac, rebal, top_frac=s.top_frac, cost_bps=cost_bps, every=s.every,
                                 buffer_frac=s.buffer_frac, execution=execution)
        ov = None
        if s.vol_target is not None:
            # 波动率预测和原来完全相同：第 t 天收盘、当时已知的目标篮子、只用到第 t 天的收盘价
            f = basket_ewma(port.baskets, ac)
            ov = rx.exec_overlay(port.steps, rx.vol_target_weights(f, s.vol_target, s.max_weight), dates,
                                 execution, band=s.band, cost_bps=cost_bps)
        out[s.key] = {"port": port, "overlay": ov, "daily": (ov.daily if ov is not None else port.daily)}
    # 等权股票池（每周调仓，不扣成本），同一种成交假设
    m = bundle.ds.mask if uni is None else uni
    ones = m.astype(float).where(m)
    out["EW"] = {"port": rx.exec_long_only(ones, ao, ac, rebal, top_frac=1.0, cost_bps=0.0, every=1,
                                           execution=execution)}
    out["EW"]["daily"] = out["EW"]["port"].daily
    # SPY + 同样的波动率目标（SPY 自己的 EWMA），同一种成交假设；SPY 买入持有不受成交假设影响
    spy_st = rx.spy_steps(panel)
    f = ewma_vol(panel.spy["adj_close"])
    out["SPY_VT"] = {"spy_steps": spy_st, "forecast": f}
    out["SPY"] = {"daily": panel.spy["adj_close"].pct_change().rename("SPY")}
    # 第 1 步 LightGBM 信号的多空（每周，前 10% − 后 10%，不扣成本）
    out["LS"] = {"weekly": rx.exec_long_short(W, ao, ac, rebal, execution=execution)}
    return out


def spy_vt_daily(res: dict, dates: pd.DatetimeIndex, start: pd.Timestamp, execution: str,
                 cost_bps: float = spec.COST_BPS) -> pd.Series:
    """和 ``engine.spy_vol_target`` 一样从 ``start`` 前一天收盘建仓。"""
    i0 = dates.get_loc(start) - 1
    st = res["SPY_VT"]["spy_steps"]
    st = st[st.index >= 2 * i0 + 1]
    f = res["SPY_VT"]["forecast"]
    f = f[f.index >= dates[i0]]
    ov = rx.exec_overlay(st, rx.vol_target_weights(f, spec.BENCH_VOL_TARGET), dates, execution,
                         band=spec.MAIN.band, cost_bps=cost_bps)
    return ov.daily


# ----------------------------------------------------------------------------
# 隔夜 / 日内拆分
# ----------------------------------------------------------------------------
def decompose(port_on: pd.Series, port_id: pd.Series, ew_on: pd.Series, ew_id: pd.Series, idx,
              first_night: pd.DatetimeIndex | None = None) -> dict:
    """选股组合相对等权股票池的超额（对数收益，年化 = 日均 × 252），拆成隔夜段和日内段。

    对数收益可加：log(1+日) = log(1+隔夜) + log(1+日内)，所以 隔夜 + 日内 = 总超额（逐位相等）。
    ``first_night``：信号日之后第一个隔夜段 —— 收盘成交时它归新持仓，次日开盘成交放弃的就是这一段。
    """
    lo = np.log1p(port_on.reindex(idx).fillna(0)) - np.log1p(ew_on.reindex(idx).fillna(0))
    li = np.log1p(port_id.reindex(idx).fillna(0)) - np.log1p(ew_id.reindex(idx).fillna(0))
    years = len(idx) / ANN
    out = {"总超额(对数,年化)": float((lo + li).sum() / years), "隔夜段": float(lo.sum() / years),
           "日内段": float(li.sum() / years)}
    tot = out["总超额(对数,年化)"]
    # 总超额 <= 0 时「占比」没有意义
    out["隔夜占比"] = out["隔夜段"] / tot if tot > 1e-12 else np.nan
    if first_night is not None:
        fn = pd.DatetimeIndex(first_night).intersection(pd.DatetimeIndex(idx))
        out["其中：信号后第一个隔夜"] = float(lo.reindex(fn).sum() / years)
        out["其余隔夜"] = out["隔夜段"] - out["其中：信号后第一个隔夜"]
    return out


# ----------------------------------------------------------------------------
# 一个时期：两种成交假设并排
# ----------------------------------------------------------------------------
def evaluate(bundle, pred: pd.Series, universes=(None, "pit"), cost_bps: float = spec.COST_BPS,
             index_override: dict | None = None) -> dict:
    """``index_override[tag]``：只用这些日期（保留集用已提交的 ``capstone_holdout_daily_*.csv`` 的日期，
    保证收盘成交那一列和原结果逐位可比）。"""
    dates = bundle.ds.panel.dates
    out = {"table": {}, "decomp": {}, "long_short": {}, "info": {}, "daily": {}, "check_close": {}}
    for u in universes:
        tag = u or "full"
        res = {ex: run_exec(bundle, pred, u, ex, cost_bps) for ex in rx.EXECUTIONS}
        res0 = {ex: run_exec(bundle, pred, u, ex, 0.0) for ex in rx.EXECUTIONS}   # 拆分用 0bp
        # 两种假设共同的日期（次日开盘的第一天、最后一天只有半天，去掉）
        idx = engine.common_index([res[ex][s.key]["daily"] for ex in rx.EXECUTIONS for s in STRATS])
        if index_override and tag in index_override:
            idx = idx.intersection(pd.DatetimeIndex(index_override[tag]))
        spy = res["close"]["SPY"]["daily"].reindex(idx)
        # 核对：收盘成交 = 原来的 engine.run_strategy（逐位相同）
        orig_uni = bundle.universe(u)
        chk = {}
        for s in STRATS:
            o = engine.run_strategy(bundle, s, pred, cost_bps=cost_bps, universe=orig_uni).daily
            chk[s.key] = float((res["close"][s.key]["daily"].reindex(idx) - o.reindex(idx)).abs().max())
        out["check_close"][tag] = chk
        tab, daily = {}, {}
        for ex in rx.EXECUTIONS:
            spy_vt = spy_vt_daily(res[ex], dates, idx[0], ex, cost_bps).reindex(idx)
            rows = {}
            for s in STRATS:
                r = res[ex][s.key]["daily"].reindex(idx)
                row = engine.perf(r, spy, spy_vt)
                row["选股周换手"] = res[ex][s.key]["port"].avg_turnover
                ov = res[ex][s.key]["overlay"]
                row["平均仓位"] = ov.stats()["avg_weight"] if ov is not None else 1.0
                rows[s.label] = row
                daily[f"{s.key}|{ex}"] = r
            ew = res[ex]["EW"]["daily"].reindex(idx)
            rows["SPY 买入持有"] = engine.perf(spy, spy, spy_vt)
            rows["SPY + 波动率目标 15%（EWMA）"] = engine.perf(spy_vt, spy, spy_vt)
            rows["等权股票池（每周调仓，不扣成本）"] = engine.perf(ew, spy, spy_vt)
            daily[f"SPY_VT|{ex}"], daily[f"EW|{ex}"] = spy_vt, ew
            tab[ex] = rows
            # 多空（周收益，52 期年化）
            ls = res[ex]["LS"]["weekly"]
            ps = perf_stats(ls, config.PERIODS_PER_YEAR)
            out["long_short"].setdefault(tag, {})[ex] = {"多空年化": ps["ann_return"], "多空夏普": ps["sharpe"],
                                                          "周数": ps["n"]}
            # 拆分（0bp）
            ew0 = res0[ex]["EW"]["port"]
            # 只拆选股组合（不加波动率目标的变体 1、2）：主策略的平均仓位只有约 75%，和满仓的等权股票池比，
            # 超额里混进了择时，拆分没有意义
            dec = {}
            for s in STRATS:
                if s.vol_target is None:
                    pp = res0[ex][s.key]["port"]
                    dec[s.label] = decompose(pp.overnight, pp.intraday, ew0.overnight, ew0.intraday, idx,
                                             pp.all_dates[pp.signal_days + 1])
            out["decomp"].setdefault(tag, {})[ex] = dec
        daily["SPY"] = spy
        out["table"][tag] = tab
        out["daily"][tag] = pd.DataFrame(daily)
        out["info"][tag] = {"first": str(idx.min().date()), "last": str(idx.max().date()), "n_days": len(idx)}
    return out


# ----------------------------------------------------------------------------
# 报告
# ----------------------------------------------------------------------------
UNI_NAME = {"full": "完整股票池（当前成分股，有幸存者偏差）", "pit": "只用已入指数的股票（主结论口径）",
            "drop": "整段去掉保留集期间新纳入的股票"}


def _p(x):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100 * x:+.1f}%"


def compare_table(out: dict, tag: str) -> list[str]:
    tab = out["table"][tag]
    lines = ["| 策略（扣 10bp） | 收盘成交 年化 / 夏普 / 最大回撤 / 相对 SPY | **次日开盘** 年化 / 夏普 / 最大回撤 / 相对 SPY | 夏普变化 | 超额变化 |",
             "|---|---|---|---|---|"]
    for lab in tab["close"]:
        a, b = tab["close"][lab], tab["next_open"][lab]
        name = lab.split("：")[0]
        f = lambda r: (f"{100 * r['年化收益']:.1f}% / {r['夏普']:.2f} / {100 * r['最大回撤']:.1f}% / "
                       f"{_p(r['超额(vs SPY)'])}")
        lines.append(f"| {name} | {f(a)} | **{f(b)}** | {b['夏普'] - a['夏普']:+.2f} | "
                     f"{100 * (b['超额(vs SPY)'] - a['超额(vs SPY)']):+.1f} 个百分点 |")
    return lines


def decomp_table(out: dict, tag: str) -> list[str]:
    lines = ["| 策略（0bp） | 成交 | 相对等权的超额（对数，年化） | 隔夜段 | 日内段 | 隔夜占比 | 其中：信号后第一个隔夜 |",
             "|---|---|---|---|---|---|---|"]
    for ex in rx.EXECUTIONS:
        for lab, d in out["decomp"][tag][ex].items():
            fn = d.get("其中：信号后第一个隔夜")
            occ = "" if np.isnan(d["隔夜占比"]) else f"{100 * d['隔夜占比']:.0f}%"
            lines.append(f"| {lab.split('：')[0]} | {'收盘' if ex == 'close' else '次日开盘'} | {_p(d['总超额(对数,年化)'])} | "
                         f"{_p(d['隔夜段'])} | {_p(d['日内段'])} | {occ} | {_p(fn) if fn is not None else '—'} |")
    return lines


def ls_table(out: dict) -> list[str]:
    lines = ["| 股票池 | 收盘成交 多空年化 / 夏普 | 次日开盘 多空年化 / 夏普 |", "|---|---|---|"]
    for tag, d in out["long_short"].items():
        a, b = d["close"], d["next_open"]
        lines.append(f"| {UNI_NAME[tag]} | {100 * a['多空年化']:+.1f}% / {a['多空夏普']:.2f} | "
                     f"{100 * b['多空年化']:+.1f}% / {b['多空夏普']:.2f} |")
    return lines


def full_tables(out: dict, tag: str) -> list[str]:
    lines = []
    for ex in rx.EXECUTIONS:
        lines += [f"#### {'收盘成交（原假设）' if ex == 'close' else '次日开盘成交'}", "",
                  report._tab(out["table"][tag][ex], "策略",
                              pct=("年化收益", "年化波动", "最大回撤", "超额(vs SPY)", "超额(vs SPY+波动率目标)",
                                   "选股周换手", "平均仓位")), ""]
    return lines


def section(out: dict, title: str) -> list[str]:
    lines = [f"## {title}", ""]
    for tag in out["table"]:
        inf = out["info"][tag]
        lines += [f"### {UNI_NAME[tag]}", "",
                  f"{inf['first']} 至 {inf['last']}，{inf['n_days']} 个交易日（两种成交假设共同的日期）。"
                  f"核对：收盘成交的日收益和原来的 `engine.run_strategy` 最大差 "
                  f"{max(out['check_close'][tag].values()):.1e}。", ""]
        lines += compare_table(out, tag) + [""]
        lines += ["隔夜 / 日内拆分（不扣成本，相对同一成交假设下的等权股票池）：", ""] + decomp_table(out, tag) + [""]
        lines += full_tables(out, tag)
    lines += ["### 第 1 步 LightGBM 信号的多空组合（每周，前 10% − 后 10%，不扣成本，周收益 52 期年化）", ""]
    lines += ls_table(out) + [""]
    return lines


def to_json(out: dict) -> dict:
    return {k: v for k, v in out.items() if k != "daily"}


def main():
    from capstone.data import holdout_unlocked, load_bundle
    assert not holdout_unlocked()
    b = load_bundle("dev")
    path = config.RESULTS_DIR / "preds" / "capstone_dev_lgbm_price.parquet"
    assert path.exists(), f"没有找到缓存的开发期预测 {path}"
    pred = pd.read_parquet(path)["pred"]
    out = evaluate(b, pred, universes=(None, "pit"))
    lines = ["# 评审后的稳健性补充 A：次日开盘成交（开发期，28 个 walk-forward 测试期）", "",
             f"设定哈希 `{spec.spec_hash()}`（没有改动）。预测来自缓存 `{path.name}`，没有重新训练。"
             "两种成交假设只差成交时点：第 t 天收盘出信号，原假设在 t 收盘成交，新假设在 t+1 **开盘**成交"
             "（复权开盘价 = open × adj_close / close），持有收益从 t+1 开盘算起；波动率目标的仓位也在 t+1 开盘调整。"
             "其余设定全部相同，单边 10bp。", ""]
    lines += section(out, "开发期")
    text = "\n".join(lines)
    (config.RESULTS_DIR / f"{OUT}.md").write_text(text + "\n", encoding="utf-8")
    (config.RESULTS_DIR / f"{OUT}.json").write_text(report.dump({"spec_hash": spec.spec_hash(), **to_json(out)}),
                                                     encoding="utf-8")
    for tag, df in out["daily"].items():
        df.to_csv(config.RESULTS_DIR / f"{OUT}_daily_{tag}.csv", float_format="%.10g")
    print(text)


if __name__ == "__main__":
    main()
