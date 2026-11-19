"""第 3 步：HMM 市场状态识别（R1–R4），只用开发期数据（< HOLDOUT_START），保留集不碰。

    python -m experiments.regime_step3

输出：
* experiments/results/regime_states.md/.json      状态统计（2/3 状态）、转移矩阵、危机覆盖、滤波滞后
* experiments/results/regime_strategy.md/.json    策略对比、阈值和确认天数敏感性、安慰剂、（第 2 步）波动率目标对比
* experiments/figures/regime_filtered_vs_smoothed.png
* experiments/figures/regime_equity.png
"""
from __future__ import annotations

import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import config
from data.loader import load_panel
from experiments.common import fmt_table, save
from metrics import equity_curve, perf_stats
from regime import hmm, settings as S
from regime.features import observations
from regime.strategy import (buy_and_hold, circular_shift_placebo, position_returns, run_rule,
                             simple_returns, strategy_stats)

STATS_PCT = ("年化收益", "年化波动", "最大回撤", "平均仓位", "降仓天数占比", "年换手", "天数占比")


# ----------------------------------------------------------------------------
# 辅助
# ----------------------------------------------------------------------------
def run_lengths(labels: pd.Series) -> pd.DataFrame:
    """连续相同标签的段：每段的标签、起止位置、长度。"""
    v = labels.to_numpy()
    starts = np.r_[0, np.flatnonzero(v[1:] != v[:-1]) + 1]
    ends = np.r_[starts[1:], len(v)]
    return pd.DataFrame({"state": v[starts], "start": starts, "end": ends, "length": ends - starts})


def empirical_state_stats(labels: pd.Series, ret: pd.Series, n_states: int) -> pd.DataFrame:
    """按状态标签统计 SPY 日对数收益：年化收益（均值 × 252）、年化波动、天数占比、平均持续天数。"""
    ret = ret.reindex(labels.index)
    runs = run_lengths(labels)
    rows = []
    for k in range(n_states):
        r = ret[labels == k]
        rk = runs[runs["state"] == k]
        rows.append({"年化收益": r.mean() * S.TRADING_DAYS, "年化波动": r.std() * np.sqrt(S.TRADING_DAYS),
                     "天数占比": len(r) / len(labels), "平均持续天数": rk["length"].mean() if len(rk) else np.nan,
                     "段数": len(rk)})
    return pd.DataFrame(rows, index=pd.RangeIndex(n_states, name="状态"))


def coverage(p: pd.Series, thr: float = 0.5) -> dict:
    return {name: float(p.loc[a:b].gt(thr).mean()) for name, a, b in S.CRISES}


def filter_lag(filtered: pd.Series, smoothed: pd.Series, min_len: int = 10, search_before: int = 10) -> dict:
    """以平滑概率 > 0.5 的段（≥ min_len 天）为「事后真相」，量滤波概率进出高波动状态晚了几个交易日。"""
    s = (smoothed > 0.5).astype(int)
    f = (filtered > 0.5).to_numpy()
    runs = run_lengths(s)
    runs = runs[(runs["state"] == 1) & (runs["length"] >= min_len)]
    entry, exit_ = [], []
    for _, r in runs.iterrows():
        lo = max(0, r["start"] - search_before)
        hit = np.flatnonzero(f[lo:r["end"]])
        if len(hit):
            entry.append(lo + hit[0] - r["start"])
        if r["end"] < len(f):
            lo = max(0, r["end"] - search_before)
            miss = np.flatnonzero(~f[lo:])
            if len(miss):
                exit_.append(lo + miss[0] - r["end"])
    return {"段数": len(runs), "进入滞后中位数": float(np.median(entry)), "进入滞后均值": float(np.mean(entry)),
            "退出滞后中位数": float(np.median(exit_)), "退出滞后均值": float(np.mean(exit_)),
            "滤波与平滑不一致的天数占比": float(((filtered > 0.5) != (smoothed > 0.5)).mean())}


def _row_stats(net, pos):
    st = strategy_stats(net, pos)
    return {k: st[k] for k in ("年化收益", "年化波动", "夏普", "最大回撤", "平均仓位", "降仓天数占比",
                               "每年调仓次数", "年换手")}


def _rule_name(K, thr, low, confirm):
    return f"HMM{K} 阈值{thr} 降到{low:g} 确认{confirm}天"


# ----------------------------------------------------------------------------
# 主流程
# ----------------------------------------------------------------------------
def main():
    t0 = time.time()
    panel = load_panel()                                # 只有 < HOLDOUT_START 的数据
    spy = panel.spy["adj_close"].dropna()
    assert spy.index.max() < config.HOLDOUT_START
    obs = observations(spy)
    R = simple_returns(spy)
    out_states, out_strat = [], []
    data = {"period": [str(obs.index[0].date()), str(obs.index[-1].date())]}

    out_states.append("# 第 3 步：HMM 市场状态\n")
    out_states.append(f"观测：SPY 日对数收益 + 20 天实现波动率的对数，{obs.index[0].date()} 至 "
                      f"{obs.index[-1].date()}，{len(obs)} 天（开发期，保留集不碰）。"
                      f"GaussianHMM（full 协方差），每次拟合 {S.N_INIT} 个随机初值取对数似然最高的，"
                      f"状态按收益波动率从低到高编号。\n")

    full, wf = {}, {}
    for K in S.N_STATES_GRID:
        sc, par, filt, smooth = hmm.full_sample_fit(obs, K)
        full[K] = dict(scaler=sc, params=par, filt=filt, smooth=smooth)
        t1 = time.time()
        wf[K] = hmm.walk_forward_filter(obs, K)
        print(f"K={K}: walk-forward {len(wf[K].fits)} fits in {time.time() - t1:.0f}s")

    # ---------------- 状态统计 ----------------
    data["states"] = {}
    for K in S.N_STATES_GRID:
        f = full[K]
        par = f["params"]
        imp = par.state_summary(f["scaler"])
        lab_s = f["smooth"].to_numpy().argmax(axis=1)
        emp_s = empirical_state_stats(pd.Series(lab_s, obs.index), obs["ret"], K)
        wf_f = wf[K].filtered
        emp_w = empirical_state_stats(pd.Series(wf_f.to_numpy().argmax(axis=1), wf_f.index), obs["ret"], K)
        tm = pd.DataFrame(par.transmat, index=pd.RangeIndex(K, name="从\\到"),
                          columns=[str(k) for k in range(K)])
        init_ll = np.array(par.info["init_logliks"])
        out_states.append(f"\n## {K} 状态\n")
        out_states.append(f"全样本拟合（2005-02 至 2024-10）：对数似然 {par.loglik:.1f}；"
                          f"{len(init_ll)} 个初值中有 {int(np.sum(init_ll > par.loglik - 0.01))} 个"
                          f"收敛到最优值（±0.01），最差的低 {par.loglik - init_ll.min():.2f}。\n")
        out_states.append("**模型参数隐含的状态特征**（全样本拟合，换算回原始单位）：\n")
        out_states.append(fmt_table(imp, pct_cols=("隐含年化收益", "隐含年化波动", "隐含 20 天 RV", "平稳分布")))
        out_states.append("\n**按平滑概率最大的状态分类后的实际统计**（全样本，事后看）：\n")
        out_states.append(fmt_table(emp_s, pct_cols=("年化收益", "年化波动", "天数占比"), digits=1))
        out_states.append(f"\n**按滤波概率最大的状态分类后的实际统计**（每年扩展窗口重新拟合，样本外，"
                          f"{wf_f.index[0].date()} 起）：\n")
        out_states.append(fmt_table(emp_w, pct_cols=("年化收益", "年化波动", "天数占比"), digits=1))
        out_states.append("\n**转移矩阵**（全样本）：\n")
        out_states.append(fmt_table(tm, digits=4))
        data["states"][K] = {"implied": imp.to_dict(), "smoothed": emp_s.to_dict(), "walk_forward": emp_w.to_dict(),
                             "transmat": par.transmat.tolist(), "loglik": par.loglik,
                             "init_logliks": par.info["init_logliks"]}

    # 每年重新拟合后高波动状态的参数是否稳定
    rows = []
    for K in S.N_STATES_GRID:
        for fit in wf[K].fits:
            s = fit.params.state_summary(fit.scaler)
            rows.append({"年份": fit.year, "K": K, "训练天数": fit.n_train,
                         "最低状态年化波动": s["隐含年化波动"].iloc[0], "最高状态年化波动": s["隐含年化波动"].iloc[-1],
                         "最高状态停留概率": s["停留概率"].iloc[-1], "最低状态停留概率": s["停留概率"].iloc[0]})
    refits = pd.DataFrame(rows).set_index("年份")
    data["refits"] = refits.reset_index().to_dict(orient="records")
    out_states.append("\n## 每年重新拟合的参数（扩展窗口）\n")
    for K in S.N_STATES_GRID:
        out_states.append(f"\n{K} 状态：\n")
        out_states.append(fmt_table(refits[refits["K"] == K].drop(columns="K"),
                                    pct_cols=("最低状态年化波动", "最高状态年化波动"), digits=3))

    # ---------------- 危机覆盖 ----------------
    cov_rows = {}
    for K in S.N_STATES_GRID:
        hi = f"p{K - 1}"
        cov_rows[f"{K} 状态 · 平滑（全样本，事后）"] = coverage(full[K]["smooth"][hi])
        cov_rows[f"{K} 状态 · 滤波（全样本参数）"] = coverage(full[K]["filt"][hi])
        cov_rows[f"{K} 状态 · 滤波（扩展窗口，样本外）"] = coverage(wf[K].filtered[hi])
        if K == 3:
            cov_rows["3 状态 · 滤波（扩展窗口）· 状态 1 或 2"] = coverage(
                wf[K].filtered["p1"] + wf[K].filtered["p2"])
    cov = pd.DataFrame(cov_rows).T
    cov.index.name = "高波动状态概率 > 0.5 的天数占比"
    data["crisis_coverage"] = cov.to_dict()
    out_states.append("\n## 高波动状态是否覆盖已知危机\n")
    out_states.append(fmt_table(cov, pct_cols=tuple(cov.columns)))

    # ---------------- 滤波 vs 平滑 ----------------
    lag_rows = {}
    for K in S.N_STATES_GRID:
        hi = f"p{K - 1}"
        lag_rows[f"{K} 状态"] = filter_lag(full[K]["filt"][hi], full[K]["smooth"][hi])
    lag = pd.DataFrame(lag_rows).T
    data["filter_lag"] = lag.to_dict()
    out_states.append("\n## 滤波概率比平滑概率滞后多少（同一组全样本参数，交易日）\n")
    out_states.append("以平滑概率 > 0.5 且持续至少 10 天的段为准，量滤波概率第一次 > 0.5（进入）"
                      "和第一次 < 0.5（退出）比它晚几天；负数表示提前。\n")
    out_states.append(fmt_table(lag, pct_cols=("滤波与平滑不一致的天数占比",), digits=1))
    plot_filtered_vs_smoothed(spy, full[2], wf[2])

    # ---------------- R4 策略 ----------------
    p_high = {K: wf[K].p_high for K in S.N_STATES_GRID}
    start = p_high[2].index[0]
    dates = p_high[2].index
    grid_rows, nets, poss = {}, {}, {}
    bh_pos, bh_net, _ = buy_and_hold(R, dates)
    nets["买入持有 SPY"], poss["买入持有 SPY"] = bh_net, bh_pos
    for K in S.N_STATES_GRID:
        for thr in S.THRESHOLDS:
            for low in S.LOW_POSITIONS:
                for c in S.CONFIRM_DAYS:
                    name = _rule_name(K, thr, low, c)
                    pos, net, _ = run_rule(p_high[K], R, thr, low, c)
                    nets[name], poss[name] = net, pos
    primary = _rule_name(**{"K": S.PRIMARY["n_states"], "thr": S.PRIMARY["threshold"],
                            "low": S.PRIMARY["low_pos"], "confirm": S.PRIMARY["confirm"]})

    # 对照：和主方案平均仓位相同的固定仓位（不择时）
    avg_w = float(poss[primary].shift(1).reindex(nets[primary].index).mean())
    const_pos = pd.Series(avg_w, index=dates)
    nets[f"固定仓位 {avg_w:.2f}（同平均仓位）"] = position_returns(const_pos, R)
    poss[f"固定仓位 {avg_w:.2f}（同平均仓位）"] = const_pos
    # 反面教材：用全样本平滑概率（用了未来数据）
    leak_p = full[2]["smooth"]["p1"].loc[start:]
    lpos, lnet, _ = run_rule(leak_p, R, S.PRIMARY["threshold"], S.PRIMARY["low_pos"], S.PRIMARY["confirm"])
    leak_name = "泄漏对照：全样本平滑概率（不可用）"
    nets[leak_name], poss[leak_name] = lnet, lpos

    def table(names, a=None, b=None):
        rows = {}
        for n in names:
            net, pos = nets[n], poss[n]
            if a is not None:
                net = net.loc[a:b]
            rows[n + (" ★主方案" if n == primary else "")] = _row_stats(net, pos)
        df = pd.DataFrame(rows).T
        df.index.name = "策略"
        return df

    main_names = ["买入持有 SPY", primary, _rule_name(2, 0.7, 0.0, 2), _rule_name(2, 0.5, 0.5, 2),
                  _rule_name(3, 0.5, 0.0, 2), f"固定仓位 {avg_w:.2f}（同平均仓位）", leak_name]
    period = f"{nets[primary].index[0].date()} 至 {nets[primary].index[-1].date()}"
    out_strat.append("# 第 3 步 R4：HMM 状态择时（SPY）\n")
    out_strat.append(f"信号 = 扩展窗口、每年重新拟合的 HMM 的**滤波**概率（样本外）。第 t 天收盘算出概率、"
                     f"按收盘价调仓，赚 t+1 天的收益；单边成本 {S.COST_BPS:g}bp 按仓位变化计；现金收益 0。"
                     f"区间 {period}（开发期，保留集不碰）。主方案在看结果前定为：2 状态、阈值 0.5、降到 0、确认 2 天。\n")
    t_main = table(main_names)
    out_strat.append("## 主要对比\n")
    out_strat.append(fmt_table(t_main, pct_cols=STATS_PCT, digits=2))
    data["main"] = t_main.to_dict(orient="index")

    # 敏感性
    sens_rows = []
    for K in S.N_STATES_GRID:
        for thr in S.THRESHOLDS:
            for low in S.LOW_POSITIONS:
                for c in S.CONFIRM_DAYS:
                    st = _row_stats(nets[_rule_name(K, thr, low, c)], poss[_rule_name(K, thr, low, c)])
                    sens_rows.append({"K": K, "阈值": thr, "降到": low, "确认天数": c, **st})
    sens = pd.DataFrame(sens_rows)
    data["sensitivity"] = sens.to_dict(orient="records")
    bh = _row_stats(bh_net, bh_pos)
    out_strat.append(f"\n## 敏感性：阈值 × 降仓幅度 × 确认天数（买入持有：年化 {bh['年化收益']:.1%}、"
                     f"夏普 {bh['夏普']:.2f}、最大回撤 {bh['最大回撤']:.1%}）\n")
    s2 = sens.copy()
    s2.index = [f"HMM{r.K} · {r.阈值} · {r.降到:g} · {r.确认天数}" for r in sens.itertuples()]
    s2.index.name = "K · 阈值 · 降到 · 确认天数"
    out_strat.append(fmt_table(s2.drop(columns=["K", "阈值", "降到", "确认天数"]), pct_cols=STATS_PCT, digits=2))

    # 确认天数的影响（对其他设定取平均）
    conf = sens.groupby(["K", "确认天数"])[["夏普", "最大回撤", "每年调仓次数", "年换手", "年化收益"]].mean()
    conf.index = [f"HMM{k} · 确认{c}天" for k, c in conf.index]
    conf.index.name = "（对阈值和降仓幅度取平均）"
    out_strat.append("\n## 确认天数的影响\n")
    out_strat.append(fmt_table(conf, pct_cols=("最大回撤", "年换手", "年化收益"), digits=2))
    data["confirm_effect"] = conf.to_dict(orient="index")

    # 成本的影响：确认天数主要省的是成本
    cost_rows = {}
    for c in S.CONFIRM_DAYS:
        for bps in (0, 10, 20):
            _, net, st = run_rule(p_high[2], R, 0.5, 0.0, c, cost_bps=bps)
            cost_rows.setdefault(f"HMM2 · 0.5 · 0 · 确认{c}天", {})[f"夏普 {bps}bp"] = st["夏普"]
    cost_tab = pd.DataFrame(cost_rows).T
    cost_tab.index.name = "策略"
    out_strat.append("\n## 成本敏感性（夏普）\n")
    out_strat.append(fmt_table(cost_tab, digits=2))
    data["cost"] = cost_tab.to_dict(orient="index")

    # 分时段
    sub_rows = {}
    for lab, a, b in [("2008–2010", "2008-01-01", "2010-12-31"), ("2011–2015", "2011-01-01", "2015-12-31"),
                      ("2016–2019", "2016-01-01", "2019-12-31"), ("2020–2021", "2020-01-01", "2021-12-31"),
                      ("2022–2024-10", "2022-01-01", "2024-10-31")]:
        for n, short in [("买入持有 SPY", "买入持有"), (primary, "HMM 主方案")]:
            s = perf_stats(nets[n].loc[a:b], S.TRADING_DAYS)
            sub_rows[f"{lab} · {short}"] = {"年化收益": s["ann_return"], "夏普": s["sharpe"],
                                            "最大回撤": s["max_drawdown"]}
    sub = pd.DataFrame(sub_rows).T
    sub.index.name = "时段"
    out_strat.append("\n## 分时段\n")
    out_strat.append(fmt_table(sub, pct_cols=("年化收益", "最大回撤"), digits=2))
    data["subperiods"] = sub.to_dict(orient="index")

    # 安慰剂
    plc = circular_shift_placebo(poss[primary], R, n=500)
    real = perf_stats(nets[primary], S.TRADING_DAYS)
    plc_row = {"真实信号夏普": real["sharpe"], "安慰剂夏普均值": plc["sharpe"].mean(),
               "安慰剂夏普 5%–95%": f"{plc['sharpe'].quantile(.05):.2f} 到 {plc['sharpe'].quantile(.95):.2f}",
               "真实信号的分位数": float((plc["sharpe"] < real["sharpe"]).mean()),
               "真实信号最大回撤": real["max_drawdown"], "安慰剂最大回撤中位数": plc["max_drawdown"].median()}
    data["placebo"] = {k: (v if isinstance(v, str) else float(v)) for k, v in plc_row.items()}
    out_strat.append("\n## 安慰剂：把主方案的仓位序列整体循环平移（500 次）\n")
    out_strat.append("平移保留了降仓天数、持续时间和换手，只是和行情错开。安慰剂的夏普应该接近"
                     "同平均仓位的不择时组合；真实信号要明显更好才算有择时能力。\n")
    out_strat.append(fmt_table(pd.DataFrame([plc_row], index=pd.Index([primary], name="策略")),
                               pct_cols=("真实信号最大回撤", "安慰剂最大回撤中位数", "真实信号的分位数"), digits=2))

    # ---------------- 和第 2 步的波动率目标对比 ----------------
    vt = vol_target_comparison(R, poss, primary, data)
    out_strat.append(vt)

    plot_equity(nets, ["买入持有 SPY", primary, _rule_name(2, 0.5, 0.5, 2), _rule_name(3, 0.5, 0.0, 2)])
    save("regime_states", "\n".join(out_states), {k: v for k, v in data.items()
                                                  if k in ("period", "states", "refits", "crisis_coverage",
                                                           "filter_lag")})
    save("regime_strategy", "\n".join(out_strat), {k: v for k, v in data.items()
                                                   if k not in ("states", "refits", "crisis_coverage",
                                                                "filter_lag")})
    print(f"[regime_step3: {time.time() - t0:.0f}s]")


def vol_target_comparison(R, poss, primary, data) -> str:
    """三方对比：买入持有、第 2 步的波动率目标、HMM。全部用第 2 步的 ``vol.targeting``
    （同样的收盘调仓、仓位漂移、5 个百分点不调整区间和 10bp 成本），区间 = 第 2 步预测覆盖的日期。

    第 2 步的模块不能用时，只说明「等第 2 步」，不在这里另写一份。
    """
    try:
        from vol import targeting as VT
        from vol.data import load_vix
        from vol.forecast import spy_forecasts
    except ImportError as e:
        data["vol_target"] = f"pending: step 2 not available ({e})"
        return ("\n## 和第 2 步波动率目标的对比\n\n**等第 2 步**：`vol.targeting.vol_target_returns` "
                "还不能用，这一节在第 2 步完成后补上。\n")
    panel = load_panel()
    F, _, _ = spy_forecasts(panel, load_vix(panel.dates))
    dec = pd.DatetimeIndex(F.index.get_level_values(0)).unique().sort_values()
    a, b = dec[0], dec[-1]
    res = {"买入持有 SPY": VT.buy_and_hold(R, start=a)}
    for m, lab in (("hist", "历史波动率"), ("har", "HAR"), ("lgbm", "LightGBM")):
        for tv in (0.12, 0.15):
            fc = pd.Series(F[f"{m}_vol"].to_numpy(), index=dec)
            res[f"波动率目标 {tv:.0%} · {lab}"] = VT.vol_target_returns(R, fc, target_vol=tv)
    hmm_names = [primary, _rule_name(2, 0.5, 0.5, 2), _rule_name(3, 0.5, 0.0, 2), _rule_name(3, 0.5, 0.0, 1)]
    for n in hmm_names:
        res[n + (" ★主方案" if n == primary else "")] = VT.apply_positions(R, poss[n].loc[a:b])
    start = max(r.returns.index[0] for r in res.values())
    end = min(r.returns.index[-1] for r in res.values())
    rows = {}
    for n, r in res.items():
        net = r.returns.loc[start:end]
        s = perf_stats(net, S.TRADING_DAYS)
        rv = net.rolling(60).std() * np.sqrt(S.TRADING_DAYS)
        years = len(net) / S.TRADING_DAYS
        rows[n] = {"年化收益": s["ann_return"], "年化波动": s["ann_vol"], "夏普": s["sharpe"],
                   "最大回撤": s["max_drawdown"], "平均仓位": float(r.weights.loc[start:end].mean()),
                   "年换手": float(r.turnover.loc[start:end].sum() / years),
                   "60 天滚动波动的标准差": float(rv.std())}
    tab = pd.DataFrame(rows).T
    tab.index.name = "策略"
    data["vol_target"] = {"period": [str(start.date()), str(end.date())], "table": tab.to_dict(orient="index")}
    return ("\n## 三方对比：买入持有 vs 第 2 步波动率目标 vs HMM\n\n"
            f"区间 {start.date()} 至 {end.date()}（第 2 步的 walk-forward 预测从 2011 年开始）。"
            "三者都用第 2 步的 `vol.targeting.apply_positions` 计算：收盘决策、次日收益、仓位随价格漂移、"
            "和目标差 5 个百分点以内不调、单边 10bp。波动率预测取第 2 步 `vol.forecast.spy_forecasts` 的样本外预测。\n\n"
            + fmt_table(tab, pct_cols=("年化收益", "年化波动", "最大回撤", "平均仓位", "年换手",
                                       "60 天滚动波动的标准差"), digits=2) + "\n")


# ----------------------------------------------------------------------------
# 图
# ----------------------------------------------------------------------------
def plot_filtered_vs_smoothed(spy: pd.Series, full2: dict, wf2) -> None:
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    filt, smooth = full2["filt"]["p1"], full2["smooth"]["p1"]
    fig = plt.figure(figsize=(13, 10))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.1, 1, 1.1], hspace=0.35, wspace=0.15)
    ax0 = fig.add_subplot(gs[0, :])
    px = spy.loc[filt.index]
    ax0.plot(px.index, px, color="#333", lw=0.8)
    ax0.set_yscale("log")
    hi = wf2.p_high > 0.5
    ax0.fill_between(hi.index, px.min(), px.max(), where=hi.to_numpy(), color="#d62728", alpha=0.18, lw=0,
                     label="高波动状态（扩展窗口滤波概率 > 0.5，样本外）")
    ax0.set_title("SPY 复权价（对数坐标）与 HMM 高波动状态")
    ax0.legend(loc="upper left", fontsize=8)
    ax1 = fig.add_subplot(gs[1, :])
    ax1.plot(smooth.index, smooth, color="#1f77b4", lw=0.8, label="平滑概率 P(s_t | 全部数据)（前向-后向，事后）")
    ax1.plot(filt.index, filt, color="#d62728", lw=0.6, alpha=0.8, label="滤波概率 P(s_t | 第 t 天及以前)（实时）")
    ax1.set_ylim(-0.03, 1.03)
    ax1.set_title("2 状态 HMM（全样本参数）：高波动状态概率")
    ax1.legend(loc="upper right", fontsize=8)
    for j, (a, b, ttl) in enumerate([("2011-06-15", "2012-02-15", "2011 年 8 月放大（进入和退出）"),
                                     ("2020-01-15", "2020-08-31", "2020 年新冠放大（进入和退出）")]):
        ax = fig.add_subplot(gs[2, j])
        ax.plot(smooth.loc[a:b].index, smooth.loc[a:b], color="#1f77b4", lw=1.2, label="平滑")
        ax.plot(filt.loc[a:b].index, filt.loc[a:b], color="#d62728", lw=1.0, label="滤波")
        ax.plot(wf2.p_high.loc[a:b].index, wf2.p_high.loc[a:b], color="#ff7f0e", lw=1.0, ls="--",
                label="滤波（扩展窗口，样本外）")
        ax.set_ylim(-0.03, 1.03)
        ax.set_title(ttl)
        ax.tick_params(axis="x", labelsize=7)
        ax.legend(fontsize=7, loc="center right")
    fig.savefig(config.FIGURES_DIR / "regime_filtered_vs_smoothed.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_equity(nets: dict, names: list) -> None:
    fig, ax = plt.subplots(figsize=(12, 5))
    for n in names:
        ax.plot(equity_curve(nets[n]), lw=1.0, label=n)
    ax.set_yscale("log")
    ax.set_title("净值（扣 10bp，开发期）")
    ax.legend(fontsize=8)
    fig.savefig(config.FIGURES_DIR / "regime_equity.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "PingFang SC", "Heiti SC", "STHeiti", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


if __name__ == "__main__":
    main()
