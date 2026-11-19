"""V5：波动率目标仓位（SPY 和第 1 步的选股组合），walk-forward 测试期 2011-01 至 2024-10。

仓位 = min(1, 目标 ÷ 预测)，不加杠杆；仓位变化 < 5 个百分点不调；成本 10bp × |Δw|。
输出 experiments/results/vol_v5_targeting.md/.json 和 experiments/figures/vol_v5_*.png。
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cv import week_end_dates
from experiments import vol_common as C
from experiments.common import predictions
from metrics import equity_curve, max_drawdown, perf_stats
from vol import settings as S
from vol.baselines import ewma_vol, hist_vol
from vol.forecast import MODEL_LABELS, MODEL_NAMES
from vol.portfolio import basket_har_forecast, basket_vol_features, daily_portfolio_returns
from vol.targeting import buy_and_hold, vol_target_returns

PCT = ("年化收益", "年化波动", "最大回撤", "平均仓位", "年换手", "滚动 60 天波动的标准差", "滚动波动偏离目标")
FMT = {c: C.pct for c in PCT} | {"夏普": lambda v: C.num(v, 2)}
EPISODES = [("2011-08 美债降级", "2011-07-01", "2011-12-31"), ("2015-08 人民币贬值", "2015-08-01", "2016-02-29"),
            ("2018-Q4", "2018-10-01", "2018-12-31"), ("2020-03 新冠", "2020-02-15", "2020-04-30"),
            ("2022 加息", "2022-01-01", "2022-12-31")]


def row(res, target=None) -> dict:
    s = res.stats(target_vol=target)
    out = {"年化收益": s["ann_return"], "年化波动": s["ann_vol"], "夏普": s["sharpe"],
           "最大回撤": s["max_drawdown"], "平均仓位": s["avg_weight"], "年换手": s["turnover_per_year"],
           "滚动 60 天波动的标准差": s["rolling_vol_std"]}
    out["滚动波动偏离目标"] = s.get("rolling_vol_mad_target", np.nan)
    return out


def episode_dd(results: dict[str, pd.Series]) -> pd.DataFrame:
    out = {}
    for name, r in results.items():
        out[name] = {lab: max_drawdown(r[(r.index >= a) & (r.index <= b)]) for lab, a, b in EPISODES}
    df = pd.DataFrame(out).T
    df.index.name = "区间内最大回撤"
    return df


def vt_block(r: pd.Series, forecasts: dict[str, pd.Series], start, label: str):
    """一组目标波动率 x 预测的对比表；返回 (表, {名字: 收益}, {名字: 结果})。"""
    bh = buy_and_hold(r, start=start)
    rows, rets, res_all = {f"买入持有 {label}": row(bh)}, {f"买入持有 {label}": bh.returns}, {"bh": bh}
    for tv in S.TARGET_VOLS:
        for name, f in forecasts.items():
            res = vol_target_returns(r, f.loc[start:], target_vol=tv)
            key = f"目标 {tv:.0%} · {name}"
            rows[key] = row(res, tv)
            rets[key] = res.returns
            res_all[(tv, name)] = res
        avg_w = res_all[(tv, list(forecasts)[min(2, len(forecasts) - 1)])].weights.mean()
        cw = buy_and_hold(r, start=start, weight=avg_w)
        key = f"目标 {tv:.0%} · 对照：固定仓位 {avg_w:.0%}（不择时）"
        rows[key] = row(cw, tv)
        rets[key] = cw.returns
    tab = pd.DataFrame(rows).T
    tab.index.name = "策略"
    return tab, rets, res_all


def main():
    text, data = [], {}
    F = C.spy()
    r = C.spy_returns()
    start = F.index[0]
    fc = {MODEL_LABELS[m]: F[f"{m}_vol"] for m in MODEL_NAMES}
    tab, rets, res_all = vt_block(r, fc, start, "SPY")
    n_days = len(res_all["bh"].returns)
    text += [f"## SPY 波动率目标（收益日 {res_all['bh'].returns.index[0].date()} 至 "
             f"{res_all['bh'].returns.index[-1].date()}，{n_days} 天，扣 10bp）", "",
             C.md_table(tab, FMT), "",
             "年换手 = 每年 Σ|Δw|（不含首次建仓）。「固定仓位」对照 = 和 HAR 版同样的平均仓位、但不随预测择时，"
             "用来区分「平均仓位低」和「择时」各自带来的回撤下降。", ""]
    data["spy_vt"] = tab.to_dict("index")

    keys = ["买入持有 SPY"] + [f"目标 12% · {MODEL_LABELS[m]}" for m in MODEL_NAMES] + \
           [k for k in rets if k.startswith("目标 12% · 对照")]
    ep = episode_dd({k: rets[k] for k in keys})
    text += ["## SPY 各次下跌中的最大回撤（目标 12%）", "", C.md_table(ep, {c: C.pct for c in ep.columns}), ""]
    data["spy_episodes"] = ep.to_dict("index")

    # 长样本（含 2008）：历史波动率和 EWMA 没有要估计的参数，可以从 2005 年就开始
    adj = C.panel().spy["adj_close"]
    long_fc = {MODEL_LABELS["hist"]: hist_vol(adj), MODEL_LABELS["ewma"]: ewma_vol(adj)}
    ls = long_fc[MODEL_LABELS["ewma"]].first_valid_index()
    ltab, lrets, _ = vt_block(r, long_fc, ls, "SPY")
    gfc = [("2008 金融危机", "2007-10-01", "2009-06-30")]
    ltab["2007-10 至 2009-06 最大回撤"] = [max_drawdown(lrets[k][(lrets[k].index >= gfc[0][1]) &
                                                       (lrets[k].index <= gfc[0][2])]) for k in ltab.index]
    text += [f"## 长样本（{ls.date()} 起，含 2008 年；只有不需要训练的历史波动率和 EWMA）", "",
             C.md_table(ltab, FMT | {"2007-10 至 2009-06 最大回撤": C.pct}), "",
             "HAR 和 LightGBM 需要 5 年训练窗口，第一个测试期从 2011 年开始，所以 2008 年只能用这两种预测看。", ""]
    data["spy_vt_long"] = ltab.to_dict("index")

    # 第 1 步的选股组合
    panel = C.panel()
    fitted_har = C.spy_fitted()["har"]
    port_rows, port_eps = {}, {}
    for model in ("lgbm", "momentum"):
        pred = predictions(model)
        rebal = week_end_dates(panel.dates).intersection(pred.index.get_level_values("date").unique())
        daily, targets, weekly = daily_portfolio_returns(pred.unstack("ticker"), panel.adj_close, rebal)
        wk = (1 + daily).groupby(np.searchsorted(rebal, daily.index, side="left")).prod() - 1
        assert np.allclose(wk.to_numpy(), weekly.returns.to_numpy(), atol=1e-10), "日收益和第 1 步周收益对不上"
        feats = basket_vol_features(targets, panel.adj_close)
        bfc = {"历史波动率（20 天，持仓篮子）": feats["hist"], "EWMA（持仓篮子）": feats["ewma"],
               "HAR（SPY 系数，持仓篮子）": basket_har_forecast(feats, fitted_har, C.splits())}
        name = {"lgbm": "LightGBM", "momentum": "12-1 动量"}[model]
        ptab, prets, pres = vt_block(daily, bfc, daily.index[0], f"第 1 步 {name} 前10%")
        ws = perf_stats(weekly.returns, 52)
        data[f"step1_{model}_weekly_check"] = ws
        port_rows[name] = ptab
        port_eps[name] = episode_dd({k: prets[k] for k in ptab.index if "12%" in k or "买入持有" in k})
        data[f"portfolio_vt_{model}"] = ptab.to_dict("index")
        data[f"portfolio_episodes_{model}"] = port_eps[name].to_dict("index")
        if model == "lgbm":
            lgbm_daily, lgbm_res, lgbm_feats = daily, pres, bfc
    for name, ptab in port_rows.items():
        text += [f"## 第 1 步 {name} 前 10% 只做多组合 + 波动率目标（每周调仓、已扣第 1 步的 10bp；"
                 f"仓位缩放再扣 10bp × |Δw|）", "", C.md_table(ptab, FMT), "",
                 C.md_table(port_eps[name], {c: C.pct for c in port_eps[name].columns}), ""]
    text += ["组合的预测用「当前持仓篮子」过去的日收益（等权）计算，只用第 t 天及以前的价格和第 t 天已知的持仓；"
             "HAR 用同一期在 SPY 上估计的系数和方差缩放。周度收益和第 1 步 `backtest_long_only` 逐周核对一致。", ""]

    # 图
    en = {"hist": "hist vol 20d", "ewma": "EWMA", "har": "HAR", "lgbm": "LightGBM", "har_lgbm": "HAR+LightGBM resid"}
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    bh = res_all["bh"].returns
    equity_curve(bh).plot(ax=axes[0], color="k", lw=1.2, label="SPY buy & hold")
    for m, c in (("hist", "C0"), ("har", "C1"), ("har_lgbm", "C3")):
        equity_curve(res_all[(0.12, MODEL_LABELS[m])].returns).plot(ax=axes[0], color=c, lw=0.9,
                                                                   label=f"vol target 12% ({en[m]})")
    axes[0].set_yscale("log"); axes[0].legend(fontsize=8); axes[0].set_title("Growth of $1 (net of costs)")
    roll = lambda x: x.rolling(S.ROLLING_VOL_WINDOW).std() * np.sqrt(252)
    roll(bh).plot(ax=axes[1], color="k", lw=1.0, label="SPY buy & hold")
    for m, c in (("hist", "C0"), ("har", "C1"), ("har_lgbm", "C3")):
        roll(res_all[(0.12, MODEL_LABELS[m])].returns).plot(ax=axes[1], color=c, lw=0.8, label=f"target 12% ({en[m]})")
    axes[1].axhline(0.12, color="grey", ls="--", lw=0.8)
    axes[1].legend(fontsize=8); axes[1].set_title("Rolling 60-day realised volatility")
    fig.tight_layout()
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.FIG_DIR / "vol_v5_spy_targeting.png", dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 4))
    base = lgbm_res["bh"].returns
    roll(base).plot(ax=ax, color="k", lw=1.0, label="step-1 LightGBM top10% (weekly, net)")
    for (tv, name), c in (((0.15, "HAR（SPY 系数，持仓篮子）"), "C1"), ((0.15, "历史波动率（20 天，持仓篮子）"), "C0")):
        roll(lgbm_res[(tv, name)].returns).plot(ax=ax, color=c, lw=0.8,
                                                label=f"target 15% ({'HAR' if 'HAR' in name else 'hist vol'})")
    ax.axhline(0.15, color="grey", ls="--", lw=0.8); ax.legend(fontsize=8)
    ax.set_title("Step-1 stock portfolio: rolling 60-day vol with and without vol targeting")
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "vol_v5_portfolio_rolling_vol.png", dpi=120); plt.close(fig)

    C.save("vol_v5_targeting", "\n".join(text), data)


if __name__ == "__main__":
    main()
