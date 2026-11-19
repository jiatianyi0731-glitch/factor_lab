"""第 2 步安慰剂检验：预测换成打乱后的值，或者用打乱的目标训练，结论应该消失。

1. 预测层面：把 HAR / LightGBM 的样本外预测在时间上随机打乱（分布不变、时点信息没了），
   以及用训练窗口内打乱的目标训练 HAR / LightGBM。损失应该明显差于 HAR，甚至差于历史波动率。
2. 仓位层面：用打乱后的预测做波动率目标（重复 20 次）。逐日打乱会让仓位每天乱跳、换手暴增，
   所以另做一种更严格的：把整条预测序列循环平移 1 年以上（保留平滑度和换手，只破坏时点）。真正预测带来的「回撤更小、滚动波动更稳」
   应该消失，结果应该接近「同样平均仓位的固定仓位」对照。
3. 上界对照（不可实现）：用真实的未来 5 天波动率做仓位，说明如果有泄漏，结果会是什么样子。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
from cv import week_end_dates
from experiments import vol_common as C
from experiments.common import predictions
from experiments.vol_v4_eval import LOSS_FMT, losses
from experiments.vol_v5_targeting import FMT, row
from vol import settings as S
from vol.forecast import MODEL_LABELS
from vol.portfolio import basket_har_forecast, basket_vol_features, daily_portfolio_returns
from vol.targeting import buy_and_hold, vol_target_returns


def permuted(s: pd.Series, seed: int) -> pd.Series:
    rng = np.random.default_rng(seed)
    v = s.to_numpy().copy()
    ok = np.isfinite(v)
    v[ok] = rng.permutation(v[ok])
    return pd.Series(v, index=s.index)


def shifted(s: pd.Series, seed: int, min_shift: int = 252) -> pd.Series:
    """整条序列循环平移 [min_shift, n - min_shift] 天：保留预测的平滑度和换手，只破坏时点。"""
    rng = np.random.default_rng(seed)
    k = int(rng.integers(min_shift, len(s) - min_shift))
    return pd.Series(np.roll(s.to_numpy(), k), index=s.index)


def summarize(rows: list[dict]) -> dict:
    df = pd.DataFrame(rows)
    return df.mean().to_dict() | {f"{c} 范围": (df[c].min(), df[c].max()) for c in ("夏普", "最大回撤")}


def main():
    text, data = [], {}
    F = C.spy()

    # 1. 预测层面
    G = F.copy()
    for m in ("har", "lgbm", "har_lgbm"):
        P = permuted(G[f"{m}_log"], config.SEED)
        scale = (G[f"{m}_vol"] / np.exp(G[f"{m}_log"]))
        G[f"{m}_shuf_log"] = P
        G[f"{m}_shuf_var"] = (np.exp(P) * scale) ** 2
    Sh = C.spy("spy_shuflabels", shuffle_labels=True)
    for m in ("har", "lgbm", "har_lgbm"):
        G[f"{m}_trainshuf_log"] = Sh[f"{m}_log"]
        G[f"{m}_trainshuf_var"] = Sh[f"{m}_var"]
    labels = dict(MODEL_LABELS)
    for m in ("har", "lgbm", "har_lgbm"):
        labels[f"{m}_shuf"] = f"{MODEL_LABELS[m]} · 预测在时间上打乱"
        labels[f"{m}_trainshuf"] = f"{MODEL_LABELS[m]} · 用打乱的目标训练"
    from vol.evaluation import loss_table
    names = ["hist", "har", "har_shuf", "lgbm_shuf", "har_lgbm_shuf", "har_trainshuf", "lgbm_trainshuf",
             "har_lgbm_trainshuf"]
    tab = loss_table(G["y"], {labels[n]: (G[f"{n}_log"], G[f"{n}_var"]) for n in names}, benchmark=labels["har"])
    tab.index.name = "SPY 安慰剂"
    text += ["## 安慰剂 1：预测层面（SPY）", "", C.md_table(tab, LOSS_FMT), ""]
    data["forecast_placebo"] = tab.to_dict("index")

    # 2. 仓位层面（SPY）
    r = C.spy_returns()
    start = F.index[0]
    rows = {"买入持有 SPY": row(buy_and_hold(r, start=start))}
    real = np.exp(F["y"])  # 真实的未来 5 天波动率（不可实现）
    for tv in S.TARGET_VOLS:
        for m in ("har", "har_lgbm"):
            rows[f"目标 {tv:.0%} · {MODEL_LABELS[m]}（真实预测）"] = row(vol_target_returns(r, F[f"{m}_vol"], tv), tv)
            reps = [row(vol_target_returns(r, permuted(F[f"{m}_vol"], config.SEED + k), tv), tv)
                    for k in range(S.N_PLACEBO)]
            sm = summarize(reps)
            rows[f"目标 {tv:.0%} · {MODEL_LABELS[m]} 逐日打乱（{S.N_PLACEBO} 次平均）"] = {
                k: v for k, v in sm.items() if "范围" not in k}
            data[f"spy_vt_placebo_range_{m}_{tv}"] = {k: v for k, v in sm.items() if "范围" in k}
            reps = [row(vol_target_returns(r, shifted(F[f"{m}_vol"], config.SEED + k), tv), tv)
                    for k in range(S.N_PLACEBO)]
            sm = summarize(reps)
            rows[f"目标 {tv:.0%} · {MODEL_LABELS[m]} 循环平移（{S.N_PLACEBO} 次平均）"] = {
                k: v for k, v in sm.items() if "范围" not in k}
            data[f"spy_vt_shift_range_{m}_{tv}"] = {k: v for k, v in sm.items() if "范围" in k}
        avg_w = vol_target_returns(r, F["har_vol"], tv).weights.mean()
        rows[f"目标 {tv:.0%} · 对照：固定仓位 {avg_w:.0%}"] = row(buy_and_hold(r, start=start, weight=avg_w), tv)
        rows[f"目标 {tv:.0%} · 上界：真实未来波动率（不可实现）"] = row(vol_target_returns(r, real, tv), tv)
    t2 = pd.DataFrame(rows).T
    t2.index.name = "策略"
    text += ["## 安慰剂 2：用打乱后的预测做波动率目标（SPY）", "", C.md_table(t2, FMT), ""]
    for tv in S.TARGET_VOLS:
        for kind, lab in (("placebo", "逐日打乱"), ("shift", "循环平移")):
            rg = data[f"spy_vt_{kind}_range_har_{tv}"]
            text += [f"目标 {tv:.0%}、HAR {lab}的 {S.N_PLACEBO} 次里：夏普 {rg['夏普 范围'][0]:.2f} 到 "
                     f"{rg['夏普 范围'][1]:.2f}，最大回撤 {rg['最大回撤 范围'][0]:.1%} 到 {rg['最大回撤 范围'][1]:.1%}。"]
    text += [""]
    data["spy_vt_placebo"] = t2.to_dict("index")

    # 3. 选股组合（第 1 步 LightGBM）
    panel = C.panel()
    pred = predictions("lgbm")
    rebal = week_end_dates(panel.dates).intersection(pred.index.get_level_values("date").unique())
    daily, targets, _ = daily_portfolio_returns(pred.unstack("ticker"), panel.adj_close, rebal)
    feats = basket_vol_features(targets, panel.adj_close)
    har = basket_har_forecast(feats, C.spy_fitted()["har"], C.splits())
    s0 = daily.index[0]
    rows = {"第 1 步 LightGBM 前10%（不缩放）": row(buy_and_hold(daily, start=s0))}
    for tv in S.TARGET_VOLS:
        rows[f"目标 {tv:.0%} · HAR（持仓篮子）"] = row(vol_target_returns(daily, har.loc[s0:], tv), tv)
        reps = [row(vol_target_returns(daily, permuted(har.loc[s0:], config.SEED + k), tv), tv)
                for k in range(S.N_PLACEBO)]
        rows[f"目标 {tv:.0%} · HAR 逐日打乱（{S.N_PLACEBO} 次平均）"] = {k: v for k, v in summarize(reps).items()
                                                                  if "范围" not in k}
        reps = [row(vol_target_returns(daily, shifted(har.loc[s0:], config.SEED + k), tv), tv)
                for k in range(S.N_PLACEBO)]
        rows[f"目标 {tv:.0%} · HAR 循环平移（{S.N_PLACEBO} 次平均）"] = {k: v for k, v in summarize(reps).items()
                                                                  if "范围" not in k}
    t3 = pd.DataFrame(rows).T
    t3.index.name = "策略"
    text += ["## 安慰剂 3：选股组合用打乱后的预测缩放", "", C.md_table(t3, FMT), ""]
    data["portfolio_vt_placebo"] = t3.to_dict("index")

    C.save("vol_placebo", "\n".join(text), data)


if __name__ == "__main__":
    main()
