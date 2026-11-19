"""V4：SPY 和个股的波动率预测评估（walk-forward 测试期 2011-01 至 2024-10，保留集不碰）。

输出 experiments/results/vol_v4_eval.md/.json 和 experiments/figures/vol_v4_spy_forecasts.png。
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments import vol_common as C
from vol.evaluation import loss_table, mincer_zarnowitz, qlike
from vol.forecast import MODEL_LABELS, MODEL_NAMES

LOSS_FMT = {"MSE": lambda v: C.num(v, 4), "QLIKE": lambda v: C.num(v, 4),
            "MSE 相对 HAR": C.pct, "QLIKE 相对 HAR": C.pct,
            "MSE DM t": lambda v: C.num(v, 2), "QLIKE DM t": lambda v: C.num(v, 2)}


def forecasts_of(F, names=MODEL_NAMES):
    return {MODEL_LABELS[m]: (F[f"{m}_log"], F[f"{m}_var"]) for m in names}


def losses(F, names=MODEL_NAMES) -> pd.DataFrame:
    tab = loss_table(F["y"], forecasts_of(F, names), benchmark=MODEL_LABELS["har"])
    tab.index.name = "预测"
    return tab


def mz_table(F, pooled: bool = False) -> pd.DataFrame:
    rows = {}
    for m in MODEL_NAMES:
        r = mincer_zarnowitz(F["y"], F[f"{m}_log"])
        v = mincer_zarnowitz(np.exp(2 * F["y"]), F[f"{m}_var"])
        row = {"截距 a（对数）": r["a"], "斜率 b（对数）": r["b"], "R²（对数）": r["r2"],
               "斜率 b（方差）": v["b"], "R²（方差）": v["r2"]}
        if not pooled:
            row = {**row, "a 的 NW 标准误": r["se_a"], "b 的 NW 标准误": r["se_b"], "b=1 的 t": r["t_b_eq_1"]}
        rows[MODEL_LABELS[m]] = row
    out = pd.DataFrame(rows).T
    out.index.name = "预测"
    order = ["截距 a（对数）", "斜率 b（对数）", "R²（对数）"] + \
            ([] if pooled else ["a 的 NW 标准误", "b 的 NW 标准误", "b=1 的 t"]) + ["斜率 b（方差）", "R²（方差）"]
    return out[order]


def yearly_qlike(F) -> pd.DataFrame:
    G = F.dropna()
    out = {}
    for m in MODEL_NAMES:
        out[MODEL_LABELS[m]] = pd.Series(qlike(G["y"], G[f"{m}_var"]), index=G.index)
    df = pd.DataFrame(out).groupby(G.index.year).mean()
    df.index.name = "年份"
    return df


def har_coef_summary(tag) -> pd.DataFrame:
    I = C.fold_info(tag, "har")
    cols = ["b_const", "b_har_d", "b_har_w", "b_har_m", "var_scale"]
    out = I[cols].agg(["mean", "min", "max"]).T
    out.index = ["常数", "β_d（1 天）", "β_w（5 天）", "β_m（22 天）", "方差缩放 c"]
    out.columns = ["28 期均值", "最小", "最大"]
    out.index.name = "系数"
    return out


def main():
    F = C.spy()
    S_ = C.stocks()
    text, data = [], {}

    t1 = losses(F)
    text += [f"## SPY：损失对比（{F.dropna().index[0].date()} 至 {F.dropna().index[-1].date()}，{t1.attrs['n']} 个交易日）",
             "", C.md_table(t1, LOSS_FMT), "",
             "相对 HAR = (HAR 损失 − 该预测损失) ÷ HAR 损失，正数表示更好。DM t：损失差的 Newey–West t 统计量（滞后 10），正数表示显著优于 HAR。", ""]
    data["spy_loss"] = t1.to_dict("index")

    t2 = losses(S_)
    nd = S_.dropna().index.get_level_values("date").nunique()
    text += [f"## 个股（pooled）：损失对比（{t2.attrs['n']:,} 个股票-日，{nd} 个交易日）", "",
             C.md_table(t2, LOSS_FMT), "",
             "HAR 和 LightGBM 都是所有股票共用一组参数。DM t 先对每天的横截面损失差求平均，再做时间序列 Newey–West。", ""]
    data["stock_loss"] = t2.to_dict("index")

    mz = mz_table(F)
    text += ["## Mincer–Zarnowitz 回归（SPY）", "",
             "对数：log RV_实际 = a + b · 对数预测；方差：RV²_实际 = a + b · 方差预测。理想值 a = 0、b = 1。", "",
             C.md_table(mz), ""]
    data["spy_mz"] = mz.to_dict("index")
    mzs = mz_table(S_, pooled=True)
    text += ["## Mincer–Zarnowitz 回归（个股 pooled）", "", C.md_table(mzs), ""]
    data["stock_mz"] = mzs.to_dict("index")

    yq = yearly_qlike(F)
    text += ["## SPY 逐年 QLIKE", "", C.md_table(yq, {c: lambda v: C.num(v, 3) for c in yq.columns}), ""]
    data["spy_yearly_qlike"] = yq.to_dict("index")

    # 泄漏排查：VIX 的时间（VIX 16:15 收盘，比 SPY 晚 15 分钟）和 VIX 的贡献
    abl = {}
    for tag, mode, lab in (("spy", "same_day", "第 t 天 VIX（主设定）"), ("spy_vixlag1", "lag1", "第 t−1 天 VIX"),
                           ("spy_novix", "none", "不用 VIX")):
        G = C.spy(tag, vix_mode=mode)
        t = losses(G, ["har", "lgbm", "har_lgbm"])
        for m in ("lgbm", "har_lgbm"):
            r = t.loc[MODEL_LABELS[m]]
            abl[f"{MODEL_LABELS[m]} · {lab}"] = {"MSE 相对 HAR": r["MSE 相对 HAR"], "MSE DM t": r["MSE DM t"],
                                                 "QLIKE 相对 HAR": r["QLIKE 相对 HAR"], "QLIKE DM t": r["QLIKE DM t"]}
    abl = pd.DataFrame(abl).T
    abl.index.name = "SPY 消融"
    text += ["## 泄漏排查：VIX 的时间和贡献（SPY）", "", C.md_table(abl, LOSS_FMT), ""]
    data["spy_vix_ablation"] = abl.to_dict("index")

    imp = {}
    for model in ("lgbm", "har_lgbm"):
        fitted = C.spy_fitted()[model]
        g = pd.concat([(m.model_.lgbm_ if hasattr(m.model_, "lgbm_") else m.model_).feature_importance_
                       for m in fitted], axis=1)
        g = g / g.sum()
        imp[MODEL_LABELS[model]] = g.mean(axis=1)
    imp = pd.DataFrame(imp)
    imp.index.name = "特征（SPY，28 期平均的增益占比）"
    text += ["## LightGBM 特征重要性（SPY）", "", C.md_table(imp, {c: C.pct for c in imp.columns}), ""]
    data["spy_importance"] = imp.to_dict("index")

    for tag, lab in (("spy", "SPY"), ("stocks", "个股 pooled")):
        h = har_coef_summary(tag)
        text += [f"## HAR 系数（{lab}，28 个训练窗口）", "", C.md_table(h), ""]
        data[f"har_coef_{tag}"] = h.to_dict("index")
    for tag, model in (("spy", "lgbm"), ("spy", "har_lgbm"), ("stocks", "lgbm"), ("stocks", "har_lgbm")):
        I = C.fold_info(tag, model)
        data[f"rounds_{tag}_{model}"] = {"median": float(I["best_iteration"].median()),
                                         "min": int(I["best_iteration"].min()), "max": int(I["best_iteration"].max())}
    text += ["早停轮数（中位数 / 最小 / 最大）：" + "；".join(
        f"{t}·{MODEL_LABELS[m]} {data[f'rounds_{t}_{m}']['median']:.0f} / {data[f'rounds_{t}_{m}']['min']} / "
        f"{data[f'rounds_{t}_{m}']['max']}" for t, m in (("spy", "lgbm"), ("spy", "har_lgbm"),
                                                         ("stocks", "lgbm"), ("stocks", "har_lgbm"))), ""]

    # 图：SPY 预测和实际（图里用英文，和第 1 步一致，避免缺中文字体）
    en = {"hist": "hist vol 20d", "ewma": "EWMA", "har": "HAR", "lgbm": "LightGBM", "har_lgbm": "HAR + LightGBM resid"}
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    real = np.exp(F["y"])
    axes[0].plot(real.index, real, color="0.75", lw=0.6, label="realized RV(t+1..t+5)")
    for m, c in (("hist", "C0"), ("har", "C1"), ("har_lgbm", "C3")):
        axes[0].plot(F.index, F[f"{m}_vol"], lw=0.8, color=c, label=en[m])
    axes[0].set_yscale("log"); axes[0].legend(fontsize=8)
    axes[0].set_title("SPY annualised vol: forecasts vs realized (log scale, out-of-sample)")
    axes[1].plot(F.index, F["lgbm_vol"], lw=0.8, color="C2", label=en["lgbm"])
    axes[1].plot(F.index, F["har_vol"], lw=0.8, color="C1", label=en["har"])
    axes[1].set_yscale("log"); axes[1].legend(fontsize=8)
    axes[1].set_title("Plain LightGBM is pulled to the training mean in 2020-03 and 2021H2-2022H1")
    fig.tight_layout()
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.FIG_DIR / "vol_v4_spy_forecasts.png", dpi=120)
    plt.close(fig)

    C.save("vol_v4_eval", "\n".join(text), data)


if __name__ == "__main__":
    main()
