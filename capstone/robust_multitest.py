"""评审后的稳健性补充 B：多重检验折算（开发期）。

    .venv/bin/python -m capstone.robust_trials      # 先生成试验族的日收益（约 8 分钟，缓存在 data/cache/）
    .venv/bin/python -m capstone.robust_multitest

只用开发期数据。三项计算：

1. 主策略、变体 2 的 **Deflated Sharpe Ratio**：N 取宽松（37）和保守（143）两种口径
   （盘点见下面的 ``INVENTORY``，逐项明细在结果文件里）；各试验夏普的方差优先用「试验族」
   （117 个能从缓存预测完整复现日收益的组合，同一区间、同一引擎），另用盘点里 37 个宽松口径变体
   文件中写着的夏普做敏感性。另外报一个「相对 SPY」的版本（日超额收益的夏普，即信息比率）。
2. 核心信号周度 IC（t = 1.60，720 周）的 Bonferroni、Holm、BH 折算 p 值。
3. **White's Reality Check / Hansen SPA**，基准 SPY，对象是试验族（去掉只从 2014 年开始的 8 年窗口，
   11 组预测 × 9 = 99 个）和预先登记的 4 个策略。

公式见 ``capstone/robust_stats.py``。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
from capstone import report
from capstone import robust_stats as rs
from capstone import robust_trials as rt

OUT = "capstone_robust_multitest"
ANN = 252

# ----------------------------------------------------------------------------
# 盘点（来自各步 README 和 experiments/results/，逐项明细见结果 .md）
# 宽松口径：有可能被选成最终策略、彼此有实质差别的选股 / 组合配置（成本格点、分时段、股票池版本不算）。
# 保守口径：开发期看过收益类结果的所有策略 / 信号 / 参数组合（含网格每个格点、成本格点、只用已入指数版本、
#           多空信号、单独特征）。两种口径都不算：安慰剂、对照基准、分时段切片、重复报告、不看收益的诊断。
# ----------------------------------------------------------------------------
INVENTORY = [
    # (步骤, 类别, 宽松, 保守, 明细 / 出处)
    ("第 1 步", "模型 × 调仓（动量、岭回归、LightGBM × 每周、每两周、缓冲区）", 9, 9, "s6_backtest.md"),
    ("第 1 步", "训练窗口（岭回归、LightGBM × 3 年、8 年）", 4, 4, "s7_robustness.md"),
    ("第 1 步", "成本格点（只做多，0/20/30bp 等）", 0, 9, "s6_backtest.md"),
    ("第 1 步", "信号层面（各模型 IC / 多空）", 0, 7, "s5_ic.md、s7_robustness.md"),
    ("第 1 步", "只用已入指数的版本", 0, 6, "README.md 幸存者偏差诊断"),
    ("第 2 步", "选股组合 × 波动率预测（历史、EWMA、HAR）× 目标（12%、15%），LightGBM 和动量两个组合", 12, 12,
     "vol_v5_targeting.md"),
    ("第 2 步", "SPY 波动率目标（5 种预测 × 2 个目标）", 0, 10, "vol_v5_targeting.md"),
    ("第 3 步", "HMM：2/3 状态 × 降到 0 / 0.5（宽松）；阈值 × 确认天数全网格（保守）", 4, 24, "regime_strategy.md"),
    ("第 3 步", "HMM 成本格点", 0, 6, "regime_strategy.md"),
    ("第 4 步", "LightGBM + FinBERT / Qwen 原文 / Qwen 匿名化", 3, 3, "text_t6_lgbm*.md"),
    ("第 4 步", "单独情绪特征（3 个来源 × 半衰期 10/20/60 天）", 0, 9, "text_t6_lgbm.md"),
    ("第 4 步", "事件研究（4 个来源 × 3 个窗口）", 0, 12, "text_t5_event_study.md"),
    ("第 5 步", "LightGBM + 文本关联 / GICS / 两者", 3, 3, "text_n2_leadlag.md"),
    ("第 5 步", "单独特征（gap / raw × 1 周 / 1 月 × 文本 / GICS）", 0, 8, "text_n2_leadlag.md"),
    ("第 5 步", "残差特征", 0, 6, "text_n2_leadlag.md"),
    ("收尾", "主策略、变体 3（变体 1、2 和第 1 步重复）", 2, 2, "capstone_dev.md"),
    ("收尾", "只用已入指数版本、成本格点、信号", 0, 13, "capstone_dev.md"),
]
N_LOOSE = sum(r[2] for r in INVENTORY)
N_CONS = sum(r[3] for r in INVENTORY)
assert (N_LOOSE, N_CONS) == (37, 143)

# 宽松口径 37 个变体在结果文件里写着的年化夏普（周度 ×√52 或日度 ×√252，口径不完全统一，只做敏感性）
LOOSE_SHARPES = {
    "s1": [1.006, 1.038, 1.001, 0.639, 0.785, 0.720, 0.787, 0.887, 0.836, 0.578, 0.626, 0.699, 0.795],
    "s2": [0.77, 0.78, 0.79, 0.81, 0.83, 0.83, 0.96, 0.96, 0.92, 0.96, 0.98, 0.96],
    "s3": [0.66, 0.71, 0.94, 0.81],
    "s4": [0.776, 0.790, 0.781],
    "s5": [0.804, 0.761, 0.804],
    "capstone": [0.998, 0.931],
}
assert sum(len(v) for v in LOOSE_SHARPES.values()) == N_LOOSE

# 信号层面的检验族：开发期全样本、真实候选（不含安慰剂、切片）的 IC 或 IC 差的 t 值，单边 H1：IC > 0
IC_FAMILY = {
    "第 1 步 LightGBM（核心信号）": 1.600, "第 1 步 动量": 1.620, "第 1 步 岭回归": 1.567,
    "第 1 步 岭回归 3 年": 0.802, "第 1 步 LightGBM 3 年": 0.780, "第 1 步 岭回归 8 年": 1.768,
    "第 1 步 LightGBM 8 年": 1.878, "第 1 步 LightGBM 只用已入指数": 1.040,
    "第 4 步 FinBERT h10": -0.536, "第 4 步 FinBERT h20": -0.632, "第 4 步 FinBERT h60": -0.607,
    "第 4 步 Qwen 原文 h10": 2.077, "第 4 步 Qwen 原文 h20": 1.967, "第 4 步 Qwen 原文 h60": 1.857,
    "第 4 步 Qwen 匿名 h10": 1.837, "第 4 步 Qwen 匿名 h20": 1.799, "第 4 步 Qwen 匿名 h60": 1.709,
    "第 4 步 LightGBM+FinBERT IC 差": 0.463, "第 4 步 LightGBM+Qwen 原文 IC 差": 0.550,
    "第 4 步 LightGBM+Qwen 匿名 IC 差": 1.269,
    "第 5 步 文本 gap 1 周": 4.357, "第 5 步 文本 gap 1 月": 3.443, "第 5 步 文本 raw 1 周": -0.745,
    "第 5 步 文本 raw 1 月": -1.367, "第 5 步 GICS gap 1 周": 4.537, "第 5 步 GICS gap 1 月": 3.173,
    "第 5 步 GICS raw 1 周": -1.312, "第 5 步 GICS raw 1 月": -2.461,
    "第 5 步 残差 net_gap_1w⊥gics,ret": 1.411, "第 5 步 残差 net_gap_1m⊥gics,ret": 0.491,
    "第 5 步 残差 net_raw_1w⊥gics_raw": -0.134, "第 5 步 残差 net_gap_1w⊥ret": 1.263,
    "第 5 步 残差 gics_gap_1w⊥ret": 1.060, "第 5 步 残差 net_gap_1m⊥ret": 0.225,
    "第 5 步 LightGBM+文本 IC 差": 0.026, "第 5 步 LightGBM+GICS IC 差": 0.659,
    "第 5 步 LightGBM+文本+GICS IC 差": 0.946,
}
CORE = "第 1 步 LightGBM（核心信号）"

TARGETS = {"主策略": rt.PREREG["main"], "变体 2": rt.PREREG["v2_no_voltarget"]}


# ----------------------------------------------------------------------------
# 计算
# ----------------------------------------------------------------------------
def dsr_block(daily: pd.DataFrame) -> dict:
    """各目标策略在两种 N、两种方差来源下的 DSR；绝对夏普和相对 SPY（信息比率）各一套。"""
    trials = daily.drop(columns="SPY")
    spy = daily["SPY"]
    sr_trials = {k: rs.sharpe_moments(trials[k])["sr"] for k in trials}
    ir_trials = {k: rs.sharpe_moments((trials[k] - spy).dropna())["sr"] for k in trials}
    var_family = float(np.var(list(sr_trials.values()), ddof=1))
    var_family_ir = float(np.var(list(ir_trials.values()), ddof=1))
    loose = np.concatenate([np.asarray(v) for v in LOOSE_SHARPES.values()])
    var_loose_listed = float(np.var(loose, ddof=1) / ANN)
    out = {"var_sr_family_daily": var_family, "var_ir_family_daily": var_family_ir,
           "var_sr_loose_listed_daily": var_loose_listed, "n_family": trials.shape[1],
           "family_sharpe_ann": {k: v * np.sqrt(ANN) for k, v in sr_trials.items()}, "targets": {}}
    for name, key in TARGETS.items():
        r = trials[key].dropna()
        m = rs.sharpe_moments(r)
        a = rs.sharpe_moments((trials[key] - spy).dropna())
        row = {"年化夏普": m["sr"] * np.sqrt(ANN), "T": m["T"], "偏度": m["skew"], "峰度": m["kurt"],
               "相对 SPY 年化信息比率": a["sr"] * np.sqrt(ANN), "超额 偏度": a["skew"], "超额 峰度": a["kurt"],
               "族内夏普排名": int(pd.Series(sr_trials).rank(ascending=False)[key]),
               "族内信息比率排名": int(pd.Series(ir_trials).rank(ascending=False)[key])}
        res = {}
        # 方差的第三种来源：纯抽样误差（真实夏普都相同时，估计值的方差 ≈ 1/T），给出最低的门槛
        var_null = 1.0 / m["T"]
        for nlab, n in (("N=1（不折算）", 1), (f"宽松 N={N_LOOSE}", N_LOOSE), (f"保守 N={N_CONS}", N_CONS)):
            for vlab, v, vir in (("族内方差", var_family, var_family_ir),
                                 ("37 个变体文件夏普的方差", var_loose_listed, None),
                                 ("纯抽样方差 1/T", var_null, var_null)):
                if n == 1 and vlab != "族内方差":
                    continue
                d = rs.deflated_sharpe(m["sr"], m["T"], m["skew"], m["kurt"], n, v)
                cell = {"SR0 年化": d["sr0"] * np.sqrt(ANN), "DSR": d["dsr"]}
                if vir is not None:
                    di = rs.deflated_sharpe(a["sr"], a["T"], a["skew"], a["kurt"], n, vir)
                    cell.update({"相对 SPY：SR0 年化": di["sr0"] * np.sqrt(ANN), "相对 SPY：DSR": di["dsr"]})
                res[f"{nlab} · {vlab}"] = cell
        row["DSR"] = res
        out["targets"][name] = row
    return out


def ic_block() -> dict:
    names = list(IC_FAMILY)
    t = np.array([IC_FAMILY[k] for k in names])
    p = np.array([rs.p_from_t(x) for x in t])          # 单边，正态近似（周数 511–720）
    core = names.index(CORE)
    p_core_t = rs.p_from_t(IC_FAMILY[CORE], df=719)
    out = {"核心 t": IC_FAMILY[CORE], "核心 单边 p（t 分布 df=719）": p_core_t, "核心 单边 p（正态）": float(p[core]),
           "核心 双边 p": rs.p_from_t(IC_FAMILY[CORE], df=719, one_sided=False),
           "检验族大小": len(names), "族内 p<0.05 的个数": int((p < 0.05).sum()),
           "核心在族内的 p 排名": int(pd.Series(p).rank(method="min")[core])}
    for lab, n in ((f"族内 {len(names)} 个检验", len(names)), (f"保守 N={N_CONS}（其余按 p=1）", N_CONS)):
        out[lab] = {"Bonferroni": float(rs.bonferroni(p, n)[core]), "Holm": float(rs.holm(p, n)[core]),
                    "BH（q 值）": float(rs.benjamini_hochberg(p, n)[core])}
    out["Bonferroni（宽松 N=37）"] = float(rs.bonferroni([p[core]], N_LOOSE)[0])
    out["族内各检验"] = {k: {"t": float(x), "p": float(pp), "Holm": float(h), "BH": float(b)}
                      for k, x, pp, h, b in zip(names, t, p, rs.holm(p), rs.benjamini_hochberg(p))}
    return out


def spa_block(daily: pd.DataFrame, n_boot: int = 2000, blocks=(10.0,)) -> dict:
    trials = daily.drop(columns="SPY")
    keep = [c for c in trials if not c.startswith(("s1_lgbm_ty8", "s1_ridge_ty8"))]   # 8 年窗口只从 2014 年开始
    sub = trials[keep].dropna()
    spy = daily["SPY"].reindex(sub.index)
    d = sub.sub(spy, axis=0)
    out = {"区间": f"{sub.index.min().date()} 至 {sub.index.max().date()}", "T": len(sub)}
    for b in blocks:
        res = rs.spa_test(d.to_numpy(), n_boot=n_boot, block=b, seed=0)
        res["best_name"] = keep[res["best"]]
        res["best_ann_excess_mean"] = float(d.iloc[:, res["best"]].mean() * ANN)
        out[f"试验族 K={len(keep)} · 块长 {b:g}"] = res
        pre = [rt.PREREG[k] for k in ("main", "v1_step1_weekly", "v2_no_voltarget", "v3_plus_qwen")]
        res2 = rs.spa_test(d[pre].to_numpy(), n_boot=n_boot, block=b, seed=0)
        res2["best_name"] = pre[res2["best"]]
        res2["best_ann_excess_mean"] = float(d[pre].iloc[:, res2["best"]].mean() * ANN)
        out[f"预先登记 4 个 · 块长 {b:g}"] = res2
    return out


# ----------------------------------------------------------------------------
# 报告
# ----------------------------------------------------------------------------
UNI = {"full": "完整股票池（当前成分股，有幸存者偏差）", "pit": "只用已入指数的股票（主结论口径）"}


def md(res: dict) -> str:
    L = ["# 评审后的稳健性补充 B：多重检验折算（开发期）", "",
         "只用开发期（2011-01 至 2024-10，28 个 walk-forward 测试期）。公式和实现：`capstone/robust_stats.py`；"
         "测试：`tests/test_capstone_robust.py`（DSR 复现 Bailey & López de Prado 2014 的数值例子 0.90，"
         "PSR、最大夏普期望、Holm 的族错误率、SPA 的检验水平都在已知分布的合成数据上检查）。", "",
         "## 1. 一共试过多少个变体", "",
         "| 步骤 | 类别 | 宽松 | 保守 | 出处 |", "|---|---|---|---|---|"]
    L += [f"| {a} | {b} | {c} | {d} | `{e}` |" for a, b, c, d, e in INVENTORY]
    L += [f"| **合计** | | **{N_LOOSE}** | **{N_CONS}** | |", "",
          "- **宽松口径**：只算有可能被选成最终策略、彼此有实质差别的选股 / 组合配置；成本格点、分时段、"
          "股票池版本、HMM 的阈值和确认天数微调都不算独立试验。严格按预先登记的规则（选股核心只在 LightGBM 和岭回归里选），"
          "去掉动量的 9 个是 28，再去掉 HMM 的 4 个是 24。",
          "- **保守口径**：开发期看过收益类结果的所有策略、信号、参数组合都算，包括每个网格格点、成本格点、"
          "只用已入指数的版本、多空信号组合和单独特征。",
          "- 两种口径都**不算**：安慰剂（随机信号、打乱标签、打乱分数、随机关联、时点平移）、对照基准、分时段和 2018 年起的切片、"
          "重复报告（例如收尾的变体 1、2 就是第 1 步的设定）、不看收益的诊断，以及在训练窗口内部选的超参数（岭回归 alpha、LightGBM 早停）。",
          "- 判断问题：第 4 步事件研究的截止前 / 截止后当作切片没算（算进去保守 N = 167）；第 5 步的 GICS 按真实候选算"
          "（当作对照的话宽松 36、保守 137）。这几种 N 对下面的结论没有影响。", ""]
    for tag, r in res["dsr"].items():
        L += [f"## 2. Deflated Sharpe Ratio · {UNI[tag]}", "",
              f"试验族：{r['n_family']} 个能从缓存预测完整复现日收益的组合（13 组预测 × 3 种调仓 × 不加 / 12% / 15% 波动率目标，"
              f"收盘成交、10bp、同一引擎），族内年化夏普的标准差 {np.sqrt(r['var_sr_family_daily'] * ANN):.3f}；"
              f"相对 SPY 的年化信息比率的标准差 {np.sqrt(r['var_ir_family_daily'] * ANN):.3f}。敏感性：宽松口径 37 个变体文件里写着的夏普，"
              f"标准差 {np.sqrt(r['var_sr_loose_listed_daily'] * ANN):.3f}；纯抽样误差（方差 1/T）对应的年化标准差 "
              f"{np.sqrt(ANN / next(iter(r['targets'].values()))['T']):.3f}。", ""]
        for name, t in r["targets"].items():
            L += [f"**{name}**：年化夏普 {t['年化夏普']:.2f}（T = {t['T']} 天，偏度 {t['偏度']:.2f}，峰度 {t['峰度']:.1f}，"
                  f"族内排名第 {t['族内夏普排名']}）；相对 SPY 的年化信息比率 {t['相对 SPY 年化信息比率']:.2f}"
                  f"（偏度 {t['超额 偏度']:.2f}，峰度 {t['超额 峰度']:.1f}，族内排名第 {t['族内信息比率排名']}）。", "",
                  "| N · 方差来源 | 纯运气的最大夏普 SR0（年化） | DSR：真实夏普 > 0 的概率 | 相对 SPY：SR0 | 相对 SPY：DSR |",
                  "|---|---|---|---|---|"]
            for k, c in t["DSR"].items():
                a = f"{c['相对 SPY：SR0 年化']:.2f}" if "相对 SPY：SR0 年化" in c else "—"
                b = f"{c['相对 SPY：DSR']:.3f}" if "相对 SPY：DSR" in c else "—"
                L.append(f"| {k} | {c['SR0 年化']:.2f} | {c['DSR']:.3f} | {a} | {b} |")
            L.append("")
    ic = res["ic"]
    L += ["## 3. 核心信号周度 IC 的折算 p 值", "",
          f"核心信号（第 1 步 LightGBM，720 周）IC t = {ic['核心 t']:.2f}：单边 p = {ic['核心 单边 p（t 分布 df=719）']:.3f}"
          f"（双边 {ic['核心 双边 p']:.3f}）。检验族：开发期全样本、真实候选的 {ic['检验族大小']} 个 IC / IC 差 t 值"
          f"（第 1 步 8 个、第 4 步 12 个、第 5 步 17 个，不含安慰剂和切片，单边 H1：IC > 0，正态近似）；"
          f"其中 {ic['族内 p<0.05 的个数']} 个未折算时 p < 0.05，核心信号的 p 排第 {ic['核心在族内的 p 排名']}。"
          "第 4 步事件研究的 t（第 0 天反应，不可交易）检验的是另一个假设，没放进来。", "",
          "| 折算方法 | 族内 37 个检验 | 保守 N = 143（其余按 p = 1） |", "|---|---|---|"]
    a, b = ic[f"族内 {ic['检验族大小']} 个检验"], ic[f"保守 N={N_CONS}（其余按 p=1）"]
    for k in ("Bonferroni", "Holm", "BH（q 值）"):
        L.append(f"| {k} | {a[k]:.3f} | {b[k]:.3f} |")
    L += ["", "族内各检验（按 p 排序）：", "", "| 检验 | t | 单边 p | Holm | BH q |", "|---|---|---|---|---|"]
    for k, v in sorted(ic["族内各检验"].items(), key=lambda kv: kv[1]["p"]):
        L.append(f"| {k} | {v['t']:.2f} | {v['p']:.4f} | {v['Holm']:.3f} | {v['BH']:.3f} |")
    L += [""]
    for tag, s in res["spa"].items():
        L += [f"## 4. White's Reality Check / Hansen SPA（基准 SPY）· {UNI[tag]}", "",
              f"日超额收益（策略 − SPY），{s['区间']}，T = {s['T']}；平稳 bootstrap 2,000 次。原假设：没有一个策略的期望超额 > 0。", "",
              "| 对象 · 块长 | K | 表现最好的 | 其年化超额（算术） | RC p | SPA_l p | SPA_c p（推荐） | SPA_u p |",
              "|---|---|---|---|---|---|---|---|"]
        for k, v in s.items():
            if not isinstance(v, dict):
                continue
            L.append(f"| {k} | {v['K']} | `{v['best_name'].replace('|', ' / ')}` | "
                     f"{100 * v['best_ann_excess_mean']:+.1f}% | {v['rc']:.3f} | {v['spa_l']:.3f} | "
                     f"**{v['spa_c']:.3f}** | {v['spa_u']:.3f} |")
        L.append("")
    L += ["试验族的命名：`预测 / 调仓 / 仓位层`；调仓 w1 = 每周、w2 = 每两周、buf = 缓冲区；仓位层 none / vt12 / vt15。"
          "SPA 只覆盖能复现日收益的组合层试验（不含 HMM 择时、SPY 波动率目标、单独特征、事件研究），"
          "也就是比保守口径少，所以 SPA 的 p 值**偏乐观**。", ""]
    return "\n".join(L)


def main():
    res = {"dsr": {}, "spa": {}, "ic": ic_block(), "n_loose": N_LOOSE, "n_cons": N_CONS,
           "inventory": [dict(zip(("步骤", "类别", "宽松", "保守", "出处"), r)) for r in INVENTORY]}
    for tag in ("full", "pit"):
        daily = rt.load(tag)
        daily = daily.loc[daily.index >= pd.Timestamp("2011-01-11")]   # 和收尾开发期结果同一区间
        res["dsr"][tag] = dsr_block(daily)
        res["spa"][tag] = spa_block(daily, blocks=(5.0, 10.0, 20.0) if tag == "pit" else (10.0,))
    text = md(res)
    (config.RESULTS_DIR / f"{OUT}.md").write_text(text + "\n", encoding="utf-8")
    (config.RESULTS_DIR / f"{OUT}.json").write_text(report.dump(res), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
