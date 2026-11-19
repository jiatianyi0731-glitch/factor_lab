"""T5：事件研究（开发期，2015-01 至保留集开始前）。

    .venv/bin/python -m experiments.text_t5_event_study

对每个已有的打分版本（FinBERT，以及 Qwen 的 raw / anon），分业绩公告（Item 2.02）
和其他 8-K，报告按情绪分 5 组的第 0 天、入场前累计和 CAR[1,5]；大模型（和 FinBERT）
都按训练数据截止日期（保守上限 cutoff_max）前后分开。画第 0 天反应和累计路径图。
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from data.loader import load_panel  # noqa: E402
from experiments.common import fmt_table, save  # noqa: E402
from experiments.text_common import (FIG_DIR, cutoff_label, dev_only, filings, find_version,  # noqa: E402
                                     llm_versions, scores)
from text import config as tcfg  # noqa: E402
from text.event_study import event_returns, path_by_group, quintile_table  # noqa: E402
from text.features import event_table  # noqa: E402

COLS = ("day0", "pre_entry", "car_1_5")
NAMES = {"day0": "第 0 天", "pre_entry": "入场前累计", "car_1_5": "CAR[1,5]", "n": "公告数",
         "score_mean": "平均分"}


def table_md(tab: pd.DataFrame) -> str:
    t = tab.rename(columns=NAMES).copy()
    for c in ("第 0 天", "入场前累计", "CAR[1,5]"):
        t[c] = [("" if pd.isna(v) else (f"{v:.2f}" if str(i).startswith("t ") else f"{100 * v:.2f}%"))
                for i, v in zip(t.index, t[c])]
    t["公告数"] = t["公告数"].map(lambda v: "" if pd.isna(v) else f"{int(v):,}")
    t["平均分"] = t["平均分"].map(lambda v: "" if pd.isna(v) else f"{v:.3f}")
    t.index.name = "组"
    return fmt_table(t)


def study(ev_all: pd.DataFrame, model: str, label: str, figs: list) -> tuple[list[str], dict]:
    lines, data = [f"### {label}", ""], {}
    ev_all = ev_all.copy()
    ev_all["期间"] = cutoff_label(ev_all["available_date"], model)
    for kind, sub in (("业绩公告（Item 2.02）", ev_all[ev_all["is_earnings"]]),
                      ("其他 8-K", ev_all[~ev_all["is_earnings"]])):
        for period in ("全部", "截止前", "截止后"):
            s = sub if period == "全部" else sub[sub["期间"] == period]
            s = s.dropna(subset=["car_1_5"])
            if len(s) < 50:
                if period == "全部":
                    lines += [f"**{kind}**：公告太少（{len(s)}），跳过", ""]
                continue
            tab = quintile_table(s)
            span = f"{s['available_date'].min().date()} 至 {s['available_date'].max().date()}"
            lines += [f"**{kind} · {period}**（{span}，{len(s):,} 份）", "", table_md(tab), ""]
            data[f"{kind}|{period}"] = tab.astype(float).round(6).to_dict()
            if period == "全部":
                figs.append((f"{label} · {kind}", tab, path_by_group(s)))
    return lines, data


def plot(figs, name):
    if not figs:
        return
    n = len(figs)
    fig, axes = plt.subplots(n, 2, figsize=(11, 3.2 * n), squeeze=False)
    for (title, tab, path), (a0, a1) in zip(figs, axes):
        q = tab.loc[[i for i in tab.index if i.startswith("Q") and "−" not in i]]
        x = range(len(q))
        a0.bar([i - 0.2 for i in x], 100 * q["day0"], 0.4, label="第 0 天（不可交易）", color="#c0504d")
        a0.bar([i + 0.2 for i in x], 100 * q["car_1_5"], 0.4, label="CAR[1,5]（可交易）", color="#4f81bd")
        a0.set_xticks(list(x), q.index)
        a0.axhline(0, color="k", lw=0.6)
        a0.set_ylabel("平均超额收益 (%)")
        a0.set_title(title, fontsize=9)
        a0.legend(fontsize=7)
        for g, row in path.iterrows():
            a1.plot(path.columns, 100 * row.values, label=f"Q{g}")
        a1.axvline(0, color="k", lw=0.6, ls=":")
        a1.axhline(0, color="k", lw=0.6)
        a1.set_xlabel("相对反应日的交易日")
        a1.set_ylabel("累计超额收益 (%)")
        a1.legend(fontsize=7, ncol=5)
    fig.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", dpi=120)
    plt.close(fig)


def main():
    plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "PingFang SC", "Heiti SC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    panel = load_panel()  # 开发期价格，保留集读不到
    f = filings()
    versions = []
    fb = find_version(tcfg.FINBERT_MODEL)
    if fb:
        versions.append((tcfg.FINBERT_MODEL, fb, f"FinBERT（{fb}）"))
    for m, raw, anon in llm_versions():
        versions.append((m, raw, f"{m} 原文（{raw}）"))
        if anon:
            versions.append((m, anon, f"{m} 匿名化（{anon}）"))
    lines = ["# T5 事件研究（开发期 2015-01 至 2024-10）", "",
             "第 0 天 = 反应日（第一个收盘晚于接收时间的交易日）的超额收益，不可交易；入场前累计 = 反应日前一天收盘到可用日收盘；"
             "CAR[1,5] = 可用日收盘买入、持有 5 个交易日的超额收益（个股 − SPY）。分组按全样本分位数；"
             "t (按周聚类) 先把同一周的公告在组内平均，再对每周的 Q5−Q1 做 t 检验。"
             "「截止前/后」按模型训练数据截止日期的保守上限（text/config.py 的 cutoff_max）。", ""]
    data, figs = {}, []
    for model, ver, label in versions:
        ev = dev_only(event_table(scores(ver), f)).drop_duplicates("accession")
        ev = event_returns(ev, panel.adj_close, panel.spy["adj_close"])
        l, d = study(ev, model, label, figs)
        lines += l
        data[label] = d
    if not versions:
        lines.append("还没有打分结果。")
    plot(figs, "text_t5_event_study")
    lines.append("图：experiments/figures/text_t5_event_study.png（左：各组第 0 天与 CAR[1,5]；右：围绕反应日的累计超额收益）")
    save("text_t5_event_study", "\n".join(lines), data)


if __name__ == "__main__":
    main()
