"""T4：「模型知道未来」——截止日期前后分开 + 匿名化前后的分数对比（开发期）。

    .venv/bin/python -m experiments.text_t4_lookahead

对每个同时有 raw 和 anon 版本的模型（Qwen，以及作对照的 FinBERT），在同一批公告上比较：
分数相关系数、平均差、平均绝对差、业绩指引 / 事件类型一致率，以及「分数 vs 第 0 天和
CAR[1,5] 超额收益」的秩相关在匿名化前后的变化——按截止日期前后分开。

判断逻辑：如果模型靠记忆认出公司和结果，那么在**截止日期之前**，原文分数与真实
市场反应的相关性应该明显高于匿名化分数，而截止日期之后这个差距应该消失。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data.loader import load_panel
from experiments.common import fmt_table, save
from experiments.text_common import cutoff_label, dev_only, filings, find_version, scores
from text import config as tcfg
from text.event_study import event_returns
from text.features import event_table
from text.store import list_versions


def pairs() -> list[tuple[str, str, str]]:
    v = list_versions()
    out = []
    if v.empty:
        return out
    for m in v["model"].unique():
        raw, anon = find_version(m, "raw"), find_version(m, "anon")
        if raw and anon:
            out.append((m, raw, anon))
    return out


def compare(model: str, raw: str, anon: str, f: pd.DataFrame, panel) -> tuple[pd.DataFrame, dict]:
    a = scores(raw)
    b = scores(anon)
    sc = "sentiment" if "sentiment" in a.columns else "score"
    m = a[["accession", sc] + [c for c in ("guidance", "event_type") if c in a]].merge(
        b[["accession", sc] + [c for c in ("guidance", "event_type") if c in b]],
        on="accession", suffixes=("_raw", "_anon"))
    ev = dev_only(event_table(m.rename(columns={f"{sc}_raw": "score"}), f)).drop_duplicates("accession")
    ev = event_returns(ev, panel.adj_close, panel.spy["adj_close"])
    ev = ev.merge(m.drop(columns=[f"{sc}_raw"]), on="accession")
    ev["期间"] = cutoff_label(ev["available_date"], model)
    rows = []
    for period in ("全部", "截止前", "截止后"):
        s = ev if period == "全部" else ev[ev["期间"] == period]
        if len(s) < 5:
            continue
        x, y = s["score"], s[f"{sc}_anon"]
        row = {"期间": period, "公告数": len(s),
               "原文均值": x.mean(), "匿名均值": y.mean(),
               "相关系数": x.corr(y), "平均差(原文−匿名)": (x - y).mean(), "平均绝对差": (x - y).abs().mean()}
        if "guidance_raw" in s:
            row["指引一致率"] = (s["guidance_raw"] == s["guidance_anon"]).mean()
            row["事件类型一致率"] = (s["event_type_raw"] == s["event_type_anon"]).mean()
        for ret in ("day0", "car_1_5"):
            ok = s[ret].notna()
            row[f"原文 vs {ret} 秩相关"] = x[ok].corr(s.loc[ok, ret], method="spearman")
            row[f"匿名 vs {ret} 秩相关"] = y[ok].corr(s.loc[ok, ret], method="spearman")
        rows.append(row)
    return pd.DataFrame(rows).set_index("期间"), {"n": len(ev)}


def main():
    f = filings()
    panel = load_panel()
    lines = ["# T4 截止日期与匿名化（开发期）", "",
             "模型训练数据截止日期（text/config.py `MODEL_CUTOFFS`；「截止前/后」按保守上限 cutoff_max 划分）：", "",
             "| 模型 | 估计截止 | 保守上限 | 依据 |", "|---|---|---|---|"]
    for m, c in tcfg.MODEL_CUTOFFS.items():
        lines.append(f"| {m} | {c['cutoff'].date()} | {c['cutoff_max'].date()} | {c['source']} |")
    lines.append("")
    data = {}
    for model, raw, anon in pairs():
        tab, info = compare(model, raw, anon, f, panel)
        lines += [f"## {model}", "", f"原文 `{raw}` vs 匿名 `{anon}`，共同公告 {info['n']:,} 份。", "",
                  fmt_table(tab.T.rename_axis("指标"), digits=3), ""]
        data[model] = tab.round(6).to_dict()
    if not data:
        lines.append("还没有同时有原文和匿名化打分的模型。")
    save("text_t4_lookahead", "\n".join(lines), data)


if __name__ == "__main__":
    main()
