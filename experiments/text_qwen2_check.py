"""qwen-v2 打分的自检（不看任何收益）：概率是否归一、模型是否按格式回答（valid_mass）、
分数分布是否还扎堆、各字段的标签分布、原文和匿名化两版的一致性。

    .venv/bin/python -m experiments.text_qwen2_check [--model Qwen/Qwen2.5-1.5B-Instruct]

输出 results/text_qwen2_check_<模型>.md 和 figures/text_qwen2_check_<模型>.png。
"""
from __future__ import annotations

import argparse
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from experiments.text_common import FIG_DIR, RES_DIR, find_version, scores  # noqa: E402
from text.store import duplicate_report, load_version  # noqa: E402
from text import score_llm2 as s2  # noqa: E402

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
Q = [0, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1]


def md(df: pd.DataFrame, index: bool = True) -> str:
    """不依赖 tabulate 的 markdown 表。"""
    d = df.reset_index() if index else df
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)  # noqa: E731
    rows = ["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)]
    rows += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in d.itertuples(index=False)]
    return "\n".join(rows)


def check(model: str) -> str:
    out = [f"# qwen-v2 自检：{model}\n"]
    data = {}
    for v in ("raw", "anon"):
        d = find_version(model, v, "qwen-v2")
        if d:
            rep = duplicate_report(load_version(d, dedupe=False))
            data[v] = scores(d)  # 按 accession 去重，留最早打分的一行
            out.append(f"- {v}：`{d}`，{len(data[v]):,} 份；重复 {rep['rows']} 行（涉及 {rep['accessions']} 份），"
                       f"其中结果不一致 {rep['inconsistent']} 份")
    if "raw" not in data:
        raise SystemExit(f"没有 {model} 的 qwen-v2 结果")
    for v, df in data.items():
        out.append(f"\n## {v}\n")
        sums = {f: df[[f"{f}_p{k}" for k in s2.SCALE]].astype(float).sum(axis=1) for f in s2.SCALE_FIELDS}
        for f, labels in s2.FIELDS:
            if f not in s2.SCALE_FIELDS:
                sums[f] = df[[f"{f}_p_{lab}" for lab in labels]].astype(float).sum(axis=1)
        dev = max(float((x - 1).abs().max()) for x in sums.values())
        n_ok = int(df["sentiment"].notna().sum())
        out.append(f"- 有分数的份数：{n_ok}/{len(df)}（受约束解码，不存在解析失败）")
        out.append(f"- 各字段概率和与 1 的最大偏差：{dev:.2e}")
        vm = df["valid_mass"]
        out.append(f"- valid_mass（整张词表上分给允许标签的概率，取各字段最小值）：中位数 {vm.median():.3f}，"
                   f"5% 分位 {vm.quantile(0.05):.3f}，最小 {vm.min():.3f}")
        cols = ["tone_score", "outlook_score", "tone_entropy", "outlook_entropy", "revenue_score",
                "profit_score", "expectations_score", "guidance_score", "one_off_p_yes"]
        qt = df[cols].quantile(Q).T
        qt.columns = [f"{int(100 * q)}%" for q in Q]
        qt.insert(0, "不同取值个数", [df[c].round(3).nunique() for c in cols])
        out.append("\n分位数：\n")
        out.append(md(qt))
        lab = {f: df[f].value_counts().to_dict() for f, _ in s2.FIELDS}
        out.append("\n概率最大的标签：\n")
        for f, cnt in lab.items():
            out.append(f"- {f}：" + "，".join(f"{k} {v}" for k, v in cnt.items()))
    if "anon" in data:
        m = data["raw"].merge(data["anon"], on="accession", suffixes=("_raw", "_anon"))
        out.append(f"\n## 原文 vs 匿名化（{len(m)} 份）\n")
        rows = []
        for c in ("tone_score", "outlook_score", "revenue_score", "profit_score",
                  "expectations_score", "guidance_score"):
            a, b = m[f"{c}_raw"], m[f"{c}_anon"]
            rows.append({"字段": c, "相关系数": a.corr(b), "平均差 (raw−anon)": (a - b).mean(),
                         "平均绝对差": (a - b).abs().mean()})
        for f in ("guidance", "expectations", "tone"):
            rows.append({"字段": f + "（标签一致率）", "相关系数": (m[f + "_raw"] == m[f + "_anon"]).mean()})
        out.append(md(pd.DataFrame(rows), index=False))

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    df = data["raw"]
    ax[0].hist(df["tone_score"], bins=40, range=(-1, 1), color="#3b6ea8")
    ax[0].set_title("tone_score（7 档期望值缩放到 [−1, 1]）")
    ax[1].hist(df["outlook_score"], bins=40, range=(-1, 1), color="#5a9e6f")
    ax[1].set_title("outlook_score")
    ax[2].hist(df["tone_entropy"], bins=30, range=(0, 1), color="#a8743b")
    ax[2].set_title("tone 归一化熵（不确定度）")
    for a in ax:
        a.set_ylabel("份数")
    fig.suptitle(f"qwen-v2，{model}，原文，{len(df)} 份")
    fig.tight_layout()
    slug = re.sub(r"[^A-Za-z0-9.]+", "_", model)
    png = FIG_DIR / f"text_qwen2_check_{slug}.png"
    fig.savefig(png, dpi=120)
    out.append(f"\n直方图：`{png.relative_to(FIG_DIR.parent)}`")
    text = "\n".join(out) + "\n"
    (RES_DIR / f"text_qwen2_check_{slug}.md").write_text(text)
    return text


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    print(check(ap.parse_args(argv).model))


if __name__ == "__main__":
    main()
