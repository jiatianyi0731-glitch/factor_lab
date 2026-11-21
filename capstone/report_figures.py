"""REPORT.md 用的汇总图。只读已经写好的结果文件（capstone_dev.json、capstone_holdout.json），不重新计算。

    .venv/bin/python -m capstone.report_figures

输出 ``experiments/figures/report_summary.png``：开发期 / 保留集 × 完整股票池 / 只用已入指数的股票，
主策略、变体 2（不加波动率目标）、SPY、SPY + 波动率目标 的夏普和最大回撤。
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import config  # noqa: E402
from capstone import spec  # noqa: E402

# 参考调色板的前 4 个分类色（已用 dataviz 的 validate_palette.js 校验）
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
SURFACE, INK, MUTED = "#fcfcfb", "#0b0b0b", "#52514e"
ENTITIES = [(spec.MAIN.label, "Main (biweekly + vol target 15%)"),
            (spec.VARIANTS[1].label, "Variant 2 (biweekly, no vol target)"),
            ("SPY 买入持有", "SPY buy & hold"),
            ("SPY + 波动率目标 15%（EWMA）", "SPY + vol target 15%")]
GROUPS = [("dev", "full", "Dev 2011-24\nfull universe"), ("dev", "pit", "Dev 2011-24\nalready in index"),
          ("holdout", "full", "Hold-out 2024-26\nfull universe"), ("holdout", "pit", "Hold-out 2024-26\nalready in index")]


def main():
    res = {p: json.loads((config.RESULTS_DIR / f"capstone_{p}.json").read_text(encoding="utf-8"))
           for p in ("dev", "holdout")}
    fig, axes = plt.subplots(2, 1, figsize=(10, 7.5), facecolor=SURFACE)
    width = 0.2
    x = np.arange(len(GROUPS))
    for ax, metric, title, fmt in ((axes[0], "夏普", "Sharpe ratio (net of 10bp)", "{:.2f}"),
                                   (axes[1], "最大回撤", "Maximum drawdown", "{:.0%}")):
        ax.set_facecolor(SURFACE)
        for i, (key, name) in enumerate(ENTITIES):
            vals = [res[p]["table"][u][key][metric] for p, u, _ in GROUPS]
            bars = ax.bar(x + (i - 1.5) * width, vals, width - 0.03, color=COLORS[i], label=name,
                          edgecolor=SURFACE, linewidth=1)
            for b, v in zip(bars, vals):
                y = b.get_height()
                ax.annotate(fmt.format(v), (b.get_x() + b.get_width() / 2, y),
                            xytext=(0, 3 if y >= 0 else -11), textcoords="offset points",
                            ha="center", fontsize=7.5, color=INK)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_xticks(x, [g[2] for g in GROUPS], fontsize=9, color=INK)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        ax.tick_params(axis="y", colors=MUTED, labelsize=8)
        ax.grid(axis="y", color="#e5e4df", lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(MUTED)
    axes[1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    axes[0].legend(fontsize=8, ncol=2, frameon=False, loc="upper left")
    fig.suptitle("Pre-registered strategy vs SPY: dev period and the single hold-out run", x=0.01, ha="left",
                 fontsize=12, color=INK)
    fig.tight_layout()
    out = config.FIGURES_DIR / "report_summary.png"
    fig.savefig(out, dpi=130, facecolor=SURFACE)
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
