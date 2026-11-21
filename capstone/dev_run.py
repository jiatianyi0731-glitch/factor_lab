"""阶段 A：在开发期（28 个 walk-forward 测试期，2011-01 至 2024-10）完整跑一遍主策略和变体。

    .venv/bin/python -m capstone.dev_run

只读开发期数据（``load_bundle("dev")``），保留集是锁着的。输出：
``experiments/results/capstone_dev.md`` / ``.json``，``experiments/figures/capstone_dev_equity.png``。
这些数字是 walk-forward 的样本外结果，写进预先登记，作为和保留集对比的「开发期表现」。
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

import config  # noqa: E402
from capstone import report, secondary, spec  # noqa: E402
from capstone.data import holdout_unlocked, load_bundle  # noqa: E402
from capstone.engine import evaluate_period, predictions  # noqa: E402
from metrics import equity_curve  # noqa: E402

OUT = "capstone_dev"


def check_against_earlier_steps(bundle) -> list[str]:
    """同一套代码重算的预测应该和第 1、4 步缓存的逐位相同（都用固定种子、deterministic）。"""
    lines = []
    for feats, tag in (("price", "lgbm_ty5"), ("price+qwen_raw", f"text_lgbm_sent__{spec.QWEN_RAW}")):
        path = config.RESULTS_DIR / "preds" / f"{tag}.parquet"
        if not path.exists():
            continue
        ref = pd.read_parquet(path)["pred"]
        p = predictions(bundle, "lgbm", feats)
        diff = float((p - ref.reindex(p.index)).abs().max())
        lines.append(f"- `{feats}` 的预测和 `{tag}` 的最大差 = {diff:.1e}（{len(p):,} 行）")
    return lines


def plot(out: dict, path) -> None:
    d = out["daily"]["full"]
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    names = {"main": "main: LGBM biweekly + vol target 15%", "v1_step1_weekly": "v1: step-1 weekly",
             "v2_no_voltarget": "v2: biweekly, no vol target", "v3_plus_qwen": "v3: main + Qwen",
             "SPY": "SPY", "SPY_VT": "SPY + vol target 15%"}
    for col, lab in names.items():
        if col in d:
            equity_curve(d[col]).plot(ax=axes[0], lw=1.6 if col == "main" else 0.9, label=lab, logy=True)
    axes[0].set_title("Dev period (walk-forward out-of-sample, net of 10bp), log scale")
    axes[0].legend(fontsize=8)
    p = out["daily"]["pit"]
    for col, lab in names.items():
        if col in p:
            equity_curve(p[col]).plot(ax=axes[1], lw=1.6 if col == "main" else 0.9, label=lab, logy=True)
    axes[1].set_title("Same, only stocks already in the index (survivorship diagnostic)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    assert not holdout_unlocked()
    b = load_bundle("dev")
    checks = check_against_earlier_steps(b)
    out = evaluate_period(b, universes=(None, "pit"), subperiods=config.SUBPERIODS)
    t4 = secondary.t4_event_study(b)
    vol = secondary.spy_vol_eval(b)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig = config.FIGURES_DIR / f"{OUT}_equity.png"
    plot(out, fig)
    lines = ["# 收尾 · 开发期结果（walk-forward 样本外，保留集没碰）", "",
             f"设定哈希 `{spec.spec_hash()}`（`capstone/spec.py`）。28 个测试期 "
             f"{b.splits[0][1][0].date()} 至 {b.splits[-1][1][-1].date()}。", "",
             "和前面步骤的缓存核对：", ""] + checks + [""]
    lines += report.strategy_section(out, "主策略和变体")
    lines += report.t4_section(t4, "次要分析对照：Qwen 原文 vs 匿名化事件研究（开发期全部业绩公告）")
    lines += report.vol_section(vol, "次要分析对照：SPY 波动率预测（开发期，应与第 2 步 V4 相同）")
    lines += [f"净值图：`experiments/figures/{fig.name}`"]
    text = "\n".join(lines)
    (config.RESULTS_DIR / f"{OUT}.md").write_text(text + "\n", encoding="utf-8")
    (config.RESULTS_DIR / f"{OUT}.json").write_text(
        report.dump({"spec_hash": spec.spec_hash(), "spec": spec.spec_dict(), **report.to_json(out),
                     "t4": t4, "spy_vol": vol}), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
