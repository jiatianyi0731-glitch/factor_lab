"""S5: weekly rank IC of the three models on the default walk-forward splits."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import config
from experiments.common import (IC_PCT, LABELS, MODEL_ORDER, PRED_DIR, dataset, fmt_table, ic_row,
                                predictions, save, weekly_ic)


def main():
    ds = dataset()
    rows, ics = {}, {}
    for m in MODEL_ORDER:
        p = predictions(m, verbose=False)
        ics[m] = weekly_ic(p, ds)
        rows[LABELS[m]] = ic_row(ics[m])
    tab = pd.DataFrame(rows).T
    tab.index.name = "模型"
    folds = pd.read_csv(PRED_DIR / f"ridge_ty{config.TRAIN_YEARS}_folds.csv")
    lfolds = pd.read_csv(PRED_DIR / f"lgbm_ty{config.TRAIN_YEARS}_folds.csv")
    first, last = ics["momentum"].index.min().date(), ics["momentum"].index.max().date()
    text = "\n".join([
        f"## S5 周度 IC（walk-forward 测试期 {first} 至 {last}，{len(folds)} 个测试期）", "",
        fmt_table(tab, pct_cols=IC_PCT), "",
        f"- 岭回归每期选出的 alpha：{folds['alpha'].value_counts().sort_index().to_dict()}",
        f"- LightGBM 早停轮数：中位数 {lfolds['best_iteration'].median():.0f}，"
        f"范围 {lfolds['best_iteration'].min()}–{lfolds['best_iteration'].max()}",
    ])
    # IC by calendar year
    by_year = pd.DataFrame({LABELS[m]: ics[m].groupby(ics[m].index.year).mean() for m in MODEL_ORDER})
    by_year.index.name = "年份"
    text += "\n\n各年 IC 均值：\n\n" + fmt_table(by_year)
    save("s5_ic", text, {m: ic_row(ics[m]) for m in MODEL_ORDER})

    fig, ax = plt.subplots(figsize=(9, 4))
    for m in MODEL_ORDER:
        ics[m].cumsum().plot(ax=ax, label=m)
    ax.set_title("Cumulative weekly rank IC (out-of-sample)")
    ax.axhline(0, color="k", lw=0.5)
    ax.legend()
    fig.tight_layout()
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / "s5_cumulative_ic.png", dpi=120)
    plt.close(fig)
    return ics


if __name__ == "__main__":
    main()
