"""S1-S3 sanity checks: data size, feature coverage/correlations, label statistics."""
from __future__ import annotations

import numpy as np
import pandas as pd

import config
from experiments.common import dataset, fmt_table, save
from features import FEATURE_NAMES, raw_features


def main():
    ds = dataset()
    panel, mask, X, y = ds.panel, ds.mask, ds.X, ds.y
    long = pd.read_parquet(config.PRICES_PATH)
    lines = ["## S1–S3 数据检查（开发期，日期 < HOLDOUT_START）", ""]
    lines.append(f"- 缓存总行数 {len(long):,}，股票 {long['ticker'].nunique() - 1} 只 + SPY，"
                 f"{long['date'].min().date()} 至 {long['date'].max().date()}")
    n_univ = mask.sum(axis=1)
    lines.append(f"- 开发期交易日 {len(panel.dates):,}；股票池每日股票数 {int(n_univ.min())}–{int(n_univ.max())}"
                 f"（2005 年初 {int(n_univ.iloc[0])}，开发期末 {int(n_univ.iloc[-1])}）；股票池行数 {int(mask.values.sum()):,}")

    after = X.index.get_level_values("date") >= ds.model_dates[0]
    miss = X[after].isna().mean().rename("缺失比例").to_frame()
    lines += ["", f"特征缺失比例（第 {config.FEATURE_WARMUP_DAYS} 个交易日之后，股票池内）：", "",
              fmt_table(miss, pct_cols=("缺失比例",))]

    # cross-sectional correlations (Spearman per date, averaged over week-ends)
    raw = raw_features(panel)
    def cs_corr(a, b):
        wa, wb = raw[a].where(mask).loc[ds.week_ends], raw[b].where(mask).loc[ds.week_ends]
        wa, wb = wa.rank(axis=1), wb.rank(axis=1)
        return wa.T.corrwith(wb.T).dropna().mean()
    pairs = [("vol_20", "vol_60"), ("mom_12_1", "ret_1w"), ("ret_1m", "ret_3m"), ("mom_12_1", "dist_52w_high")]
    corr = pd.DataFrame({"平均横截面秩相关": [cs_corr(a, b) for a, b in pairs]},
                        index=pd.Index([f"{a} vs {b}" for a, b in pairs], name="特征对"))
    lines += ["", fmt_table(corr)]

    lab = y.dropna()
    daily_mean = lab.groupby(level="date").mean()
    daily_std = lab.groupby(level="date").std()
    yearly = daily_std.groupby(daily_std.index.year).mean()
    lines += ["", f"- 标签每日均值的最大绝对值：{daily_mean.abs().max():.2e}（应为 0）",
              f"- 标签横截面标准差：全期中位数 {daily_std.median():.2%}；2008 年均值 {yearly.loc[2008]:.2%}；"
              f"2020 年 3 月均值 {daily_std.loc['2020-03'].mean():.2%}；2017 年均值 {yearly.loc[2017]:.2%}",
              f"- 最后 {config.HORIZON} 个交易日的标签全部为缺失：{bool(y[y.index.get_level_values('date') >= panel.dates[-config.HORIZON]].isna().all())}"]
    text = "\n".join(lines)
    save("s1_s3_data_checks", text, {
        "rows": len(long), "missing": miss["缺失比例"].to_dict(), "corr": corr.iloc[:, 0].to_dict(),
        "label_std_median": daily_std.median(), "label_std_2008": yearly.loc[2008],
        "label_std_2020_03": daily_std.loc["2020-03"].mean()})


if __name__ == "__main__":
    main()
