"""行情缓存的「清单」：记录项目当初用的 yfinance 数据长什么样，方便别人核对自己下载的数据。

yfinance 的数据会变：Yahoo 会改代码、删掉旧股票的历史、修正复权价。新 clone 下载到的数据
和项目当初（2026-11-18）用的不会完全一样，结果也会有小差别。仓库不提交行情本身（第三方数据），
只提交这份清单：每只股票到 2026-11-18 为止的起止日期、行数，以及复权收盘价算出的总对数收益和对数收益绝对值之和（用来发现个别天的收益被修改）。

    python -m data.manifest --write   # 从当前缓存生成 data/prices_manifest.csv（维护者用）
    python -m data.manifest           # 把当前缓存和清单比较，列出不一致的股票
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import config

MANIFEST_PATH = config.DATA_DIR / "prices_manifest.csv"
CUTOFF = pd.Timestamp(config.WIKI_SNAPSHOT_DATE)  # 项目数据的截止日


def build(prices: pd.DataFrame) -> pd.DataFrame:
    p = prices[prices["date"] <= CUTOFF].sort_values(["ticker", "date"])
    rows = []
    for t, g in p.groupby("ticker"):
        # 记总的对数收益而不是价格：之后每次分红都会把整段复权价按比例重新缩放，收益不受影响
        lr = np.log(g["adj_close"]).diff()
        rows.append({"ticker": t, "first": g["date"].min().date(), "last": g["date"].max().date(),
                     "rows": len(g), "total_log_return": round(float(lr.sum()), 6),
                     "abs_log_return_sum": round(float(lr.abs().sum()), 6)})
    return pd.DataFrame(rows)


def compare(mine: pd.DataFrame, ref: pd.DataFrame) -> pd.DataFrame:
    j = ref.merge(mine, on="ticker", how="outer", suffixes=("_ref", "_mine"), indicator=True)
    j["status"] = "same"
    j.loc[j["_merge"] == "left_only", "status"] = "missing in your download"
    j.loc[j["_merge"] == "right_only", "status"] = "extra in your download"
    both = j["_merge"] == "both"
    diff_rows = both & ((j["rows_ref"] != j["rows_mine"]) | (j["first_ref"].astype(str) != j["first_mine"].astype(str)))
    j.loc[diff_rows, "status"] = "different date coverage"
    tol = 1e-3  # 浮点和舍入误差以内算相同
    diff_px = both & ~diff_rows & (((j["total_log_return_ref"] - j["total_log_return_mine"]).abs() > tol)
                                   | ((j["abs_log_return_sum_ref"] - j["abs_log_return_sum_mine"]).abs() > tol))
    j.loc[diff_px, "status"] = "same dates, some daily returns differ"
    return j.drop(columns="_merge")


def main(write: bool = False) -> None:
    from data.loader import load_prices  # noqa: F401  (只为确认缓存存在时给出清楚的报错)
    prices = pd.read_parquet(config.PRICES_PATH, columns=["date", "ticker", "adj_close"])
    prices["date"] = pd.to_datetime(prices["date"])
    m = build(prices)
    if write:
        m.to_csv(MANIFEST_PATH, index=False)
        print(f"wrote {len(m)} tickers -> {MANIFEST_PATH}")
        return
    ref = pd.read_csv(MANIFEST_PATH)
    m["first"] = m["first"].astype(str)
    c = compare(m, ref)
    print(c["status"].value_counts().to_string())
    bad = c[c["status"] != "same"]
    if len(bad):
        print("\n不一致的股票（只有日期覆盖不同或缺失的会明显影响结果；收益只有个别天不同的影响很小）：")
        print(bad[["ticker", "status", "first_ref", "first_mine", "rows_ref", "rows_mine"]]
              .sort_values("status").to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    main(ap.parse_args().write)
