"""模拟盘自己的行情缓存 ``paper/cache/prices.parquet``（不在 git 里，也**不碰** ``data/cache/``）。

* 下载用 ``data.download.download_prices``（yfinance，和第 1 步同一个函数、同样的字段）。
* 每次按股票整段替换：新下载到的股票，用新数据替换这只股票的全部旧数据（复权价每次都会按最新的分红
  重新复权，同一只股票内部要用同一次下载的数据）；这次没下载到的股票（比如已经退市），保留旧数据，
  这样退市的持仓可以按最后可得的价格结算。
* 只保留 ``last``（最近一个已收盘的交易日）及以前的行，盘中下载到的当天不完整的数据会被丢掉。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from data.loader import FIELDS, Panel, to_panel


class PriceFetchError(RuntimeError):
    """行情下载失败（多半是网络不通）。"""


def yf_fetch(tickers: list[str], start: str) -> pd.DataFrame:
    from data.download import download_prices
    try:
        df = download_prices(sorted(set(tickers)), start=start)
    except Exception as e:   # yfinance 一只都没下载到时，download_prices 会在拼表时出 KeyError
        raise PriceFetchError(f"yfinance 行情下载失败（{type(e).__name__}: {e}），多半是网络不通") from e
    if df.empty:
        raise PriceFetchError("yfinance 没有返回任何数据，多半是网络不通")
    return df


class PriceCache:
    def __init__(self, root):
        self.path = Path(root) / "cache" / "prices.parquet"

    def load(self) -> pd.DataFrame:
        if not self.path.exists():
            return pd.DataFrame(columns=["date", "ticker", *FIELDS])
        df = pd.read_parquet(self.path)
        df["date"] = pd.to_datetime(df["date"])
        return df

    def update(self, tickers, start, last, fetch) -> tuple[pd.DataFrame, dict]:
        """下载 ``tickers``（从 ``start`` 起），合并进缓存，返回 (全部数据, 说明)。"""
        old = self.load()
        new = fetch(sorted(set(tickers)), str(pd.Timestamp(start).date()))
        new = new.copy()
        new["date"] = pd.to_datetime(new["date"]).dt.tz_localize(None).dt.normalize()
        new = new[new["date"] <= pd.Timestamp(last)]
        # 数据源偶尔只返回一小段历史（比如只有最近 1 天）：新数据比缓存里的明显短，就不替换，算作没下载到
        truncated = []
        if len(old) and len(new):
            o_first = old.groupby("ticker")["date"].min()
            n_first = new.groupby("ticker")["date"].min()
            floor = pd.Timestamp(start) + pd.Timedelta(days=10)
            for t, nf in n_first.items():
                if t in o_first.index and nf > max(o_first[t], pd.Timestamp(start)) + pd.Timedelta(days=10) \
                        and nf > floor:
                    truncated.append(t)
            new = new[~new["ticker"].isin(truncated)]
        got = set(new["ticker"])
        keep_old = old[~old["ticker"].isin(got)]
        df = pd.concat([keep_old, new[["date", "ticker", *FIELDS]]], ignore_index=True)
        df = df[df["date"] <= pd.Timestamp(last)]
        df = df.drop_duplicates(["date", "ticker"], keep="last").sort_values(["date", "ticker"])
        df = df.reset_index(drop=True)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp.parquet")
        df.to_parquet(tmp, index=False)
        tmp.replace(self.path)
        missing = sorted(set(tickers) - got)
        return df, {"requested": len(set(tickers)), "downloaded": len(got), "missing": missing,
                    "truncated": sorted(truncated),
                    "kept_from_cache": sorted(set(missing) & set(old["ticker"]))}


@dataclass
class Market:
    """一次运行用到的全部价格（截至 ``last``）。"""

    panel: Panel            # 和第 1 步相同的清洗（SPY 日历、最多向前填 5 天），用于特征、标签、篮子波动率
    close: pd.DataFrame     # 复权收盘价，无限向前填（停牌 / 退市按最后价格结算），用于净值
    open: pd.DataFrame      # 复权开盘价 = open × adj_close / close；缺失时 = 前一天复权收盘（隔夜收益记 0）
    spy_close: pd.Series
    spy_open: pd.Series

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.panel.dates

    def asof(self, d) -> Panel:
        """只含 d 及以前的面板（调仓日生成持仓时只能用这个）。"""
        return self.panel.truncate(pd.Timestamp(d) + pd.Timedelta(days=1))


def build_market(long: pd.DataFrame, last) -> Market:
    long = long[pd.to_datetime(long["date"]) <= pd.Timestamp(last)].copy()
    panel = to_panel(long)
    cal = panel.dates
    raw = {f: long.pivot(index="date", columns="ticker", values=f).reindex(cal).astype(float)
           for f in ("open", "close", "adj_close")}
    factor = raw["adj_close"] / raw["close"]
    adj_open = raw["open"] * factor
    close_ff = raw["adj_close"].ffill()
    prev = close_ff.shift(1)
    adj_open = adj_open.where(np.isfinite(adj_open) & (adj_open > 0), prev)
    spy_c, spy_o = close_ff.pop("SPY"), adj_open.pop("SPY")
    return Market(panel, close_ff, adj_open, spy_c, spy_o)
