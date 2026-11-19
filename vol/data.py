"""数据辅助：对数收益、个股停牌/填充日识别、VIX 缓存。

VIX 只下载一次（``python -m vol.data --download-vix``），写到 ``data/cache/vix.parquet``；
之后只通过 :func:`load_vix` 读取，默认和 ``load_panel()`` 一样截掉保留集。
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

import config
from vol import settings as S


def log_returns(prices: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """日对数收益 log(P_t / P_{t-1})；第 t 行只用到 t 和 t-1 的价格。"""
    return np.log(prices).diff()


def filled_mask(panel) -> pd.DataFrame:
    """date x ticker：True 表示这一天的个股数据是 loader 向前填充出来的（不是真实成交）。

    loader 对缺失日最多向前填充 5 天，填出来的行所有字段都和前一天完全相同；
    真实交易日成交量与前一天完全相同的情况几乎不存在，所以用
    「收盘价和成交量都等于前一天」来识别。只看第 t 天及以前的数据。
    """
    same_close = panel.close.eq(panel.close.shift(1))
    same_vol = panel.volume.eq(panel.volume.shift(1))
    return (same_close & same_vol).fillna(False)


# ----------------------------------------------------------------------------
# VIX
# ----------------------------------------------------------------------------
def download_vix(path=S.VIX_PATH, start: str = config.START_DATE) -> pd.DataFrame:
    """从 yfinance 下载 ^VIX 日线收盘价（一次性，需要联网），存成 (date, close) 长表。"""
    import yfinance as yf

    raw = yf.download(S.VIX_TICKER, start=start, auto_adjust=False, actions=False, progress=False)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    df = raw[["Close"]].rename(columns={"Close": "close"}).rename_axis("date").reset_index()
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
    df = df.dropna()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df


def load_vix(calendar: pd.DatetimeIndex | None = None, include_holdout: bool = False,
             path=S.VIX_PATH) -> pd.Series:
    """VIX 收盘价（百分点，例如 18.5），默认只给 ``HOLDOUT_START`` 之前的数据。

    传入 ``calendar``（通常是 ``panel.dates``）时，对齐到该交易日历，缺失最多向前填充 5 天。
    """
    if not path.exists():
        raise FileNotFoundError(f"{path} 不存在：先运行 python -m vol.data --download-vix")
    df = pd.read_parquet(path)
    s = df.set_index(pd.to_datetime(df["date"]))["close"].astype(float).rename("vix")
    s.index.name = "date"
    if not include_holdout:
        s = s[s.index < config.HOLDOUT_START]
    if calendar is not None:
        cal = pd.DatetimeIndex(calendar)
        s = s.reindex(s.index.union(cal)).ffill(limit=config.FFILL_LIMIT).reindex(cal)
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--download-vix", action="store_true")
    a = ap.parse_args()
    if a.download_vix:
        d = download_vix()
        print(f"VIX: {len(d)} 行, {d['date'].min().date()} .. {d['date'].max().date()} -> {S.VIX_PATH}")
