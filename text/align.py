"""T2：公告的接收时间 → 可用日期（第 4、5 步共用）。

规则（保守）：公告从「接收时间所在的美东日期之后的第一个交易日」的**收盘**开始可用。
例如：

* 周二 16:05 接收（盘后）→ 周三收盘可用；
* 周二 07:00 接收（盘前）→ 仍然是周三收盘可用（保守，放弃当天的信息）；
* 周五 18:00 或周六接收 → 下周一收盘可用（节假日顺延）。

另外给出「反应日」（第 0 天）：第一个收盘晚于接收时间的交易日。盘中或盘前
接收就是当天，16:00 以后接收就是下一个交易日。它只用于事件研究，看市场在
我们能交易之前已经反应了多少，不能用于交易。

**时区**：submissions 接口的 ``acceptanceDateTime`` 形如 ``2023-08-03T18:04:43.000Z``，
带 ``Z`` 但实际上是美东墙上时间（索引页 ``Accepted`` 字段显示同一个数，而且 17:30
以后接收的公告 filingDate 是下一个工作日，只有按美东时间解读才对得上；
:func:`check_acceptance_timezone` 在真实数据上检查这一点）。所以默认把它当作
美东本地时间解析，再用 ``zoneinfo`` 处理夏令时；如果传入的是真正带时区的时间戳
（例如 UTC），会先换算成美东时间再取日期。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from text import config as tcfg


def parse_acceptance(values, assume_eastern: bool = True) -> pd.Series:
    """把接收时间解析成带时区的美东时间（``America/New_York``）。

    * 字符串（SEC 原样，如 ``2023-08-03T18:04:43.000Z``）：``assume_eastern=True`` 时
      去掉 ``Z`` 按美东墙上时间解析；``False`` 时按字面的 UTC 解析再换算。
    * 带时区的 Timestamp：直接换算成美东时间。
    * 不带时区的 Timestamp：当作美东墙上时间。
    """
    s = pd.Series(values)
    if s.dtype == object or pd.api.types.is_string_dtype(s):
        s = s.astype("string")
        if assume_eastern:
            naive = pd.to_datetime(s.str.replace(r"(\.\d+)?Z$", "", regex=True), errors="coerce")
            # ambiguous/nonexistent：夏令时切换那一小时的时间，按“标准时间”处理并向后推
            return naive.dt.tz_localize(tcfg.EASTERN, ambiguous=False, nonexistent="shift_forward")
        return pd.to_datetime(s, utc=True, errors="coerce").dt.tz_convert(tcfg.EASTERN)
    s = pd.to_datetime(s)
    if s.dt.tz is None:
        return s.dt.tz_localize(tcfg.EASTERN, ambiguous=False, nonexistent="shift_forward")
    return s.dt.tz_convert(tcfg.EASTERN)


def trading_calendar() -> pd.DatetimeIndex:
    """交易日历 = 价格缓存里 SPY 有数据的日期（含保留集，只用来对齐日期，不读价格）。"""
    import config as base

    d = pd.read_parquet(base.PRICES_PATH, columns=["date", "ticker"])
    d = d[d["ticker"] == base.BENCHMARK]["date"]
    return pd.DatetimeIndex(sorted(pd.to_datetime(d).unique()))


def _local_date(acc_et: pd.Series) -> np.ndarray:
    return acc_et.dt.tz_localize(None).dt.normalize().to_numpy("datetime64[ns]")


def _from_positions(calendar: pd.DatetimeIndex, pos: np.ndarray) -> pd.DatetimeIndex:
    out = np.full(len(pos), np.datetime64("NaT"), dtype="datetime64[ns]")
    ok = pos < len(calendar)
    out[ok] = calendar.to_numpy("datetime64[ns]")[pos[ok]]
    return pd.DatetimeIndex(out)


def available_dates(acceptance_et: pd.Series, calendar: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """可用日 = 接收时间所在美东日期之后的第一个交易日（收盘时可用）。超出日历的记为 NaT。"""
    cal = pd.DatetimeIndex(calendar).to_numpy("datetime64[ns]")
    pos = np.searchsorted(cal, _local_date(acceptance_et), side="right")
    return _from_positions(pd.DatetimeIndex(calendar), pos)


def reaction_dates(acceptance_et: pd.Series, calendar: pd.DatetimeIndex,
                   close: str = tcfg.MARKET_CLOSE) -> pd.DatetimeIndex:
    """反应日（第 0 天）= 第一个收盘（16:00 美东）晚于接收时间的交易日。"""
    cal = pd.DatetimeIndex(calendar).to_numpy("datetime64[ns]")
    day = _local_date(acceptance_et)
    hh, mm = map(int, close.split(":"))
    tod = acceptance_et.dt.hour * 60 + acceptance_et.dt.minute
    before_close = (tod < hh * 60 + mm).to_numpy()
    pos_same = np.searchsorted(cal, day, side="left")       # 当天或之后第一个交易日
    is_trading_day = (pos_same < len(cal)) & (cal[np.minimum(pos_same, len(cal) - 1)] == day)
    pos = np.where(is_trading_day & before_close, pos_same,
                   np.searchsorted(cal, day, side="right"))
    return _from_positions(pd.DatetimeIndex(calendar), pos)


def align_filings(filings: pd.DataFrame, calendar: pd.DatetimeIndex | None = None,
                  col: str = "acceptance_raw") -> pd.DataFrame:
    """给公告表加上 ``acceptance_et``、``reaction_date``、``available_date`` 三列（返回副本）。"""
    cal = trading_calendar() if calendar is None else pd.DatetimeIndex(calendar)
    out = filings.copy()
    acc = parse_acceptance(out[col].to_numpy())
    acc.index = out.index
    out["acceptance_et"] = acc
    out["reaction_date"] = reaction_dates(acc, cal)
    out["available_date"] = available_dates(acc, cal)
    return out


def check_acceptance_timezone(filings: pd.DataFrame) -> dict:
    """在真实数据上检查 acceptanceDateTime 的时区解读。

    EDGAR 17:30（美东）以后接收的公告，filingDate 记为下一个工作日。按美东墙上时间
    解读时，「接收日期 == filingDate」的比例应该在 17:30 之前接近 100%、之后接近 0；
    如果其实是 UTC，这个分界会出现在 21:30/22:30 附近。
    """
    acc = parse_acceptance(filings["acceptance_raw"].to_numpy())
    fd = pd.to_datetime(filings["filing_date"]).to_numpy("datetime64[ns]")
    same = _local_date(acc) == fd
    mins = (acc.dt.hour * 60 + acc.dt.minute).to_numpy()
    early = mins < 17 * 60 + 30
    late = (mins >= 17 * 60 + 30) & (mins < 22 * 60)
    return {"n": int(len(acc)),
            "same_day_before_1730": float(same[early].mean()) if early.any() else np.nan,
            "same_day_1730_2200": float(same[late].mean()) if late.any() else np.nan,
            "n_1730_2200": int(late.sum())}
