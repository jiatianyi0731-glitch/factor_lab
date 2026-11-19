"""T2：公告的接收时间 → 可用日期（第 4、5 步共用）。

规则（保守）：公告从「接收时间所在的美东日期之后的第一个交易日」的**收盘**开始可用。
例如：

* 周二 16:05 接收（盘后）→ 周三收盘可用；
* 周二 07:00 接收（盘前）→ 仍然是周三收盘可用（保守，放弃当天的信息）；
* 周五 18:00 或周六接收 → 下周一收盘可用（节假日顺延）。

另外给出「反应日」（第 0 天）：第一个收盘晚于接收时间的交易日。盘中或盘前
接收就是当天，16:00 以后接收就是下一个交易日。它只用于事件研究，看市场在
我们能交易之前已经反应了多少，不能用于交易。

**时区**：submissions 接口的 ``acceptanceDateTime`` 形如 ``2026-11-09T21:30:40.000Z``，
是 **UTC**。同一份公告的索引页写的是 ``Accepted: 2026-11-09 16:30:40``（美东墙上时间，
11 月是 EST = UTC−5）；7 月的公告则差 4 小时（EDT）。所以字符串带 ``Z`` 时按 UTC 解析，
再用 ``zoneinfo`` 换算成美东时间（自动处理夏令时），然后才取日期和时刻。不带时区的
时间（例如索引页的 ``Accepted``）当作美东墙上时间。:func:`check_acceptance_timezone`
在全部公告上检查这一解读（EDGAR 17:30 以后接收的公告 filingDate 记为下一个工作日）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from text import config as tcfg


def parse_acceptance(values) -> pd.Series:
    """把接收时间解析成带时区的美东时间（``America/New_York``）。

    * 字符串以 ``Z`` 或 ``+00:00`` 这类时区结尾（SEC submissions 的写法）：按字面时区解析，
      再换算成美东时间；
    * 不带时区的字符串或 Timestamp（如索引页的 ``Accepted``）：当作美东墙上时间；
    * 带时区的 Timestamp：直接换算成美东时间。

    夏令时切换那一小时里不存在 / 有歧义的美东墙上时间，按标准时间处理并向后推。
    """
    s = pd.Series(values)
    if s.dtype == object or pd.api.types.is_string_dtype(s):
        s = s.astype("string")
        aware = s.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", regex=True).fillna(False)
        out = pd.Series(pd.NaT, index=s.index, dtype=f"datetime64[ns, {tcfg.EASTERN}]")
        if aware.any():
            out[aware] = pd.to_datetime(s[aware], utc=True, errors="coerce").dt.tz_convert(tcfg.EASTERN)
        if (~aware).any():
            naive = pd.to_datetime(s[~aware], errors="coerce")
            out[~aware] = naive.dt.tz_localize(tcfg.EASTERN, ambiguous=False, nonexistent="shift_forward")
        return out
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

    EDGAR 17:30（美东）以后接收的公告，filingDate 记为下一个工作日。按「Z = UTC，换算成
    美东」解读时，「美东接收日期 == filingDate」的比例应该在 17:30 之前接近 100%、之后接近 0。
    同时给出把它误当作美东墙上时间时的同一比例，作为对照。
    """
    acc = parse_acceptance(filings["acceptance_raw"].to_numpy())
    wrong = parse_acceptance(filings["acceptance_raw"].str.replace(r"(\.\d+)?Z$", "", regex=True).to_numpy())
    fd = pd.to_datetime(filings["filing_date"]).to_numpy("datetime64[ns]")
    out = {"n": int(len(acc))}
    for tag, a in (("utc", acc), ("if_eastern", wrong)):
        same = _local_date(a) == fd
        mins = (a.dt.hour * 60 + a.dt.minute).to_numpy()
        early = mins < 17 * 60 + 30
        late = mins >= 17 * 60 + 30
        out[f"{tag}_same_day_before_1730"] = float(same[early].mean()) if early.any() else np.nan
        out[f"{tag}_same_day_after_1730"] = float(same[late].mean()) if late.any() else np.nan
        out[f"{tag}_n_after_1730"] = int(late.sum())
    return out
