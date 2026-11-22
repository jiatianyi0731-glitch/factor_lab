"""纽交所交易日历（美东时间）和模拟盘的调仓时间表。

* 节假日表写死 2026–2028 年（纽交所公布的休市日）。2028 年以后要补表，否则 :func:`is_trading_day` 会报错。
* 过去的日期以行情数据（SPY 有没有当天的数据）为准；节假日表只用来判断「当前这一周后面还有没有交易日」
  和计算「下一个交易日开盘」这个截止时间。
* 所有判断都换算成美东时间（``America/New_York``），和 Mac 的系统时区无关。
"""
from __future__ import annotations

import datetime as dt
from zoneinfo import ZoneInfo

import pandas as pd

from cv import week_end_dates
from paper import frozen

ET = ZoneInfo("America/New_York")
UTC = dt.timezone.utc

NYSE_HOLIDAYS = {dt.date.fromisoformat(s) for s in (
    # 2026
    "2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03", "2026-05-25", "2026-06-19", "2026-07-03",
    "2026-09-07", "2026-11-26", "2026-12-25",
    # 2027
    "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31", "2027-06-18", "2027-07-05",
    "2027-09-06", "2027-11-25", "2027-12-24",
    # 2028（元旦是周六，纽交所不补休）
    "2028-01-17", "2028-02-21", "2028-04-14", "2028-05-29", "2028-06-19", "2028-07-04", "2028-09-04",
    "2028-11-23", "2028-12-25",
)}
CAL_START = dt.date(2026, 1, 1)
CAL_END = dt.date(2028, 12, 31)


class CalendarExpired(RuntimeError):
    """节假日表不覆盖这个日期，需要更新 NYSE_HOLIDAYS。"""


def _d(x) -> dt.date:
    return pd.Timestamp(x).date()


def is_trading_day(d) -> bool:
    d = _d(d)
    if not (CAL_START <= d <= CAL_END):
        raise CalendarExpired(f"{d} 不在节假日表范围（{CAL_START}..{CAL_END}）内，请更新 paper/tradingcal.py")
    return d.weekday() < 5 and d not in NYSE_HOLIDAYS


def next_trading_day(d) -> dt.date:
    d = _d(d) + dt.timedelta(days=1)
    while not is_trading_day(d):
        d += dt.timedelta(days=1)
    return d


def prev_trading_day(d) -> dt.date:
    d = _d(d) - dt.timedelta(days=1)
    while not is_trading_day(d):
        d -= dt.timedelta(days=1)
    return d


def trading_days(a, b) -> list[dt.date]:
    a, b = _d(a), _d(b)
    out, d = [], a
    while d <= b:
        if is_trading_day(d):
            out.append(d)
        d += dt.timedelta(days=1)
    return out


def is_last_trading_day_of_week(d) -> bool:
    """d 之后、同一周（周一到周日）内没有别的交易日。"""
    d = _d(d)
    sunday = d + dt.timedelta(days=6 - d.weekday())
    nxt = d + dt.timedelta(days=1)
    while nxt <= sunday:
        if is_trading_day(nxt):
            return False
        nxt += dt.timedelta(days=1)
    return True


def et(d, t: dt.time) -> dt.datetime:
    """日期 d 的美东时间 t（带时区）。"""
    return dt.datetime.combine(_d(d), t, tzinfo=ET)


def due_time(d) -> dt.datetime:
    """d 收盘后可以生成记录的最早时间（美东 17:00）。"""
    return et(d, frozen.DUE_TIME_ET)


def deadline(d) -> dt.datetime:
    """d 的记录必须在这之前写好才算准时：下一个交易日美东 9:30。"""
    return et(next_trading_day(d), frozen.OPEN_TIME_ET)


def latest_completed(now: dt.datetime) -> dt.date:
    """到 ``now`` 为止最近一个已经收盘（美东 17:00 以后）的交易日。"""
    n = now.astimezone(ET)
    d = n.date()
    if not (is_trading_day(d) and n.time() >= frozen.DUE_TIME_ET):
        d = prev_trading_day(d)
    return d


def first_rebalance_date(forward_start=None) -> dt.date:
    """第一个调仓日：起点（2026-11-23）以后第一个周末交易日。"""
    d = _d(forward_start or frozen.FORWARD_START)
    while not (is_trading_day(d) and is_last_trading_day_of_week(d)):
        d += dt.timedelta(days=1)
    return d


def week_ends(dates, last) -> pd.DatetimeIndex:
    """行情日历上每周最后一个交易日（到 ``last`` 为止）。

    已经结束的周以数据为准（``cv.week_end_dates``，和第 1 步相同）；``last`` 所在的那一周
    只有在节假日表说这周后面没有交易日时，``last`` 才算周末。
    """
    d = pd.DatetimeIndex(dates)
    d = d[d <= pd.Timestamp(last)]
    wk = week_end_dates(d)
    if len(wk) and wk[-1] == pd.Timestamp(last) and not is_last_trading_day_of_week(last):
        wk = wk[:-1]
    return wk


def rebalance_dates(dates, last, start=None) -> pd.DatetimeIndex:
    """调仓日：从第一个调仓日起，每隔一个周末交易日一次（``spec.MAIN.every`` = 2）。"""
    start = pd.Timestamp(start or first_rebalance_date())
    wk = week_ends(dates, last)
    wk = wk[wk >= start]
    if not len(wk):
        return wk
    p0 = wk[0].to_period("W-SUN")
    keep = [(w.to_period("W-SUN") - p0).n % frozen.MAIN.every == 0 for w in wk]
    return wk[keep]


def planned_rebalances(after, n: int = 3, start=None) -> list[dt.date]:
    """按节假日表推算接下来的 n 个调仓日（用于报告；真正的调仓日以数据为准）。"""
    start = _d(start or first_rebalance_date())
    out, d = [], start
    p0 = pd.Timestamp(start).to_period("W-SUN")
    while len(out) < n:
        if d > _d(after) and is_trading_day(d) and is_last_trading_day_of_week(d) \
                and (pd.Timestamp(d).to_period("W-SUN") - p0).n % frozen.MAIN.every == 0:
            out.append(d)
        d += dt.timedelta(days=1)
        if d > CAL_END:
            break
    return out
