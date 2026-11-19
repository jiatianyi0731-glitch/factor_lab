"""T2：接收时间 → 可用日 / 反应日（时区、夏令时、周末、节假日）。"""
import pandas as pd
import pytest

from text.align import available_dates, parse_acceptance, reaction_dates

# 2023 年 3 月：12 日（周日）开始夏令时；4 月 7 日耶稣受难日休市；11 月 5 日结束夏令时
CAL = pd.DatetimeIndex([d for d in pd.bdate_range("2023-03-01", "2023-11-30")
                        if d != pd.Timestamp("2023-04-07")])


def _one(raw, **kw):
    acc = parse_acceptance([raw], **kw)
    return acc, available_dates(acc, CAL)[0], reaction_dates(acc, CAL)[0]


@pytest.mark.parametrize("raw, avail, react", [
    # 周二盘后 → 周三可用；反应日也是周三
    ("2023-08-01T16:05:00", "2023-08-02", "2023-08-02"),
    # 周二盘前 → 保守规则仍是周三可用；反应日是周二
    ("2023-08-01T07:00:00", "2023-08-02", "2023-08-01"),
    # 周二盘中 15:59 → 反应日周二，可用日周三
    ("2023-08-01T15:59:59", "2023-08-02", "2023-08-01"),
    # 刚好 16:00 收盘时 → 反应日是下一个交易日
    ("2023-08-01T16:00:00", "2023-08-02", "2023-08-02"),
    # 周五 18:00 → 下周一
    ("2023-08-04T18:00:00", "2023-08-07", "2023-08-07"),
    # 周六（EDGAR 不收件，但防御性处理）→ 周一
    ("2023-08-05T10:00:00", "2023-08-07", "2023-08-07"),
    # 节假日前一天：4 月 6 日（周四）盘后 → 4 月 7 日休市 → 4 月 10 日（周一）
    ("2023-04-06T17:00:00", "2023-04-10", "2023-04-10"),
    # 夏令时开始后第一天（周一 3/13）盘前
    ("2023-03-13T06:30:00", "2023-03-14", "2023-03-13"),
    # 夏令时结束后（11/6 周一）盘后
    ("2023-11-06T16:30:00", "2023-11-07", "2023-11-07"),
])
def test_eastern_wallclock(raw, avail, react):
    """不带时区 = 美东墙上时间。"""
    acc, a, r = _one(raw)
    assert str(acc[0].tz) == "America/New_York"
    assert a == pd.Timestamp(avail)
    assert r == pd.Timestamp(react)


def test_sec_string_is_utc():
    # SEC submissions：2026-11-09T21:30:40.000Z 的索引页 Accepted 是 16:30:40（EST）；7 月差 4 小时（EDT）
    acc = parse_acceptance(["2026-11-09T21:30:40.000Z", "2026-07-30T20:30:28.000Z"])
    assert [t.strftime("%Y-%m-%d %H:%M:%S %Z") for t in acc] == ["2026-11-09 16:30:40 EST",
                                                                "2026-07-30 16:30:28 EDT"]
    # 盘后公告：UTC 已经跨到第二天，但美东仍是当天——可用日是美东日期的下一个交易日
    cal = pd.bdate_range("2023-08-01", "2023-08-10")
    acc = parse_acceptance(["2023-08-03T00:30:00.000Z"])  # = 8 月 2 日 20:30 EDT
    assert available_dates(acc, cal)[0] == pd.Timestamp("2023-08-03")
    assert reaction_dates(acc, cal)[0] == pd.Timestamp("2023-08-03")


def test_utc_input_converted_with_dst():
    # 真正的 UTC 时间：21:30Z 在 3 月 10 日（EST, UTC−5）是 16:30，在 3 月 13 日（EDT, UTC−4）是 17:30
    acc = parse_acceptance(pd.to_datetime(["2023-03-10T21:30:00Z", "2023-03-13T19:30:00Z",
                                           "2023-03-13T20:30:00Z"], utc=True))
    assert [t.strftime("%H:%M") for t in acc] == ["16:30", "15:30", "16:30"]
    r = reaction_dates(acc, CAL)
    assert list(r) == [pd.Timestamp("2023-03-13"), pd.Timestamp("2023-03-13"), pd.Timestamp("2023-03-14")]
    # 带 Z 的字符串和 UTC Timestamp 解读一致
    acc2 = parse_acceptance(["2023-03-10T21:30:00.000Z"])
    assert acc2[0] == acc[0]


def test_available_always_after_acceptance_and_close():
    raws = pd.date_range("2023-03-01", "2023-11-20", freq="7h17min").strftime("%Y-%m-%dT%H:%M:%S.000Z")
    # 带 Z = UTC
    acc = parse_acceptance(list(raws))
    a = available_dates(acc, CAL)
    r = reaction_dates(acc, CAL)
    ok = a.notna()
    close_a = (pd.Series(a[ok]) + pd.Timedelta(hours=16)).dt.tz_localize("America/New_York")
    close_r = (pd.Series(r[ok]) + pd.Timedelta(hours=16)).dt.tz_localize("America/New_York")
    acc_ok = acc[ok].reset_index(drop=True)
    # 可用日收盘严格晚于接收时间，且不早于反应日；可用日的日期严格晚于接收日期
    assert (close_a > acc_ok).all()
    assert (close_r > acc_ok).all()
    assert (pd.Series(a[ok]) >= pd.Series(r[ok])).all()
    assert (pd.Series(a[ok]) > acc_ok.dt.tz_localize(None).dt.normalize()).all()
    assert set(a[ok]) <= set(CAL)


def test_beyond_calendar_is_nat():
    acc = parse_acceptance(["2023-11-30T17:00:00"])
    assert pd.isna(available_dates(acc, CAL)[0])
