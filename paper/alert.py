"""macOS 通知和断联告警。只读账本，不写任何记录；告警状态存在 ``paper/logs/alert_state.json``（不进 git）。

* :func:`notify` 用 ``osascript`` 弹 macOS 通知。设了环境变量 ``PAPER_NO_NOTIFY=1``（测试、演练）时不弹。
* :func:`check` 在每次定时运行之后调用：
  - 最近一个已收盘的交易日和账本里最后一天之间，超过 1 个交易日没更新（落后 >= 2 个交易日），
    就提醒「模拟盘数据抓取失败，请打开 VPN」；
  - 模拟盘拒绝运行（设定哈希不对、哈希链断了、代码没提交）时，提醒去看日志；
  - 同一种提醒至少隔 4 小时才再弹一次；恢复正常后弹一次「已恢复」。
"""
from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys
from pathlib import Path

from paper import tradingcal
from paper.ledger import Ledger, LedgerTampered

TITLE = "factor_lab 模拟盘"
MIN_GAP = dt.timedelta(hours=4)
REFUSED = "refused"


def notify(message: str, subtitle: str = "", title: str = TITLE) -> bool:
    """弹一条 macOS 通知。成功返回 True。"""
    if os.environ.get("PAPER_NO_NOTIFY") or sys.platform != "darwin":
        return False
    q = lambda s: '"' + str(s).replace("\\", "\\\\").replace('"', '\\"') + '"'  # noqa: E731
    script = f"display notification {q(message)} with title {q(title)}"
    if subtitle:
        script += f" subtitle {q(subtitle)}"
    script += ' sound name "Glass"'
    p = subprocess.run(["osascript", "-e", script], capture_output=True, text=True)
    return p.returncode == 0


def lag(root, now: dt.datetime, forward_start=None) -> tuple[int, str | None, dt.date]:
    """(落后几个交易日, 账本里最后一天, 最近一个已收盘的交易日)。首个调仓日之前恒为 0。"""
    T = tradingcal.latest_completed(now)
    first = tradingcal.first_rebalance_date(forward_start)
    if T < first:
        return 0, None, T
    recs = Ledger(Path(root) / "ledger" / "daily.jsonl").verify()
    last = recs[-1]["date"] if recs else None
    since = dt.date.fromisoformat(last) + dt.timedelta(days=1) if last else first
    return len(tradingcal.trading_days(since, T)) if since <= T else 0, last, T


def _state_path(root) -> Path:
    return Path(root) / "logs" / "alert_state.json"


def _load(root) -> dict:
    try:
        return json.loads(_state_path(root).read_text())
    except (OSError, ValueError):
        return {}


def _save(root, st: dict) -> None:
    p = _state_path(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(st, ensure_ascii=False, indent=1))


def check(root, now: dt.datetime, status: str, reason: str = "", notifier=notify, forward_start=None) -> str | None:
    """根据这次运行的结果决定要不要弹通知，返回弹出的那条消息（没弹就是 None）。"""
    st = _load(root)
    last_at = dt.datetime.fromisoformat(st["last_alert_at"]) if st.get("last_alert_at") else None
    can = last_at is None or now - last_at >= MIN_GAP
    msg = sub = None
    kind = None
    if status == REFUSED:
        kind, msg, sub = "refused", "模拟盘拒绝运行，请看 paper/logs/run.log", reason[:120]
    else:
        try:
            n, last, T = lag(root, now, forward_start)
        except LedgerTampered as e:
            kind, msg, sub = "refused", "模拟盘账本哈希链校验失败，请看日志", str(e)[:120]
            n, last, T = 0, None, None
        if kind is None and n >= 2:
            kind = "stale"
            msg = "模拟盘数据抓取失败，请打开 VPN"
            sub = f"已有 {n} 个交易日没更新（账本最后一天 {last or '无'}，最近收盘日 {T}）"
        elif kind is None and n == 0 and st.get("active"):
            notifier("模拟盘已恢复正常更新", f"账本已更新到 {last}")
            st.update(active=None)
            _save(root, st)
            return "模拟盘已恢复正常更新"
    if kind is None:
        return None
    if st.get("active") != kind:
        can = True       # 换了一种问题，立刻提醒
    if not can:
        return None
    notifier(msg, sub or "")
    st.update(active=kind, last_alert_at=now.isoformat(), last_message=msg, last_subtitle=sub)
    _save(root, st)
    return msg
