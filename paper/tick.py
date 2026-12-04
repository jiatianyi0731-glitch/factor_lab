"""定时任务每小时调用的入口：日常运行 + 断联告警 + 月报。

    .venv/bin/python -m paper.tick

1. ``paper.run.run()``：生成调仓记录和日净值（逻辑完全不变，没有参数）；
2. ``paper.alert.check``：超过 1 个交易日没更新，或模拟盘拒绝运行时，弹 macOS 通知；
3. ``paper.monthly.auto``：每月 1 日起，上个月的数据齐了就生成上个月的月报，弹通知提醒去看。

第 2、3 步只读账本，出错也不影响第 1 步的结果。
"""
from __future__ import annotations

import datetime as dt
import sys

from paper import alert, frozen, tradingcal
from paper.ledger import LedgerTampered
from paper.run import PAPER_DIR, DirtyCode, log, run, setup_logging


def main(argv=None) -> int:
    if argv:
        print("paper.tick 没有任何参数")
        return 2
    setup_logging()
    code, status, reason = 0, "error", ""
    try:
        out = run()
        log.info("结果：%s", out)
        status = out["status"]
    except (frozen.SpecHashMismatch, LedgerTampered, DirtyCode) as e:
        log.error("拒绝运行：%s", e)
        code, status, reason = 2, alert.REFUSED, str(e)
    except Exception as e:
        log.exception("运行出错（下一次定时运行会自动重试）")
        code, reason = 1, f"{type(e).__name__}: {e}"
    now = dt.datetime.now(tradingcal.UTC)
    try:
        msg = alert.check(PAPER_DIR, now, status, reason)
        if msg:
            log.warning("已弹出通知：%s", msg)
    except Exception:
        log.exception("断联告警检查出错（不影响记录）")
    try:
        from paper import monthly
        made = monthly.auto(now)
        if made:
            log.info("已生成月报：%s", made)
    except Exception:
        log.exception("月报生成出错（不影响记录）")
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
