"""查看模拟盘状态（只读）：哈希链是否完好、记录了多少、下一次调仓是哪天、定时任务是否在跑。

    .venv/bin/python -m paper.status
"""
from __future__ import annotations

import datetime as dt

from paper import frozen, schedule, tradingcal
from paper.ledger import LedgerTampered
from paper.run import PAPER_DIR, ledgers
from paper.universe import SnapshotStore


def main() -> None:
    try:
        h = frozen.check_spec()
        print(f"设定哈希：{h}（和预先登记一致）")
    except frozen.SpecHashMismatch as e:
        print(f"!! {e}")
    pos, daily = ledgers(PAPER_DIR)
    try:
        recs, drecs = pos.verify(), daily.verify()
        SnapshotStore(PAPER_DIR).entries()
        print(f"哈希链：完好（调仓记录 {len(recs)} 条，日净值记录 {len(drecs)} 条）")
    except LedgerTampered as e:
        print(f"!! 哈希链校验失败：{e}")
        return
    first = tradingcal.first_rebalance_date()
    now = dt.datetime.now(tradingcal.UTC)
    print(f"现在：{now.astimezone(tradingcal.ET):%Y-%m-%d %H:%M} 美东；最近一个已收盘交易日："
          f"{tradingcal.latest_completed(now)}")
    if recs:
        late = sum(r["late"] for r in recs)
        print(f"最近调仓：{recs[-1]['rebalance_date']}（准时 {len(recs) - late} 次，补跑 {late} 次）")
    else:
        print(f"还没有调仓记录；首个调仓日 {first}")
    if drecs:
        r = drecs[-1]
        late = sum(x["late"] for x in drecs)
        nav = ", ".join(f"{k} {v:.4f}" for k, v in r["close"]["nav"].items())
        print(f"最近净值：{r['date']}（{nav}）；准时 {len(drecs) - late} 天，补跑 {late} 天")
    print(f"接下来的调仓日：{', '.join(map(str, tradingcal.planned_rebalances(now.date(), 3, first)))}")
    print("\n定时任务：")
    schedule.status()


if __name__ == "__main__":
    main()
