"""演练：用真实行情、真实流程，把起点假装成过去某一天，在一个**单独的目录**里跑一遍。

    .venv/bin/python -m paper.rehearse 2026-10-26 /tmp/somewhere

只用来确认整条流程（抓名单、下载行情、训练、选股、净值、报告）在真实数据上跑得通。
不写 ``paper/ledger/``，不 git 提交，结果全部是「补跑」，不算模拟盘的任何记录。
"""
from __future__ import annotations

import datetime as dt
import sys
from pathlib import Path

from paper.run import PAPER_DIR, Context, run, setup_logging


def main(argv) -> int:
    start, out = dt.date.fromisoformat(argv[0]), Path(argv[1]).resolve()
    if out == PAPER_DIR or PAPER_DIR in out.parents:
        raise SystemExit("演练目录不能放在 paper/ 里面")
    out.mkdir(parents=True, exist_ok=True)
    setup_logging(out)
    res = run(Context(root=out, git=False, forward_start=start))
    print(res)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
