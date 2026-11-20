"""第 4 步：从缓存重跑全部结果表（不下载、不打分）。

    .venv/bin/python -m experiments.text_run_all

前提：已经运行过 ``text.download_8k``、``text.build_docs`` 和打分脚本。
"""
from __future__ import annotations

import time

from experiments import text_t2_alignment, text_t4_lookahead, text_t5_event_study, text_t6_lgbm


def main():
    for mod in (text_t2_alignment, text_t4_lookahead, text_t5_event_study, text_t6_lgbm):
        t = time.time()
        print(f"\n===== {mod.__name__} =====")
        if mod is text_t6_lgbm:
            for src in ("finbert", "qwen-raw", "qwen-anon"):
                mod.main(["--source", src])
        else:
            mod.main()
        print(f"({time.time() - t:.0f} 秒)")


if __name__ == "__main__":
    main()
