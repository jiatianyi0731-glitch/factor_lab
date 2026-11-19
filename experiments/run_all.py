"""Re-run every step-1 result from the price cache (one command).

    python -m experiments.run_all           # reuse cached predictions if present
    python -m experiments.run_all --fresh   # delete cached predictions, refit every model

Writes markdown/json tables to experiments/results/ and figures to experiments/figures/.
"""
from __future__ import annotations

import argparse
import shutil
import time

from experiments import common


def main(fresh: bool = False, holdout: bool = True):
    if fresh and common.PRED_DIR.exists():
        shutil.rmtree(common.PRED_DIR)
    from experiments import placebo, s1_s3_data_checks, s5_ic, s6_backtest, s7_robustness
    steps = [s1_s3_data_checks, s5_ic, s6_backtest, placebo, s7_robustness]
    if holdout:
        from experiments import s7_holdout
        steps.append(s7_holdout)
    for mod in steps:
        t0 = time.time()
        print(f"\n===== {mod.__name__} =====")
        mod.main()
        print(f"[{mod.__name__}: {time.time() - t0:.0f}s]")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--no-holdout", action="store_true")
    a = p.parse_args()
    main(fresh=a.fresh, holdout=not a.no_holdout)
