"""一条命令重跑第 2 步的全部结果（只读价格缓存和 VIX 缓存，不联网）。

    python -m experiments.vol_run_all           # 复用已缓存的预测
    python -m experiments.vol_run_all --fresh   # 删掉 vol_* 预测缓存，全部重算（约 5 分钟）

前提：data/cache/prices.parquet（第 1 步）和 data/cache/vix.parquet（python -m vol.data --download-vix，只需一次）。
第 1 步的选股预测从 experiments/results/preds/ 读取，没有时会按第 1 步的设定重算。
"""
from __future__ import annotations

import argparse
import time
import warnings

from experiments import vol_common as C


def main(fresh: bool = False):
    warnings.filterwarnings("ignore", category=UserWarning)
    if fresh:
        for f in C.PRED_DIR.glob("vol_*"):
            f.unlink()
    from experiments import vol_placebo, vol_v4_eval, vol_v5_targeting
    for mod in (vol_v4_eval, vol_v5_targeting, vol_placebo):
        t0 = time.time()
        print(f"\n===== {mod.__name__} =====", flush=True)
        mod.main()
        print(f"[{mod.__name__}: {time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--fresh", action="store_true")
    main(fresh=p.parse_args().fresh)
