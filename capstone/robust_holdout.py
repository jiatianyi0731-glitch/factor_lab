"""评审后的稳健性补充 A（保留集部分）：用**已经缓存**的保留集预测，按次日开盘成交重算组合收益。

    .venv/bin/python -m capstone.robust_holdout --confirm RECOMPUTE-HOLDOUT-NEXT-OPEN

这是保留集的**第 3 次**查看（第 1 步 S7 一次、收尾 ``run_holdout`` 一次）。它只用来让结论更保守，
不用来选择任何设定：

* 不修改、不调用 ``capstone/run_holdout.py``，不改动已提交的 ``capstone_holdout.*``；
* 不训练模型：只读 ``preds/capstone_holdout_lgbm_price.parquet``（``run_holdout`` 当时写下的预测）。
  缓存不存在就直接退出，不会重新预测；
* 设定全部来自 ``capstone/spec.py``（哈希必须等于预先登记的 ``fda75f5b063dfddd``），
  唯一的改动是成交时点（``capstone.robust_open``）；
* 收盘成交那一列必须和已提交的 ``capstone_holdout.json`` 一致，否则拒绝写结果；
* 读保留集价格要先解锁（``capstone.data.unlock_holdout``），跑完（包括出错）立即重新上锁；
  每次运行记在 ``capstone_robust_holdout.attempts.log``。
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys

import pandas as pd

import config
from capstone import data as cdata
from capstone import report, spec
from capstone.robust_open import evaluate, section, to_json

CONFIRM = "RECOMPUTE-HOLDOUT-NEXT-OPEN"
FROZEN_SPEC_HASH = "fda75f5b063dfddd"
OUT = "capstone_robust_holdout"
PRED = "capstone_holdout_lgbm_price.parquet"
UNIVERSES = (None, "pit", "drop")


def check_against_committed(out: dict, committed: dict) -> list[str]:
    """收盘成交的年化收益、夏普必须和已提交的保留集结果一致（相差 < 1e-9）。返回不一致的项。"""
    bad = []
    for tag, tab in out["table"].items():
        for lab, row in tab["close"].items():
            ref = committed["table"][tag].get(lab)
            if ref is None:
                continue
            for k in ("年化收益", "夏普", "最大回撤"):
                if abs(row[k] - ref[k]) > 1e-9:
                    bad.append(f"{tag} · {lab.split('：')[0]} · {k}: 重算 {row[k]:.6f} vs 已提交 {ref[k]:.6f}")
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="capstone.robust_holdout", allow_abbrev=False)
    ap.add_argument("--confirm", default=None, help=f"必须等于 {CONFIRM}")
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)
    if args.confirm != CONFIRM:
        print(f"不运行：保留集第 3 次查看需要 --confirm {CONFIRM}", file=sys.stderr)
        return 2
    if spec.spec_hash() != FROZEN_SPEC_HASH:
        print("capstone/spec.py 的设定哈希和预先登记不一致，拒绝运行", file=sys.stderr)
        return 2
    path = config.RESULTS_DIR / "preds" / PRED
    committed_path = config.RESULTS_DIR / "capstone_holdout.json"
    if not path.exists() or not committed_path.exists():
        print(f"没有找到缓存的保留集预测 {path.name} 或已提交的结果：不重新预测，先汇报", file=sys.stderr)
        return 3
    committed = json.loads(committed_path.read_text(encoding="utf-8"))
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=config.ROOT, capture_output=True, text=True).stdout.strip()
    log = config.RESULTS_DIR / f"{OUT}.attempts.log"
    with log.open("a", encoding="utf-8") as fh:
        fh.write(f"{dt.datetime.now().isoformat(timespec='seconds')} commit={head} spec={spec.spec_hash()} "
                 f"pred={PRED}\n")
    n_att = len(log.read_text(encoding="utf-8").splitlines())
    pred = pd.read_parquet(path)["pred"]
    assert pred.index.get_level_values("date").min() >= config.HOLDOUT_START
    idx = {}
    for tag in ("full", "pit", "drop"):
        f = config.RESULTS_DIR / f"capstone_holdout_daily_{tag}.csv"
        idx[tag] = pd.read_csv(f, index_col=0, parse_dates=True).index
    cdata.unlock_holdout(cdata.CONFIRM_TOKEN)
    try:
        b = cdata.load_bundle("holdout")
        out = evaluate(b, pred, universes=UNIVERSES, index_override=idx)
    finally:
        cdata.lock_holdout()
    bad = check_against_committed(out, committed)
    if bad:
        print("收盘成交重算和已提交的保留集结果不一致，不写结果：\n- " + "\n- ".join(bad), file=sys.stderr)
        return 4
    lines = ["# 评审后的稳健性补充 A：次日开盘成交（保留集重算，第 3 次查看）", "",
             "**这是保留集的第 3 次查看**（第 1 步 S7 一次，收尾 `run_holdout` 一次）。只用来让结论更保守，"
             "**不用来选择任何设定**；预先登记的主结论和数字（`capstone_holdout.*`）不变。", "",
             f"运行时间 {dt.datetime.now().isoformat(timespec='seconds')}；提交 `{head}`；设定哈希 `{spec.spec_hash()}`；"
             f"本脚本第 {n_att} 次运行。预测来自 `run_holdout` 当时缓存的 `{PRED}`，没有重新训练。"
             "收盘成交那一列和已提交的 `capstone_holdout.json` 逐项一致（年化收益、夏普、最大回撤相差 < 1e-9）。", ""]
    lines += section(out, "保留集")
    text = "\n".join(lines)
    (config.RESULTS_DIR / f"{OUT}.md").write_text(text + "\n", encoding="utf-8")
    (config.RESULTS_DIR / f"{OUT}.json").write_text(
        report.dump({"spec_hash": spec.spec_hash(), "commit": head, "view": 3, **to_json(out)}), encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
