"""阶段 B：在保留集（2024-11-01 起）上把预先登记的方案**只跑一次**。

    .venv/bin/python -m capstone.run_holdout --confirm RUN-HOLDOUT-ONCE

* 命令行只有 ``--confirm`` 一个参数，没有任何可以调的设定；所有设定都在 ``capstone/spec.py``，
  运行前核对它的哈希等于下面的 ``FROZEN_SPEC_HASH``（预先登记时写定，见 PREREGISTRATION.md）。
* ``capstone/`` 和 ``config.py`` 有未提交的改动时拒绝运行；结果里记下当时的提交号。
* 结果文件 ``experiments/results/capstone_holdout.json`` 已经存在时拒绝运行（只跑一次）。
  如果中途崩溃（还没写出结果），可以再运行，``capstone_holdout.attempts.log`` 会记下每次尝试，报告里如实说明。
* 跑完不改任何设定，结果原样记录。
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys

import numpy as np

import config
from capstone import data as cdata
from capstone import report, secondary, spec
from capstone.engine import evaluate_period

FROZEN_SPEC_HASH = "fda75f5b063dfddd"  # 预先登记时 capstone/spec.py 的哈希（提交 6fc5ec3）
OUT = "capstone_holdout"
GUARDED_PATHS = ("capstone", "config.py")


def result_path():
    return config.RESULTS_DIR / f"{OUT}.json"


def attempts_path():
    return config.RESULTS_DIR / f"{OUT}.attempts.log"


def parse_args(argv):
    ap = argparse.ArgumentParser(prog="capstone.run_holdout", allow_abbrev=False,
                                 description="在保留集上只跑一次预先登记的方案（没有可调参数）")
    ap.add_argument("--confirm", default=None, help=f"必须等于 {cdata.CONFIRM_TOKEN}")
    return ap.parse_args(argv)


def git_state() -> tuple[str | None, str]:
    """(HEAD 提交号, 受保护路径下未提交改动的列表)。"""
    root = config.ROOT
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True,
                              check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", *GUARDED_PATHS], cwd=root,
                               capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as e:
        return None, f"git 不可用：{e}"
    return head, dirty


def preflight(confirm: str | None) -> list[str]:
    problems = []
    if confirm != cdata.CONFIRM_TOKEN:
        problems.append(f"缺少确认参数：要运行保留集，传 --confirm {cdata.CONFIRM_TOKEN}（只有用户确认方案后才能这样做）")
    if spec.spec_hash() != FROZEN_SPEC_HASH:
        problems.append(f"capstone/spec.py 的设定哈希 {spec.spec_hash()} 和预先登记的 {FROZEN_SPEC_HASH} 不一致，拒绝运行")
    if result_path().exists():
        problems.append(f"{result_path().name} 已经存在：保留集只跑一次，不能重跑")
    head, dirty = git_state()
    if head is None:
        problems.append(dirty)
    elif dirty:
        problems.append("capstone/ 或 config.py 有未提交的改动，先提交再运行：\n" + dirty)
    return problems


def _load_json(name: str) -> dict | None:
    p = config.RESULTS_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def compare_dev(ho: dict, dev: dict | None) -> list[str]:
    """开发期 vs 保留集，主策略和各变体的核心指标并排。"""
    if dev is None:
        return ["（没有找到 capstone_dev.json，跳过开发期对比）", ""]
    rows = {}
    for s in spec.STRATEGIES:
        d, h = dev["table"]["full"][s.label], ho["table"]["full"][s.label]
        hp = ho["table"]["pit"][s.label]
        rows[s.label.split("：")[0]] = {
            "开发期 夏普": d["夏普"], "保留集 夏普": h["夏普"],
            "开发期 超额": d["超额(vs SPY)"], "保留集 超额": h["超额(vs SPY)"],
            "保留集 超额（已入指数）": hp["超额(vs SPY)"],
            "开发期 最大回撤": d["最大回撤"], "保留集 最大回撤": h["最大回撤"]}
    for name in ("SPY 买入持有", "SPY + 波动率目标 15%（EWMA）"):
        rows[name] = {"开发期 夏普": dev["table"]["full"][name]["夏普"], "保留集 夏普": ho["table"]["full"][name]["夏普"],
                      "开发期 最大回撤": dev["table"]["full"][name]["最大回撤"],
                      "保留集 最大回撤": ho["table"]["full"][name]["最大回撤"]}
    sig = {}
    for k in ("lgbm|price|full", "lgbm|price+qwen_raw|full", "lgbm|price|pit"):
        if k in dev["signal"] and k in ho["signal"]:
            sig[k] = {"开发期 IC": dev["signal"][k]["IC 均值"], "保留集 IC": ho["signal"][k]["IC 均值"],
                      "保留集 IC t": ho["signal"][k]["IC t"], "开发期 多空夏普": dev["signal"][k]["多空夏普"],
                      "保留集 多空夏普": ho["signal"][k]["多空夏普"]}
    pct = ("开发期 超额", "保留集 超额", "保留集 超额（已入指数）", "开发期 最大回撤", "保留集 最大回撤")
    return (["## 开发期 vs 保留集", "", report._tab(rows, "策略", pct=pct), "",
             report._tab(sig, "信号", pct=()), ""])


def compare_step1(ho: dict) -> list[str]:
    """变体 1、2 的选股部分和第 1 步 S7 已经跑过的保留集是同一个东西，数字应该一致。"""
    s7 = _load_json("s7_holdout.json")
    if s7 is None:
        return []
    wc = ho["info"]["full"]["weekly_check"]
    pairs = (("v1_step1_weekly", "LightGBM 前10%（每周，扣 10bp）"), ("v2_no_voltarget", "LightGBM 前10%（每两周，扣 10bp）"))
    lines = ["## 和第 1 步保留集（S7）的核对（周收益口径）", "", "| 策略 | 本次 年化 / 夏普 / 周换手 | 第 1 步 S7 |", "|---|---|---|"]
    for k, name in pairs:
        a, b = wc.get(k), s7["backtest"].get(name)
        if a and b:
            lines.append(f"| {spec.by_key(k).label.split('：')[0]} | {100 * a['年化收益']:.1f}% / {a['夏普']:.2f} / "
                         f"{100 * a['周换手']:.1f}% | {100 * b['年化收益']:.1f}% / {b['夏普']:.2f} / {100 * b['周换手']:.1f}% |")
    return lines + [""]


def leak_flags(ho: dict) -> list[str]:
    """可疑线（不据此改任何设定，只标出来）。"""
    flags = []
    for k, v in ho["signal"].items():
        if v["IC 均值"] > 0.10:
            flags.append(f"{k} 周度 IC {v['IC 均值']:.3f} > 0.10")
        if v["多空夏普"] > 2.0:
            flags.append(f"{k} 多空夏普 {v['多空夏普']:.2f} > 2.0")
    for u, rows in ho["table"].items():
        for lab, r in rows.items():
            if r.get("超额(vs SPY)", 0) > 0.10 and not lab.startswith(("SPY", "等权")):
                flags.append(f"{u} · {lab.split('：')[0]} 超额 {100 * r['超额(vs SPY)']:.1f}% > +10%")
    return flags


def run_all(head: str) -> dict:
    """真正读保留集的部分。只在 main() 解锁之后调用；所有设定来自 spec.py。"""
    b = cdata.load_bundle("holdout")
    out = evaluate_period(b, universes=(None, "pit", "drop"), subperiods=None)
    t4 = secondary.t4_event_study(b)
    vol = secondary.spy_vol_eval(b)
    adds = b.holdout_additions()
    return {"bundle": b, "out": out, "t4": t4, "vol": vol, "adds": adds, "head": head}


def write_results(res: dict, attempts: int) -> str:
    out, t4, vol, adds, b = res["out"], res["t4"], res["vol"], res["adds"], res["bundle"]
    dev = _load_json("capstone_dev.json")
    js = report.to_json(out)
    flags = leak_flags(js)
    lines = ["# 收尾 · 保留集结果（只跑一次，原样记录）", "",
             f"运行时间 {dt.datetime.now().isoformat(timespec='seconds')}；提交 `{res['head']}`；设定哈希 `{spec.spec_hash()}`；"
             f"第 {attempts} 次尝试（之前的尝试都没有写出结果）。", "",
             f"保留集测试期：{b.splits[0][1][0].date()} 至 {b.splits[-1][1][-1].date()}，{len(b.splits)} 个 walk-forward 期。"
             f"保留集期间新纳入指数 {len(adds)} 只：{', '.join(adds)}。", ""]
    lines += ["可疑线检查（只标出，不改设定）：" + ("；".join(flags) if flags else "没有超过可疑线的数字。"), ""]
    lines += compare_dev(js, dev)
    lines += compare_step1(js)
    lines += report.strategy_section(out, "主策略和变体（保留集）")
    lines += report.t4_section(t4, "次要分析 1：Qwen 截止后对比（保留集业绩公告，全部在保守截止日 2024-09-19 之后）")
    lines += report.vol_section(vol, "次要分析 3：SPY 波动率预测（保留集）")
    _plot(out, config.FIGURES_DIR / f"{OUT}_equity.png")
    lines += [f"净值图：`experiments/figures/{OUT}_equity.png`"]
    text = "\n".join(lines)
    (config.RESULTS_DIR / f"{OUT}.md").write_text(text + "\n", encoding="utf-8")
    result_path().write_text(report.dump({"spec_hash": spec.spec_hash(), "commit": res["head"], "attempts": attempts,
                                          "holdout_additions": adds, "leak_flags": flags, **js,
                                          "t4": t4, "spy_vol": vol}), encoding="utf-8")
    for u, d in out["daily"].items():
        d.to_csv(config.RESULTS_DIR / f"{OUT}_daily_{u}.csv")
    return text


def _plot(out: dict, path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from metrics import equity_curve
    names = {"main": "main: LGBM biweekly + vol target 15%", "v1_step1_weekly": "v1: step-1 weekly",
             "v2_no_voltarget": "v2: biweekly, no vol target", "v3_plus_qwen": "v3: main + Qwen",
             "SPY": "SPY", "SPY_VT": "SPY + vol target 15%"}
    us = list(out["daily"])
    fig, axes = plt.subplots(len(us), 1, figsize=(10, 3.6 * len(us)), sharex=True)
    for ax, u in zip(np.atleast_1d(axes), us):
        d = out["daily"][u]
        for col, lab in names.items():
            if col in d:
                equity_curve(d[col]).plot(ax=ax, lw=1.6 if col == "main" else 0.9, label=lab)
        ax.set_title(f"Hold-out (one run), universe = {u}")
        ax.legend(fontsize=7)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv=None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    problems = preflight(args.confirm)
    if problems:
        print("不运行保留集：\n- " + "\n- ".join(problems), file=sys.stderr)
        return 2
    head, _ = git_state()
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with attempts_path().open("a", encoding="utf-8") as fh:
        fh.write(f"{dt.datetime.now().isoformat(timespec='seconds')} commit={head} spec={spec.spec_hash()}\n")
    attempts = len(attempts_path().read_text(encoding="utf-8").splitlines())
    cdata.unlock_holdout(args.confirm)
    try:
        res = run_all(head)
        text = write_results(res, attempts)
    finally:
        cdata.lock_holdout()
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
