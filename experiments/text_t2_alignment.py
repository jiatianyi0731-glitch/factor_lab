"""T2：时区检查 + 随机 20 份公告的可用日核对表 + 真实数据上的「不早于可用日」检查。

    .venv/bin/python -m experiments.text_t2_alignment

输出 experiments/results/text_t2_alignment.md / .json。人工核对的结论写在
text/README.md 的 T2 一节（逐份对照 EDGAR 索引页的 Accepted 时间和交易日历）。
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import config
from experiments.common import fmt_table, save
from experiments.text_common import dev_only, filings, find_version, scores
from text import config as tcfg
from text.align import check_acceptance_timezone, trading_calendar
from text.edgar import EdgarClient, _done_path
from text.features import center_scores, decayed_sum, event_table


def manual_sample(f: pd.DataFrame, n: int = 20, seed: int = config.SEED) -> pd.DataFrame:
    client = EdgarClient(offline=True)
    have = [ _done_path(client, c, a).exists() for c, a in zip(f["cik"], f["accession"])]
    s = f[np.array(have)].sample(n, random_state=seed).sort_values("acceptance_et")
    rows = []
    for _, r in s.iterrows():
        meta = json.loads(_done_path(client, r["cik"], r["accession"]).read_text())
        et = r["acceptance_et"]
        rows.append({
            "代码": r["tickers"], "accession": r["accession"], "Items": r["items"],
            "acceptanceDateTime（原样）": r["acceptance_raw"],
            "索引页 Accepted": meta.get("accepted"),
            "美东时间": et.strftime("%Y-%m-%d %a %H:%M:%S %Z"),
            "filingDate": r["filing_date"],
            "反应日（第 0 天）": r["reaction_date"].date() if pd.notna(r["reaction_date"]) else None,
            "可用日": r["available_date"].date() if pd.notna(r["available_date"]) else None,
        })
    return pd.DataFrame(rows)


def no_early_appearance(n: int = 20, seed: int = config.SEED) -> dict:
    """真实数据：去掉某一份公告重算特征，它的可用日之前所有股票的特征都不变；可用日当天它所在股票的值变化。"""
    ver = find_version(tcfg.FINBERT_MODEL)
    if ver is None:
        return {"skipped": "还没有 FinBERT 打分"}
    cal = trading_calendar()
    cal = cal[cal < config.HOLDOUT_START]
    ev = dev_only(event_table(scores(ver), filings()))
    ev["centered"] = center_scores(ev, cal)
    ticks = sorted(ev["ticker"].unique())
    full = decayed_sum(ev, cal, ticks, 20)
    rng = np.random.default_rng(seed)
    picks = ev.drop_duplicates("accession").sample(n, random_state=seed)
    res = []
    for _, p in picks.iterrows():
        e2 = ev[ev["accession"] != p["accession"]].copy()
        e2["centered"] = center_scores(e2, cal)
        alt = decayed_sum(e2, cal, ticks, 20)
        before = full.index < p["available_date"]
        same_before = bool(np.allclose(full[before].to_numpy(), alt[before].to_numpy()))
        changed_on = bool(abs(full.loc[p["available_date"], p["ticker"]] -
                              alt.loc[p["available_date"], p["ticker"]]) > 1e-12)
        res.append({"accession": p["accession"], "ticker": p["ticker"],
                    "available": str(p["available_date"].date()), "unchanged_before": same_before,
                    "changes_on_available_day": changed_on})
    _ = rng
    return {"n": n, "all_unchanged_before": all(r["unchanged_before"] for r in res),
            "all_change_on_day": all(r["changes_on_available_day"] for r in res), "rows": res}


def main():
    f = filings()
    tz = check_acceptance_timezone(f)
    lag = (f["available_date"] - f["acceptance_et"].dt.tz_localize(None).dt.normalize()).dt.days
    sample = manual_sample(f)
    chk = no_early_appearance()
    lines = ["# T2 时间对齐", "",
             f"公告数 {tz['n']:,}。时区检查：美东 17:30 之前接收的公告里，接收日期 = filingDate 的占 "
             f"{100 * tz['same_day_before_1730']:.2f}%；17:30–22:00 接收的（{tz['n_1730_2200']:,} 份）里占 "
             f"{100 * tz['same_day_1730_2200']:.2f}%。EDGAR 规定 17:30 以后接收的公告记为下一个工作日，"
             "所以 acceptanceDateTime 是美东墙上时间（虽然带 Z）。", "",
             "接收日期到可用日的自然日间隔分布：" + ", ".join(
                 f"{k} 天 {v:,}" for k, v in lag.value_counts().sort_index().items()), "",
             "## 随机 20 份（种子 42）", "", fmt_table(sample.set_index("代码")), "",
             "## 真实数据：特征表里不早于可用日出现", ""]
    if "skipped" in chk:
        lines.append(chk["skipped"])
    else:
        lines.append(f"随机 {chk['n']} 份公告逐份去掉后重算特征（半衰期 20）：可用日之前全部股票的特征都不变 = "
                     f"{chk['all_unchanged_before']}；可用日当天该股票的特征发生变化 = {chk['all_change_on_day']}。")
    save("text_t2_alignment", "\n".join(lines), {"tz_check": tz, "sample": sample.astype(str).to_dict("records"),
                                                  "no_early": chk})


if __name__ == "__main__":
    main()
