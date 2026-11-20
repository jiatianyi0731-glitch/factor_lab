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
from experiments.text_common import dev_only, filings, find_version, llm_versions, scores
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


def no_early_appearance(ver: str | None, n: int = 20, seed: int = config.SEED) -> dict:
    """真实数据：去掉某一份公告重算特征，它的可用日之前所有股票的特征都不变；可用日当天它所在股票的值变化。"""
    if ver is None:
        return {"skipped": "还没有打分"}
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
    vers = [("FinBERT", find_version(tcfg.FINBERT_MODEL))]
    vers += [(f"{m} qwen-v2 原文", raw) for m, raw, _ in llm_versions()]
    chks = {name: {"version": ver, **no_early_appearance(ver)} for name, ver in vers}
    lines = ["# T2 时间对齐", "",
             f"公告数 {tz['n']:,}。时区检查（EDGAR 规定美东 17:30 以后接收的公告 filingDate 记为下一个工作日）：", "",
             "| acceptanceDateTime 的解读 | 17:30 前接收、日期 = filingDate | 17:30 后接收、日期 = filingDate | 17:30 后的份数 |",
             "|---|---|---|---|",
             *[f"| {name} | {100 * tz[k + '_same_day_before_1730']:.2f}% | {100 * tz[k + '_same_day_after_1730']:.2f}% | "
               f"{tz[k + '_n_after_1730']:,} |" for k, name in (("utc", "UTC 换算成美东（采用）"),
                                                                ("if_eastern", "当作美东墙上时间（对照）"))],
             "", "正确的解读应该是 17:30 前接近 100%、17:30 后接近 0。", "",
             "接收日期到可用日的自然日间隔分布：" + ", ".join(
                 f"{k} 天 {v:,}" for k, v in lag.value_counts().sort_index().items()), "",
             "## 随机 20 份（种子 42）", "", fmt_table(sample.set_index("代码")), "",
             "## 真实数据：特征表里不早于可用日出现", ""]
    for name, chk in chks.items():
        if "skipped" in chk:
            lines.append(f"- {name}：{chk['skipped']}")
        else:
            lines.append(f"- {name}（`{chk['version']}`）：随机 {chk['n']} 份公告逐份去掉后重算特征（半衰期 20），"
                         f"可用日之前全部股票的特征都不变 = {chk['all_unchanged_before']}；"
                         f"可用日当天该股票的特征发生变化 = {chk['all_change_on_day']}。")
    save("text_t2_alignment", "\n".join(lines), {"tz_check": tz, "sample": sample.astype(str).to_dict("records"),
                                                  "no_early": chks})


if __name__ == "__main__":
    main()
