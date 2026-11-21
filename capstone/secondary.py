"""保留集上的次要分析（只评估，不进策略）。开发期也跑同样的函数，作为对照。

1. **第 4 步 T4 截止后对比**：Qwen 7B 原文版和匿名化版给业绩公告（Item 2.02）打的分，
   做第 4 步 T5 的事件研究（第 0 天、CAR[1,5]，Q5−Q1，按周聚类 t），再比较两版：
   分数相关、平均差、标签一致率、和收益的秩相关，以及逐周 Q5−Q1 的差（原文 − 匿名）。
   保留集的公告全部在 Qwen2.5 的保守截止日（2024-09-19）之后。
2. **SPY 波动率预测**（第 2 步 README 留给保留集的）：五个预测相对 HAR 的对数 MSE / QLIKE。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from capstone import spec
from capstone.data import Bundle, load_filings, load_scores
from text.event_study import assign_groups, event_returns, quintile_table
from text.features import event_table

LABELS = (("guidance", "指引一致率"), ("expectations", "超预期标签一致率"), ("tone", "语气档位一致率"))


def _period_events(bundle: Bundle) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """业绩公告的原文 / 匿名化分数（每份公告一行，同一批公告）和事件收益。"""
    f = load_filings(bundle)
    f = f[f["is_earnings"]]
    if bundle.is_holdout:
        f = f[f["available_date"] >= bundle.holdout_start]
    a = load_scores(bundle, spec.QWEN_RAW, f["accession"])
    b = load_scores(bundle, spec.QWEN_ANON, f["accession"])
    labs = [c for c, _ in LABELS if c in a.columns and c in b.columns]
    m = a[["accession", "score"] + labs].merge(b[["accession", "score"] + labs], on="accession",
                                                suffixes=("_raw", "_anon"))
    ev = event_table(m.rename(columns={"score_raw": "score"}), f).drop_duplicates("accession")
    ev = event_returns(ev, bundle.ds.panel.adj_close, bundle.ds.panel.spy["adj_close"])
    ev = ev.merge(m.drop(columns=["score_raw"]), on="accession")
    return ev, a, b


def _weekly_spread(ev: pd.DataFrame, score_col: str, ret: str, n_groups: int = 5) -> pd.Series:
    e = ev.dropna(subset=["car_1_5"]).copy()
    e["group"] = assign_groups(e[score_col], n_groups)
    wk = e["available_date"].dt.to_period("W")
    g = e.groupby([wk, "group"])[ret].mean().unstack()
    return (g[n_groups] - g[1]).dropna()


def _t(x: pd.Series) -> float:
    x = x.dropna()
    return float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x)))) if len(x) > 2 else np.nan


def t4_event_study(bundle: Bundle) -> dict:
    ev, _, _ = _period_events(bundle)
    ev = ev.dropna(subset=["car_1_5"])
    out = {"n": int(len(ev)), "first": str(ev["available_date"].min().date()),
           "last": str(ev["available_date"].max().date()), "quintiles": {}}
    for v, col in (("原文", "score"), ("匿名化", "score_anon")):
        q = quintile_table(ev.assign(score=ev[col]), cols=("day0", "car_1_5"))
        out["quintiles"][v] = q.astype(float).round(6).to_dict()
    x, y = ev["score"], ev["score_anon"]
    cmp = {"公告数": len(ev), "相关系数": float(x.corr(y)), "平均差(原文−匿名)": float((x - y).mean()),
           "平均绝对差": float((x - y).abs().mean())}
    for c, name in LABELS:
        if c + "_raw" in ev:
            cmp[name] = float((ev[c + "_raw"] == ev[c + "_anon"]).mean())
    for ret in ("day0", "car_1_5"):
        cmp[f"原文 vs {ret} 秩相关"] = float(x.corr(ev[ret], method="spearman"))
        cmp[f"匿名 vs {ret} 秩相关"] = float(y.corr(ev[ret], method="spearman"))
        d = _weekly_spread(ev, "score", ret) - _weekly_spread(ev, "score_anon", ret)
        cmp[f"Q5−Q1 差 {ret}（原文−匿名，逐周）"] = float(d.mean())
        cmp[f"Q5−Q1 差 {ret} t（按周）"] = _t(d)
        cmp[f"Q5−Q1 差 {ret} 周数"] = int(d.notna().sum())
    out["compare"] = cmp
    return out


def spy_vol_eval(bundle: Bundle) -> dict:
    """第 2 步 V4 的 SPY 损失表，用同一套代码；保留集时测试期 = 保留集的 walk-forward 期。"""
    from vol.data import load_vix
    from vol.evaluation import loss_table
    from vol.forecast import MODEL_LABELS, MODEL_NAMES, default_splits, spy_forecasts
    panel = bundle.ds.panel
    vix = load_vix(panel.dates, include_holdout=bundle.is_holdout)
    F, _, _ = spy_forecasts(panel, vix, splits=default_splits(panel, holdout=bundle.is_holdout))
    if bundle.is_holdout:
        assert F.index.min() >= bundle.holdout_start
    tab = loss_table(F["y"], {MODEL_LABELS[m]: (F[f"{m}_log"], F[f"{m}_var"]) for m in MODEL_NAMES},
                     benchmark=MODEL_LABELS["har"])
    return {"n": int(tab.attrs["n"]), "first": str(F["y"].dropna().index.min().date()),
            "last": str(F["y"].dropna().index.max().date()), "table": tab.astype(float).round(6).to_dict("index")}
