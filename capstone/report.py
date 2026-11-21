"""把 ``engine.evaluate_period`` 和 ``secondary`` 的结果写成 Markdown 表（开发期和保留集共用）。"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

import config
from capstone import spec
from experiments.common import fmt_table

PCT = ("年化收益", "年化波动", "最大回撤", "超额(vs SPY)", "超额(vs SPY+波动率目标)", "选股周换手", "平均仓位",
       "择时年换手", "IC>0 占比", "多空年化")
UNIVERSE_NAMES = {"full": "第 1 步股票池（当前成分股，含幸存者偏差）",
                  "pit": "只用已入指数的股票（纳入日之后才能买）",
                  "drop": "去掉保留集期间新纳入指数的股票（整段去掉）"}
UNIVERSE_SHORT = {"full": "完整股票池", "pit": "只用已入指数", "drop": "去掉新纳入"}
FEATURE_NAMES = {"price": "LightGBM（8 个价格特征）", "price+qwen_raw": "LightGBM + Qwen 原文情绪（11 个特征）"}


def _tab(rows: dict, index_name: str, pct=PCT, digits=3) -> str:
    df = pd.DataFrame(rows).T
    df.index.name = index_name
    return fmt_table(df, pct_cols=pct, digits=digits)


def strategy_section(out: dict, title: str) -> list[str]:
    lines = [f"## {title}", ""]
    # 信号
    sig = {}
    for k, v in out["signal"].items():
        model, feats, u = k.split("|")
        sig[f"{FEATURE_NAMES[feats]} · {UNIVERSE_SHORT[u]}"] = v
    lines += ["### 信号（周度 IC、前 10% − 后 10% 多空，不扣成本）", "", _tab(sig, "模型 · 股票池"), ""]
    if out["ic_pair"]:
        pr = {f"{FEATURE_NAMES[k.split('|')[1]]} − 价格特征 · {UNIVERSE_SHORT[k.split('|')[2]]}": v
              for k, v in out["ic_pair"].items()}
        lines += ["逐周 IC 差（配对 t 检验）：", "", _tab(pr, "比较", pct=()), ""]
    for u, rows in out["table"].items():
        info = out["info"][u]
        lines += [f"### 组合 · {UNIVERSE_NAMES[u]}", "",
                  f"日收益 {info['first']} 至 {info['last']}（{info['n_days']:,} 天），每周平均 {info['avg_stocks']:.0f} 只可选股票；"
                  "成本单边 10bp（选股调仓和仓位调整都算）；年化按 252 天。", "",
                  _tab(rows, "策略"), ""]
        wc = info.get("weekly_check")
        if wc:
            lines += ["第 1 步口径核对（周收益、52 期年化；不加波动率目标的策略）：" + "；".join(
                f"{spec.by_key(k).label.split('：')[0]} 年化 {100 * v['年化收益']:.1f}%、夏普 {v['夏普']:.2f}、"
                f"周换手 {100 * v['周换手']:.0f}%" for k, v in wc.items()), ""]
    if out["costs"]:
        rows = {}
        for c, d in out["costs"].items():
            for lab, v in d.items():
                rows.setdefault(lab.split("：")[0], {})[f"{c} 夏普"] = v["夏普"]
                rows[lab.split("：")[0]][f"{c} 超额"] = v["超额(vs SPY)"]
        pct = tuple(c for c in next(iter(rows.values())) if c.endswith("超额"))
        lines += ["### 成本敏感性（完整股票池；超额 = 相对 SPY 的年化超额）", "", _tab(rows, "策略", pct=pct), ""]
    if out["subperiods"]:
        lines += ["### 分时段（完整股票池，扣 10bp）", ""]
        for name, d in out["subperiods"].items():
            rows = {lab.split("：")[0]: {k: v[k] for k in ("年化收益", "夏普", "最大回撤", "超额(vs SPY)")}
                    for lab, v in d.items()}
            lines += [f"**{name}**", "", _tab(rows, "策略"), ""]
    return lines


def t4_section(t4: dict, title: str) -> list[str]:
    lines = [f"## {title}", "", f"业绩公告 {t4['n']:,} 份（可用日 {t4['first']} 至 {t4['last']}，CAR[1,5] 完整的）。", ""]
    for v, q in t4["quintiles"].items():
        df = pd.DataFrame(q)
        df = df[["day0", "car_1_5", "n", "score_mean"]].rename(columns={"day0": "第 0 天", "car_1_5": "CAR[1,5]",
                                                                       "n": "公告数", "score_mean": "平均分"})
        txt = df.copy().astype(object)
        for i in df.index:
            for c in ("第 0 天", "CAR[1,5]"):
                val = df.loc[i, c]
                txt.loc[i, c] = "" if pd.isna(val) else (f"{val:.2f}" if str(i).startswith("t ") else f"{100 * val:.2f}%")
            txt.loc[i, "公告数"] = "" if pd.isna(df.loc[i, "公告数"]) else f"{int(df.loc[i, '公告数']):,}"
            txt.loc[i, "平均分"] = "" if pd.isna(df.loc[i, "平均分"]) else f"{df.loc[i, '平均分']:.3f}"
        txt.index.name = "组"
        lines += [f"**Qwen 7B {v}**", "", fmt_table(txt), ""]
    cmp = {k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in t4["compare"].items()}
    lines += ["**原文 vs 匿名化**", "", "| 指标 | 值 |", "|---|---|"] + [f"| {k} | {v} |" for k, v in cmp.items()] + [""]
    return lines


def vol_section(v: dict, title: str) -> list[str]:
    rows = v["table"]
    pct = ("MSE 相对 HAR", "QLIKE 相对 HAR")
    return [f"## {title}", "", f"{v['first']} 至 {v['last']}，{v['n']:,} 个交易日（相对 HAR：正数 = 更好；DM t > 0 = 显著好于 HAR）。",
            "", _tab(rows, "预测", pct=pct, digits=4), ""]


def to_json(out: dict) -> dict:
    """去掉日收益序列，只留表格数字。"""
    return {k: v for k, v in out.items() if k != "daily"}


def dump(obj) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False, default=lambda o: None if o is None or (
        isinstance(o, float) and np.isnan(o)) else (float(o) if np.isscalar(o) else str(o)))
