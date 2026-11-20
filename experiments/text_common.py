"""第 4 步实验脚本的公共函数。"""
from __future__ import annotations

import pandas as pd

import config
from text import config as tcfg
from text.store import list_versions, load_version

FIG_DIR = config.FIGURES_DIR
RES_DIR = config.RESULTS_DIR
QWEN_PROMPT = "qwen-v2"   # T2、T4–T6 只用 qwen-v2；v1 只留作记录
MIN_LLM_DOCS = 1000       # 少于这个份数的版本是 Mac 上的格式验证小样本，不进实验


def filings() -> pd.DataFrame:
    return pd.read_parquet(tcfg.FILINGS_TABLE)


def find_version(model: str, variant: str = "raw", prompt_prefix: str | None = None,
                 min_n: int = 1) -> str | None:
    """某个模型 / 变体最新建的打分版本目录名（没有则 None）。"""
    v = list_versions()
    if v.empty:
        return None
    v = v[(v["model"] == model) & (v["variant"] == variant) & (v["n"] >= min_n)]
    if prompt_prefix:
        v = v[v["prompt_version"].str.startswith(prompt_prefix)]
    return v.sort_values("created")["dir"].iloc[-1] if len(v) else None


def scores(dirname: str) -> pd.DataFrame:
    """按 accession 去重后的打分结果；Qwen 的总分 ``sentiment``（= tone_score）另存一列 ``score``。"""
    df = load_version(dirname)
    if "score" not in df.columns and "sentiment" in df.columns:
        df["score"] = df["sentiment"]
    return df


def llm_versions() -> list[tuple[str, str, str | None]]:
    """qwen-v2 的全量打分版本：[(模型, raw 目录, anon 目录或 None)]。"""
    v = list_versions()
    if v.empty:
        return []
    out = []
    for m in sorted(v.loc[v["model"].str.startswith("Qwen/"), "model"].unique()):
        out.append((m, find_version(m, "raw", QWEN_PROMPT, MIN_LLM_DOCS),
                    find_version(m, "anon", QWEN_PROMPT, MIN_LLM_DOCS)))
    return [o for o in out if o[1]]


def dev_only(df: pd.DataFrame, col: str = "available_date") -> pd.DataFrame:
    """只保留保留集之前（开发期）的公告。"""
    return df[(df[col] < config.HOLDOUT_START) & (df[col] >= pd.Timestamp(tcfg.EDGAR_START))]


def cutoff_label(dates: pd.Series, model: str, which: str = "cutoff_max") -> pd.Series:
    c = tcfg.MODEL_CUTOFFS[model][which]
    return pd.Series(["截止前" if d < c else "截止后" for d in dates], index=dates.index)


def pct(v, d=2):
    return "" if pd.isna(v) else f"{100 * v:.{d}f}%"
