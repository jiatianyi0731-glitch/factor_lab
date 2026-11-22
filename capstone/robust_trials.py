"""评审后的稳健性补充 B 的输入：开发期「试验族」的日收益。

能从缓存的预测完整复现日收益的组合层试验，全部按收尾的同一套引擎（``capstone.engine.run_strategy``，
收盘成交、单边 10bp）重算：

* 预测（13 组，``experiments/results/preds/``，不含安慰剂 random / shuf / rnd）：
  第 1 步 LightGBM、岭回归 × 训练窗口 3 / 5 / 8 年，动量；第 4 步 LightGBM + FinBERT / Qwen 原文 / Qwen 匿名化；
  第 5 步 LightGBM + 行业 / 关联网络 / 两者；
* 调仓：每周、每两周、每周 + 缓冲区（第 1 步 S6 的三种）；
* 仓位层：不加、波动率目标 12%、15%（第 2 步 V5 的两个目标，EWMA 篮子预测）。

共 13 × 3 × 3 = 117 个试验。只用开发期数据（``load_bundle("dev")``）。结果缓存在
``data/cache/robust_trials_{full,pit}.parquet``（不进仓库，可重算）。

    .venv/bin/python -m capstone.robust_trials
"""
from __future__ import annotations

import dataclasses

import pandas as pd

import config
from capstone import engine, spec

PREDS = {
    "s1_lgbm_ty5": "lgbm_ty5", "s1_lgbm_ty3": "lgbm_ty3", "s1_lgbm_ty8": "lgbm_ty8",
    "s1_ridge_ty5": "ridge_ty5", "s1_ridge_ty3": "ridge_ty3", "s1_ridge_ty8": "ridge_ty8",
    "s1_momentum": "momentum_ty5",
    "s4_finbert": "text_lgbm_sent__ProsusAI_finbert__0bc2ac10dd__fb-v1-s200-t128__raw",
    "s4_qwen_raw": f"text_lgbm_sent__{spec.QWEN_RAW}",
    "s4_qwen_anon": f"text_lgbm_sent__{spec.QWEN_ANON}",
    "s5_gics": "text_n2__gics__bge-small-en-v1.5@5c38ec7c__w300x40",
    "s5_net": "text_n2__net__bge-small-en-v1.5@5c38ec7c__w300x40",
    "s5_net_gics": "text_n2__net_gics__bge-small-en-v1.5@5c38ec7c__w300x40",
}
REBAL = {"w1": dict(every=1, buffer_frac=None), "w2": dict(every=2, buffer_frac=None),
         "buf": dict(every=1, buffer_frac=config.BUFFER_FRAC)}
OVERLAY = {"none": None, "vt12": 0.12, "vt15": 0.15}

# 预先登记的 4 个策略在试验族里的名字
PREREG = {"main": "s1_lgbm_ty5|w2|vt15", "v1_step1_weekly": "s1_lgbm_ty5|w1|none",
          "v2_no_voltarget": "s1_lgbm_ty5|w2|none", "v3_plus_qwen": "s4_qwen_raw|w2|vt15"}


def cache_path(tag: str):
    return config.CACHE_DIR / f"robust_trials_{tag}.parquet"


def trial_strategies():
    for pk in PREDS:
        for rk, rb in REBAL.items():
            for ok, vt in OVERLAY.items():
                s = dataclasses.replace(spec.MAIN, key=f"{pk}|{rk}|{ok}", label=f"{pk}|{rk}|{ok}",
                                        vol_target=vt, **rb)
                yield pk, s


def build(universes=(None, "pit"), verbose=True) -> dict:
    from capstone.data import holdout_unlocked, load_bundle
    assert not holdout_unlocked()
    b = load_bundle("dev")
    preds = {pk: pd.read_parquet(config.RESULTS_DIR / "preds" / f"{f}.parquet")["pred"] for pk, f in PREDS.items()}
    out = {}
    for u in universes:
        uni = b.universe(u)
        cols = {}
        for pk, s in trial_strategies():
            cols[s.key] = engine.run_strategy(b, s, preds[pk], universe=uni).daily
            if verbose:
                print(u or "full", s.key, flush=True)
        df = pd.DataFrame(cols)
        df["SPY"] = engine.spy_daily(b, df.index)
        tag = u or "full"
        df.to_parquet(cache_path(tag))
        out[tag] = df
    return out


def load(tag: str) -> pd.DataFrame:
    p = cache_path(tag)
    if not p.exists():
        raise FileNotFoundError(f"{p} 不存在：先运行 .venv/bin/python -m capstone.robust_trials")
    return pd.read_parquet(p)


if __name__ == "__main__":
    build()
