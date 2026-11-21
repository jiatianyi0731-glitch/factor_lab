"""收尾步骤的预先登记设定（阶段 A 定死；阶段 B 运行保留集时一个字都不许改）。

这里的每个数字都来自第 1–5 步**开发期**的结论（理由写在 ``capstone/PREREGISTRATION.md``），
在开发期跑主策略和变体**之前**就写好了。``run_holdout`` 运行前会核对 :func:`spec_hash`
和 ``run_holdout.FROZEN_SPEC_HASH`` 一致，改了任何设定都会拒绝运行（测试里也会失败）。
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

import config


@dataclass(frozen=True)
class Strategy:
    """一个完整的策略：选股（第 1 步）+ 调仓频率 + 可选的波动率目标（第 2 步）。"""

    key: str
    label: str
    model: str = "lgbm"            # 第 1 步的模型（models.LGBMModel，参数见 config.LGBM_PARAMS）
    features: str = "price"        # "price" = 第 1 步 8 个价格特征；"price+qwen_raw" = 再加第 4 步 Qwen 情绪 3 列
    top_frac: float = config.TOP_FRAC  # 买入预测前 10%，等权，只做多
    every: int = 2                 # 每几周调仓一次（2 = 每两周）
    buffer_frac: float | None = None
    vol_target: float | None = 0.15  # 年化目标波动率；None = 不加波动率目标
    vol_forecast: str = "ewma"     # 持仓篮子的 EWMA（λ=0.94）事前波动率
    band: float = 0.05             # 仓位变化 < 5 个百分点不调
    max_weight: float = 1.0        # 不加杠杆


# ----------------------------------------------------------------------------
# 主策略（只有一个）和次要变体（不超过 4 个）
# ----------------------------------------------------------------------------
MAIN = Strategy(
    key="main",
    label="主策略：LightGBM · 每两周调仓 · 波动率目标 15%（EWMA）",
)

VARIANTS = (
    Strategy(key="v1_step1_weekly", label="变体 1：第 1 步原始设定（LightGBM · 每周 · 不加波动率目标）",
             every=1, vol_target=None),
    Strategy(key="v2_no_voltarget", label="变体 2：主策略不加波动率目标（LightGBM · 每两周）",
             vol_target=None),
    Strategy(key="v3_plus_qwen", label="变体 3：主策略 + Qwen 7B 情绪（原文版，3 列）",
             features="price+qwen_raw"),
)

STRATEGIES = (MAIN,) + VARIANTS

# ----------------------------------------------------------------------------
# 公共设定
# ----------------------------------------------------------------------------
TRAIN_YEARS = 5                  # 和第 1 步、config.HOLDOUT_TRAIN_YEARS 相同
COST_BPS = 10.0                  # 主结果：单边 10bp（选股调仓和波动率目标的仓位调整都按这个算）
COST_GRID_BPS = (0.0, 10.0, 20.0, 30.0)  # 成本敏感性
BENCH_VOL_TARGET = 0.15          # 对照：SPY 加同样的波动率目标（SPY 自身的 EWMA 预测）

# 第 4 步 Qwen 打分版本（data/cache/text_scores/ 下的目录名）
QWEN_RAW = "Qwen_Qwen2.5-7B-Instruct__a09a35458c__qwen-v2-nf4__raw"
QWEN_ANON = "Qwen_Qwen2.5-7B-Instruct__a09a35458c__qwen-v2-nf4__anon"

# 幸存者偏差修正（只评估）：
#   "pit"  = 每只股票只在 date_added（纳入指数日）之后才能买（data.universe.in_index_mask，和第 1 步相同）
#   "drop" = 保留集期间新纳入指数的股票整段去掉（只在保留集报告）
SURVIVORSHIP = ("pit", "drop")

# 保留集上的次要分析（只评估，不进策略）
SECONDARY = (
    "t4_post_cutoff_event_study",  # Qwen 原文 vs 匿名化：第 0 天、CAR[1,5]、两版差异
    "survivorship",                # 上面的 pit / drop
    "spy_vol_forecast_eval",       # 第 2 步 README 留给保留集的：SPY 波动率预测（含 HAR + LightGBM 残差）
)


def spec_dict() -> dict:
    """所有预先登记的设定（用于哈希和写进结果文件）。"""
    return {
        "holdout_start": str(config.HOLDOUT_START.date()),
        "strategies": [asdict(s) for s in STRATEGIES],
        "train_years": TRAIN_YEARS, "test_months": config.TEST_MONTHS, "embargo_days": config.EMBARGO_DAYS,
        "horizon": config.HORIZON, "seed": config.SEED, "lgbm_params": config.LGBM_PARAMS,
        "lgbm_max_rounds": config.LGBM_MAX_ROUNDS, "lgbm_early_stopping": config.LGBM_EARLY_STOPPING,
        "valid_frac": config.VALID_FRAC,
        "cost_bps": COST_BPS, "cost_grid_bps": list(COST_GRID_BPS), "bench_vol_target": BENCH_VOL_TARGET,
        "qwen_raw": QWEN_RAW, "qwen_anon": QWEN_ANON,
        "survivorship": list(SURVIVORSHIP), "secondary": list(SECONDARY),
    }


def spec_hash() -> str:
    """设定的 SHA-256（前 16 位）。"""
    blob = json.dumps(spec_dict(), sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def by_key(key: str) -> Strategy:
    for s in STRATEGIES:
        if s.key == key:
            return s
    raise KeyError(key)
