"""模拟盘冻结的设定：策略本身**直接引用** ``capstone/spec.py``，这里不新增任何可调参数。

* :func:`check_spec` 核对 ``spec.spec_hash()`` 是否等于收尾时预先登记的 ``fda75f5b063dfddd``，
  对不上就抛 :class:`SpecHashMismatch`，``paper.run`` 不写任何记录。
* :data:`PROTOCOL` 是前向检验本身的「规则」（起点、重训间隔、截止时间、成交假设……），
  都是事先写定、不随结果调整的常数；它的哈希也写进每条记录。
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json

import config
from capstone import spec
from vol import settings as VS
from vol.portfolio import HISTORY_DAYS

FROZEN_SPEC_HASH = "fda75f5b063dfddd"   # capstone/PREREGISTRATION.md 里登记的设定哈希


class SpecHashMismatch(RuntimeError):
    """capstone/spec.py 的设定和预先登记的不一致。"""


def check_spec() -> str:
    """返回设定哈希；和 :data:`FROZEN_SPEC_HASH` 不一致时拒绝运行。"""
    h = spec.spec_hash()
    if h != FROZEN_SPEC_HASH:
        raise SpecHashMismatch(
            f"capstone/spec.py 的设定哈希是 {h}，预先登记的是 {FROZEN_SPEC_HASH}：设定被改过，模拟盘拒绝运行")
    return h


# ----------------------------------------------------------------------------
# 跟踪的四条线（策略全部来自 spec.py）
# ----------------------------------------------------------------------------
MAIN = spec.MAIN                         # 主策略：LightGBM · 前 10% 等权 · 每两周 · 波动率目标 15%（篮子 EWMA）
V2 = spec.by_key("v2_no_voltarget")      # 变体 2：同样的选股，不加波动率目标
LINES = {
    "main": "主策略（每两周 · 波动率目标 15%）",
    "v2": "变体 2（每两周 · 不加波动率目标）",
    "spy": "SPY 买入持有",
    "spy_vt": "SPY + 波动率目标 15%",
}

# 主策略和变体 2 共用同一份选股；只支持 spec 里登记的价格特征 + LightGBM
assert MAIN.model == V2.model == "lgbm" and MAIN.features == V2.features == "price"
assert (MAIN.top_frac, MAIN.every, MAIN.buffer_frac) == (V2.top_frac, V2.every, V2.buffer_frac)
assert MAIN.vol_forecast == "ewma" and V2.vol_target is None

# ----------------------------------------------------------------------------
# 前向检验的规则（不是策略参数）
# ----------------------------------------------------------------------------
FORWARD_START = dt.date(2026, 11, 23)    # 周一。第一个调仓日 = 这天以后第一个周末交易日（2026-11-27）
DUE_TIME_ET = dt.time(17, 0)             # 美东 17:00 以后才把当天当成「已收盘、数据可用」
OPEN_TIME_ET = dt.time(9, 30)            # 「事先记录」的截止时间 = 下一个交易日美东 9:30 开盘
SNAPSHOT_FROM_ET = dt.time(16, 0)        # 这之后抓到的成分股名单算「调仓日当天收盘后」的名单
MODEL_BLOCK_MONTHS = config.TEST_MONTHS  # 每 6 个月重训一次（和预先登记的 walk-forward 一样，从起点开始滚动）
PRICE_HISTORY_YEARS = 7                  # 每次下载调仓日前 7 年的行情（5 年训练 + 1 年特征预热 + 余量）
UNIVERSE_SOURCE = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"

PROTOCOL = {
    "spec_hash": FROZEN_SPEC_HASH,
    "strategies": {"main": MAIN.key, "v2": V2.key},
    "forward_start": str(FORWARD_START),
    "first_rebalance": "第一个 >= forward_start 的周末交易日，之后每两周（隔一个周末交易日）",
    "train": {"years": spec.TRAIN_YEARS, "embargo_days": config.EMBARGO_DAYS, "horizon": config.HORIZON,
              "retrain_months": MODEL_BLOCK_MONTHS, "valid_frac": config.VALID_FRAC,
              "lgbm_params": config.LGBM_PARAMS, "seed": config.SEED},
    "portfolio": {"top_frac": MAIN.top_frac, "every": MAIN.every, "cost_bps": spec.COST_BPS,
                  "vol_target": MAIN.vol_target, "band": MAIN.band, "max_weight": MAIN.max_weight,
                  "ewma_lambda": VS.EWMA_LAMBDA, "basket_history_days": HISTORY_DAYS,
                  "bench_vol_target": spec.BENCH_VOL_TARGET},
    "tie_break": "预测相同时按 sha256(seed|日期|代码) 排序",
    "universe": "调仓日收盘后抓取的维基百科标普 500 名单；补跑时用之后最早的名单，去掉 date_added 晚于调仓日的股票",
    "delisted": "停牌或退市的持仓按最后可得价格结算，下一个调仓日照常卖出",
    "fills": {"primary": "调仓日收盘价成交（预先登记）", "secondary": "下一个交易日开盘价成交"},
    "deadline": "下一个交易日美东 09:30 开盘前写进账本才算准时",
}


def _hash(obj) -> str:
    blob = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


PROTOCOL_HASH = _hash(PROTOCOL)
