"""收尾步骤的数据入口：开发期和保留集分开，保留集要显式解锁才能读。

* ``load_bundle("dev")``：只读 ``HOLDOUT_START`` 之前的价格（``load_panel()`` 默认）、
  之前的 VIX、之前可用的公告打分（读 parquet 时就按 accession 过滤，保留集的打分行根本不进内存）。
* ``load_bundle("holdout")``：读全部数据，测试期只取 ``HOLDOUT_START`` 之后。必须先调用
  :func:`unlock_holdout`，传入 ``CONFIRM_TOKEN``；只有 ``capstone.run_holdout`` 会这样做。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

import config
from capstone import spec
from cv import walk_forward_splits
from data.universe import in_index_mask, load_constituents
from pipeline import Dataset, build_dataset

CONFIRM_TOKEN = "RUN-HOLDOUT-ONCE"


class HoldoutLocked(RuntimeError):
    """没有解锁就试图读保留集。"""


_STATE = {"unlocked": False}


def unlock_holdout(token: str) -> None:
    if token != CONFIRM_TOKEN:
        raise HoldoutLocked("确认参数不对，保留集保持锁定")
    _STATE["unlocked"] = True


def lock_holdout() -> None:
    _STATE["unlocked"] = False


def holdout_unlocked() -> bool:
    return _STATE["unlocked"]


def _require_unlocked(what: str) -> None:
    if not _STATE["unlocked"]:
        raise HoldoutLocked(f"保留集是锁定的：{what} 需要先 unlock_holdout()（只有 capstone.run_holdout 会做）")


@dataclass
class Bundle:
    """一个时期（开发期 / 保留集 / 测试用的合成数据）的全部输入。"""

    period: str                          # "dev" | "holdout" | 其他（合成数据）
    ds: Dataset
    holdout_start: pd.Timestamp
    train_years: int = spec.TRAIN_YEARS
    constituents: pd.DataFrame | None = None
    splits: list = field(default=None)
    cache_dir: Path | None = None        # 预测缓存目录；None = 不缓存

    def __post_init__(self):
        if self.splits is None:
            dates = self.ds.model_dates
            if self.is_holdout:
                self.splits = walk_forward_splits(dates, train_years=self.train_years,
                                                  test_start=self.holdout_start, test_end=None)
            else:
                self.splits = walk_forward_splits(dates, train_years=self.train_years,
                                                  test_end=self.holdout_start)

    @property
    def is_holdout(self) -> bool:
        return self.period == "holdout" or self.period.endswith("_holdout")

    @property
    def test_dates(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(sorted(set().union(*[set(te) for _, te in self.splits])))

    # ------------------------------------------------------------------
    # 股票池变体（幸存者偏差修正）
    # ------------------------------------------------------------------
    def universe(self, kind: str | None) -> pd.DataFrame | None:
        """None = 第 1 步的股票池（当前成分股）；"pit" = 纳入指数之后才能买；
        "drop" = 保留集期间新纳入的股票整段去掉。"""
        if kind is None:
            return None
        cons = self.constituents if self.constituents is not None else load_constituents()
        if kind == "pit":
            return in_index_mask(self.ds.panel, cons)
        if kind == "drop":
            added = pd.to_datetime(cons.set_index("ticker")["date_added"])
            late = added.index[added >= self.holdout_start]
            m = self.ds.mask.copy()
            m.loc[:, m.columns.isin(late)] = False
            return m
        raise ValueError(kind)

    def holdout_additions(self) -> list[str]:
        cons = self.constituents if self.constituents is not None else load_constituents()
        added = pd.to_datetime(cons["date_added"])
        return sorted(cons.loc[added >= self.holdout_start, "ticker"])


def load_bundle(period: str) -> Bundle:
    """真实数据。``period`` = "dev" 或 "holdout"。"""
    if period == "dev":
        ds = build_dataset(include_holdout=False)
        assert ds.panel.dates.max() < config.HOLDOUT_START
        cache = config.RESULTS_DIR / "preds"
    elif period == "holdout":
        _require_unlocked("load_bundle('holdout')")
        ds = build_dataset(include_holdout=True)
        cache = config.RESULTS_DIR / "preds"
    else:
        raise ValueError(period)
    return Bundle(period, ds, config.HOLDOUT_START, constituents=load_constituents(), cache_dir=cache)


# ----------------------------------------------------------------------------
# 第 4 步的公告和打分
# ----------------------------------------------------------------------------
def load_filings(bundle: Bundle) -> pd.DataFrame:
    """公告表（只有元数据，不含打分）。开发期只留 available_date < HOLDOUT_START 的。"""
    from text import config as tcfg
    f = pd.read_parquet(tcfg.FILINGS_TABLE)
    if not bundle.is_holdout:
        f = f[f["available_date"] < bundle.holdout_start]
    return f


def load_scores(bundle: Bundle, dirname: str, accessions) -> pd.DataFrame:
    """读一个打分版本，只读 ``accessions`` 里的公告（parquet 过滤，其余行不进内存）。

    按 accession 去重（每份只留最早打分的一行），和 ``text.store.load_version`` 相同。
    """
    from text import config as tcfg
    if bundle.is_holdout:
        _require_unlocked("读保留集期间的打分")
    acc = list(pd.unique(pd.Series(list(accessions), dtype=str)))
    d = Path(tcfg.SCORES_DIR) / dirname
    parts = sorted(d.glob("part-*.parquet"))
    if not parts:
        raise FileNotFoundError(f"{d} 下没有打分分块")
    df = pd.concat([pd.read_parquet(p, filters=[("accession", "in", acc)]) for p in parts], ignore_index=True)
    if "scored_at" in df:
        df = df.sort_values("scored_at", kind="stable")
    df = df.drop_duplicates("accession", keep="first").sort_index().reset_index(drop=True)
    if "score" not in df.columns and "sentiment" in df.columns:
        df["score"] = df["sentiment"]
    if not bundle.is_holdout:
        assert set(df["accession"]) <= set(acc)
    return df


def qwen_events(bundle: Bundle, dirname: str) -> pd.DataFrame:
    """第 4 步 T6 的事件表（ticker, accession, available_date, reaction_date, is_earnings, score）。"""
    from text.features import event_table
    f = load_filings(bundle)
    ev = event_table(load_scores(bundle, dirname, f["accession"]), f)
    from text import config as tcfg
    ev = ev[ev["available_date"] >= pd.Timestamp(tcfg.EDGAR_START)]
    if not bundle.is_holdout:
        ev = ev[ev["available_date"] < bundle.holdout_start]
        assert ev["available_date"].max() < config.HOLDOUT_START
    return ev.reset_index(drop=True)
