"""T6：把逐篇的情绪分变成每只股票每天的特征。

步骤：

1. **事件表**：每份公告一行（ticker, available_date, score）。一个 CIK 对应多个代码
   （GOOGL/GOOG）时，每个代码各一行。
2. **去中心化**：每篇的分数减去「可用日之前 ``CENTER_WINDOW`` 个交易日内（含当天）
   所有已可用公告」的平均分。只用当时已有的公告，没有未来数据。这样「没有公告」
   的 0 就真的是中性（新闻稿整体偏正面，不去中心化的话 0 会比平均水平差）。
3. **指数衰减加权和**：S_t = decay · S_{t−1} + Σ(第 t 天可用的去中心化分数)，
   decay = 0.5^(1/半衰期)。公告在它的可用日当天收盘时进入特征。
4. **横截面排名**：每天在股票池内排名到 (0, 1)。没有公告的股票 S = 0，排在中间（中性）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from features import cross_sectional_rank
from text import config as tcfg


def event_table(scores: pd.DataFrame, filings: pd.DataFrame, score_col: str = "score") -> pd.DataFrame:
    """打分结果 + 公告表 → 事件表（ticker, accession, available_date, reaction_date, is_earnings, score）。"""
    f = filings[["accession", "tickers", "available_date", "reaction_date", "is_earnings",
                 "acceptance_et"]].merge(scores[["accession", score_col]], on="accession", how="inner")
    f = f.rename(columns={score_col: "score"})
    f["ticker"] = f["tickers"].str.split(",")
    f = f.explode("ticker").drop(columns="tickers")
    return f.dropna(subset=["score", "available_date"]).reset_index(drop=True)


def center_scores(events: pd.DataFrame, calendar: pd.DatetimeIndex,
                  window: int = tcfg.CENTER_WINDOW) -> pd.Series:
    """每篇分数减去过去 ``window`` 个交易日（含可用日当天）内所有可用公告的平均分。

    按 accession 去重后计算（同一份公告的多个代码只算一次）。
    """
    cal = pd.DatetimeIndex(calendar)
    e = events.drop_duplicates("accession")[["accession", "available_date", "score"]].copy()
    e["pos"] = cal.searchsorted(e["available_date"])
    e = e.sort_values("pos")
    pos, sc = e["pos"].to_numpy(), e["score"].to_numpy(dtype=float)
    csum = np.concatenate([[0.0], np.cumsum(sc)])
    hi = np.searchsorted(pos, pos, side="right")          # 可用日 <= 当天的都算
    lo = np.searchsorted(pos, pos - window, side="right")  # 可用日 > 当天 − window
    mean = (csum[hi] - csum[lo]) / np.maximum(hi - lo, 1)
    centered = pd.Series(sc - mean, index=e["accession"].to_numpy())
    return events["accession"].map(centered)


def decayed_sum(events: pd.DataFrame, calendar: pd.DatetimeIndex, tickers,
                half_life: float, value_col: str = "centered") -> pd.DataFrame:
    """日期 × 股票的指数衰减加权和。``events`` 需要 ticker, available_date 和 ``value_col``。"""
    cal = pd.DatetimeIndex(calendar)
    tickers = pd.Index(tickers)
    e = events[events["ticker"].isin(tickers) & events["available_date"].isin(cal)]
    x = np.zeros((len(cal), len(tickers)))
    np.add.at(x, (cal.get_indexer(e["available_date"]), tickers.get_indexer(e["ticker"])),
              e[value_col].to_numpy(dtype=float))
    decay = 0.5 ** (1.0 / half_life)
    s = np.zeros_like(x)
    acc = np.zeros(len(tickers))
    for t in range(len(cal)):
        acc = acc * decay + x[t]
        s[t] = acc
    return pd.DataFrame(s, index=cal, columns=tickers)


def sentiment_features(events: pd.DataFrame, calendar: pd.DatetimeIndex, mask: pd.DataFrame,
                       half_lives=tcfg.HALF_LIVES, prefix: str = "sent",
                       center_window: int = tcfg.CENTER_WINDOW) -> pd.DataFrame:
    """(date, ticker) × [sent_h10, sent_h20, sent_h60]：去中心化 → 衰减加权和 → 横截面排名。

    ``mask`` 是股票池（第 1 步的 ``ds.mask``），只在池内排名；返回的索引和
    ``build_features`` 的 ``X`` 一致（只保留池内的行），可以直接 ``X.join``。
    """
    e = events.copy()
    e["centered"] = center_scores(e, calendar, center_window)
    cols = {}
    for h in half_lives:
        wide = decayed_sum(e, calendar, mask.columns, h)
        wide = wide.reindex(index=mask.index, columns=mask.columns)
        cols[f"{prefix}_h{h}"] = cross_sectional_rank(wide, mask)
    out = pd.concat({k: v.stack() for k, v in cols.items()}, axis=1).dropna(how="all")
    out.index.names = ["date", "ticker"]
    return out


def shuffle_scores(events: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """安慰剂：把分数在公告之间随机打乱（同一份公告的多个代码保持一致）。"""
    rng = np.random.default_rng(seed)
    u = events.drop_duplicates("accession")[["accession", "score"]]
    perm = pd.Series(rng.permutation(u["score"].to_numpy()), index=u["accession"].to_numpy())
    out = events.copy()
    out["score"] = out["accession"].map(perm)
    return out
