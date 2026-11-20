"""N2：关联公司的领先-滞后特征（第 t 天只用 t 及以前的价格、t 时已可用的 10-K）。

对每只股票 i、窗口 w（1 周 = 5 天，1 个月 = 21 天）：

* ``R_w(t, j)`` = 股票 j 从 t−w 收盘到 t 收盘的复权收益；
* **关联收益** ``peer_w(t, i)`` = i 的关联公司（第 t 天生效的网络里的 10 家）的 ``R_w`` 等权平均，
  只对当天有收益的关联公司求平均；
* **主特征（gap）** ``gap_w = peer_w − R_w(t, i)``：关联公司涨了、自己还没涨的程度，
  也就是「减去这只股票自己同期的收益」。自身收益 ``R_w`` 本身就是第 1 步的 ``ret_1w`` / ``ret_1m``
  特征，作为对照一直留在模型里。另外也报告不减自身的 ``raw_w = peer_w`` 作参考。

**行业对照组**（:func:`gics_peer_returns`）：同 GICS 子行业的其他公司（不含自己，按 CIK 计，
GOOGL/GOOG 只算一次）的等权平均收益；子行业里只有它自己时退回到同板块的其他公司。
特征的构造方法与文本关联完全相同（gap / raw，同样的窗口和排名）。

所有特征最后在第 1 步的股票池内做横截面排名，映射到 (0, 1)（``features.cross_sectional_rank``），
缺失（网络还没建起来、关联公司都没价格）的填 0.5，也就是中性。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from features import cross_sectional_rank
from text import network_config as ncfg


def window_returns(adj: pd.DataFrame, w: int) -> pd.DataFrame:
    """t−w 收盘到 t 收盘的收益，只用 t 及以前的价格。"""
    return adj / adj.shift(w) - 1.0


def cik_tickers(idx_or_filings: pd.DataFrame, adj: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """(代表代码：cik → ticker，代码 → cik)。代表代码 = 这家公司在价格表里有数据天数最多的那只。"""
    pairs = (idx_or_filings[["cik", "tickers"]].drop_duplicates()
             .assign(ticker=lambda d: d["tickers"].str.split(",")).explode("ticker"))
    pairs = pairs[pairs["ticker"].isin(adj.columns)].drop_duplicates(["cik", "ticker"])
    cnt = adj.notna().sum()
    pairs["n"] = pairs["ticker"].map(cnt)
    rep = pairs.sort_values(["cik", "n", "ticker"], ascending=[True, False, True]).groupby("cik")["ticker"].first()
    t2c = pairs.drop_duplicates("ticker").set_index("ticker")["cik"]
    return rep, t2c


def _segments(networks: dict, dates: pd.DatetimeIndex):
    keys = sorted(networks)
    for i, d0 in enumerate(keys):
        d1 = keys[i + 1] if i + 1 < len(keys) else None
        sel = (dates >= d0) & ((dates < d1) if d1 is not None else True)
        if sel.any():
            yield networks[d0], np.flatnonzero(sel)


def network_peer_returns(R: pd.DataFrame, networks: dict, rep: pd.Series, t2c: pd.Series) -> pd.DataFrame:
    """关联公司的等权平均收益（日期 × 代码）。``networks`` 来自 :func:`text.network_graph.pit_networks`。"""
    ciks = np.asarray(sorted(rep.index))
    pos = pd.Series(np.arange(len(ciks)), index=ciks)
    Rc = R.reindex(columns=rep.reindex(ciks).to_numpy()).to_numpy()   # 日期 × cik
    have = ~np.isnan(Rc)
    R0 = np.where(have, Rc, 0.0)
    out = np.full(Rc.shape, np.nan)
    for nt, rows in _segments(networks, R.index):
        nt = nt[nt["cik"].isin(pos.index) & nt["nbr"].isin(pos.index)]
        W = np.zeros((len(ciks), len(ciks)))
        W[pos[nt["cik"]].to_numpy(), pos[nt["nbr"]].to_numpy()] = 1.0
        num = R0[rows] @ W.T
        den = have[rows].astype(float) @ W.T
        with np.errstate(invalid="ignore", divide="ignore"):
            seg = num / den
        seg[den == 0] = np.nan
        out[rows] = seg
    peer_c = pd.DataFrame(out, index=R.index, columns=ciks)
    cols = [t for t in R.columns if t in t2c.index]
    res = pd.DataFrame(np.nan, index=R.index, columns=R.columns)
    res[cols] = peer_c.reindex(columns=t2c[cols].to_numpy()).to_numpy()
    return res


def gics_peer_returns(R: pd.DataFrame, groups: pd.DataFrame, rep: pd.Series, t2c: pd.Series) -> pd.DataFrame:
    """同 GICS 子行业其他公司的等权平均收益（不含自己）；子行业里没有别的公司时用同板块。

    ``groups``：index = ticker，列 ``sub_industry``、``sector``（第 1 步的成分股快照）。
    """
    ciks = np.asarray(sorted(rep.index))
    reps = rep.reindex(ciks).to_numpy()
    Rc = R.reindex(columns=reps).to_numpy()
    have = ~np.isnan(Rc)
    R0 = np.where(have, Rc, 0.0)

    def loo(level):
        g = groups.reindex(reps)[level].to_numpy()
        codes, uniq = pd.factorize(g)
        G = np.zeros((len(ciks), len(uniq)))
        G[np.arange(len(ciks))[codes >= 0], codes[codes >= 0]] = 1.0
        s = (R0 @ G) @ G.T - R0            # 组内其他公司收益之和
        n = (have.astype(float) @ G) @ G.T - have
        with np.errstate(invalid="ignore", divide="ignore"):
            m = s / n
        m[n <= 0] = np.nan
        return m

    sub, sec = loo("sub_industry"), loo("sector")
    peer = np.where(np.isnan(sub), sec, sub)
    peer_c = pd.DataFrame(peer, index=R.index, columns=ciks)
    cols = [t for t in R.columns if t in t2c.index]
    res = pd.DataFrame(np.nan, index=R.index, columns=R.columns)
    res[cols] = peer_c.reindex(columns=t2c[cols].to_numpy()).to_numpy()
    return res


def peer_features(adj: pd.DataFrame, peer_fn, prefix: str, windows: dict = ncfg.WINDOWS,
                  kinds=("gap", "raw")) -> dict[str, pd.DataFrame]:
    """各窗口的 gap / raw 原始值（日期 × 代码，未排名）。``peer_fn(R) -> 关联平均收益``。"""
    out = {}
    for wn, w in windows.items():
        R = window_returns(adj, w)
        P = peer_fn(R)
        if "gap" in kinds:
            out[f"{prefix}_gap_{wn}"] = P - R
        if "raw" in kinds:
            out[f"{prefix}_raw_{wn}"] = P
    return out


def to_long(wide: dict[str, pd.DataFrame], mask: pd.DataFrame, index: pd.MultiIndex,
            fill: float | None = 0.5) -> pd.DataFrame:
    """排名到 (0, 1) 后转成 (date, ticker) 长表，对齐到 ``index``（通常是 ``ds.X.index``）。"""
    cols = {}
    for name, w in wide.items():
        r = cross_sectional_rank(w.reindex(index=mask.index, columns=mask.columns), mask)
        s = r.stack(future_stack=True)
        s.index.names = ["date", "ticker"]
        cols[name] = s.reindex(index)
    df = pd.DataFrame(cols, index=index)
    return df.fillna(fill) if fill is not None else df
