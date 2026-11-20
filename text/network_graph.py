"""N1：由年报向量构建公司关联网络（余弦相似度最高的 ``TOP_K`` 家）。

两种用法：

* **年度网络**（:func:`annual_network`，N1 检查用）：第 Y 年提交的全部 10-K，每家公司取当年最后一份，
  两两算余弦相似度，每家公司保留最相近的 10 家。
* **时点网络**（:func:`pit_networks`，N2 交易用）：同样的向量和同样的 top-10 规则，但第 t 天只用
  **可用日 ≤ t** 的年报（每家公司取当时最新的一份，超过 ``STALE_DAYS`` 天的旧向量不用）。
  每当有新年报变成可用（或旧向量过期），就重算一次相似度矩阵；两次之间网络不变。
  所以第 Y 年的 10-K 只从它的可用日（接收时间之后的下一个交易日收盘）起影响网络，
  年度网络里「同一年其他公司还没交年报」的问题在这里不存在。

公司的单位是 CIK（GOOGL/GOOG 是同一家公司，不会互为近邻）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from text import network_config as ncfg


def top_k(vec: np.ndarray, k: int = ncfg.TOP_K) -> tuple[np.ndarray, np.ndarray]:
    """每行最相近的 k 行（不含自己）。``vec`` 需要已经 L2 归一化。

    返回 (近邻行号 n×k，相似度 n×k)，按相似度从高到低排。并列时按行号（固定、可复现）。
    """
    n = len(vec)
    k = min(k, n - 1)
    if k <= 0:
        return np.zeros((n, 0), int), np.zeros((n, 0))
    sim = vec @ vec.T
    np.fill_diagonal(sim, -np.inf)
    part = np.argpartition(-sim, k - 1, axis=1)[:, :k]
    ps = np.take_along_axis(sim, part, axis=1)
    order = np.lexsort((part, -ps), axis=1)
    nb = np.take_along_axis(part, order, axis=1)
    return nb, np.take_along_axis(sim, nb, axis=1)


def latest_per_cik(idx: pd.DataFrame, asof: pd.Timestamp, stale_days: int = ncfg.STALE_DAYS) -> pd.Series:
    """第 ``asof`` 天每家公司可用的最新一份年报的行号（index = cik）。"""
    a = idx["available_date"]
    ok = (a <= asof) & (a > asof - pd.Timedelta(days=stale_days))
    sub = idx[ok]
    if sub.empty:
        return pd.Series(dtype=int)
    last = sub.sort_values(["available_date", "acceptance_et"]).groupby("cik").tail(1)
    return pd.Series(last.index.to_numpy(), index=last["cik"].to_numpy()).sort_index()


def neighbors_table(ciks: np.ndarray, vec: np.ndarray, k: int = ncfg.TOP_K) -> pd.DataFrame:
    nb, sim = top_k(vec, k)
    kk = nb.shape[1]
    return pd.DataFrame({"cik": np.repeat(ciks, kk), "rank": np.tile(np.arange(1, kk + 1), len(ciks)),
                         "nbr": ciks[nb.ravel()], "sim": sim.ravel()})


def annual_network(idx: pd.DataFrame, vec: np.ndarray, year: int, k: int = ncfg.TOP_K) -> pd.DataFrame:
    """第 ``year`` 年提交的 10-K 构成的年度网络（每家公司取当年最后一份）。``idx`` 的行与 ``vec`` 的行一一对应。"""
    idx = idx.reset_index(drop=True)
    fy = pd.to_datetime(idx["filing_date"]).dt.year
    sub = idx[fy == year].sort_values("acceptance_et").groupby("cik").tail(1).sort_values("cik")
    return neighbors_table(sub["cik"].to_numpy(), vec[sub.index.to_numpy()], k)


def change_dates(idx: pd.DataFrame, calendar: pd.DatetimeIndex, stale_days: int = ncfg.STALE_DAYS) -> pd.DatetimeIndex:
    """网络可能变化的交易日：有年报变成可用的日子，以及有旧向量过期之后的第一个交易日。"""
    cal = pd.DatetimeIndex(calendar)
    avail = pd.DatetimeIndex(idx["available_date"].dropna().unique())
    expire = pd.DatetimeIndex(idx["available_date"].dropna().unique()) + pd.Timedelta(days=stale_days)
    pos = np.searchsorted(cal, expire, side="left")
    exp_days = cal[pos[pos < len(cal)]]
    return avail.union(exp_days).intersection(cal).sort_values()


def pit_networks(idx: pd.DataFrame, vec: np.ndarray, calendar: pd.DatetimeIndex,
                 k: int = ncfg.TOP_K, stale_days: int = ncfg.STALE_DAYS) -> dict[pd.Timestamp, pd.DataFrame]:
    """时点网络：{生效日: 近邻表}。近邻表从生效日（含）起用到下一个生效日（不含）。

    ``idx`` 的行与 ``vec`` 的行一一对应（按位置）。
    """
    idx = idx.reset_index(drop=True)
    out, prev_rows = {}, None
    for d in change_dates(idx, calendar, stale_days):
        rows = latest_per_cik(idx, d, stale_days)
        key = tuple(rows.to_numpy())
        if key == prev_rows or len(rows) < 2:
            continue
        prev_rows = key
        out[d] = neighbors_table(rows.index.to_numpy(), vec[rows.to_numpy()], k)
    return out


def random_vectors(n: int, dim: int, seed: int) -> np.ndarray:
    """安慰剂：每份年报换成一个随机方向的向量（同样的可用日、同样的更新节奏，近邻完全随机）。"""
    v = np.random.default_rng(seed).normal(size=(n, dim)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)
