"""T5：事件研究。

对每份公告（时间点见 :mod:`text.align`）：

* **第 0 天**（反应日 r）：r−1 日收盘到 r 日收盘的超额收益（个股 − SPY）。不能交易，
  只看市场在我们入场前已经反应了多少。
* **入场前累计**：r−1 日收盘到可用日 a 收盘的超额收益（盘前公告时比第 0 天多一天）。
* **CAR[1,5]**：可用日 a 收盘买入，持有到 a+5 日收盘：
  (P[a+5]/P[a] − 1) − (SPY[a+5]/SPY[a] − 1)。这是能交易的部分。

按情绪分分 5 组（全样本的分位数），报告每组的平均值、最高组减最低组和 t 统计量。
t 统计量给两种：Welch（把公告当作独立样本）；按周聚类（同一周的公告先在组内平均，
再对每周的「最高组 − 最低组」做 t 检验），后者考虑了财报季里公告扎堆的相关性，更保守。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from text import config as tcfg


def event_returns(events: pd.DataFrame, adj: pd.DataFrame, spy: pd.Series,
                  window: int = tcfg.EVENT_WINDOW, path: tuple[int, int] = (-5, 10)) -> pd.DataFrame:
    """每个事件的 day0、pre_entry、car_1_5，以及围绕反应日的逐日累计超额收益路径。

    ``adj`` 是日期 × 股票的复权收盘价（第 1 步的 ``panel.adj_close``，开发期），
    ``spy`` 是同一日历上的 SPY 复权收盘价。超出价格范围的事件得到 NaN。
    """
    cal = adj.index
    tick = adj.columns
    e = events[events["ticker"].isin(tick)].copy()
    r = cal.get_indexer(e["reaction_date"])
    a = cal.get_indexer(e["available_date"])
    j = tick.get_indexer(e["ticker"])
    P = adj.to_numpy(dtype=float)
    S = spy.reindex(cal).to_numpy(dtype=float)
    n = len(cal)

    def px(rows, cols=None):
        rows = np.asarray(rows)
        ok = (rows >= 0) & (rows < n) & (r >= 0) & (a >= 0)
        rr = np.clip(rows, 0, n - 1)
        v = P[rr, j] if cols is None else S[rr]
        return np.where(ok, v, np.nan)

    def spx(rows):
        return px(rows, cols="spy")

    def xret(i0, i1):
        return (px(i1) / px(i0) - 1) - (spx(i1) / spx(i0) - 1)

    e["day0"] = xret(r - 1, r)
    e["pre_entry"] = xret(r - 1, a)
    e["car_1_5"] = xret(a, a + window)
    # 路径：从第 path[0] 天的前一个收盘开始累计（第 path[0]−1 天收盘 = 0）
    base = r + path[0] - 1
    for k in range(path[0], path[1] + 1):
        e[f"cum_{k}"] = xret(base, r + k)
    return e


def assign_groups(score: pd.Series, n_groups: int = tcfg.N_GROUPS) -> pd.Series:
    """按全样本分位数分组：1 = 最低组，n = 最高组。打平的分数按出现顺序拆开。"""
    r = score.rank(method="first")
    return pd.Series(np.ceil(r / len(r) * n_groups).clip(1, n_groups).astype(int), index=score.index)


def _welch(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    return float((a.mean() - b.mean()) / se) if se > 0 else np.nan


def _week_clustered(df: pd.DataFrame, col: str, n_groups: int) -> tuple[float, float, int]:
    wk = df["available_date"].dt.to_period("W")
    g = df.groupby([wk, "group"])[col].mean().unstack()
    if 1 not in g or n_groups not in g:
        return np.nan, np.nan, 0
    d = (g[n_groups] - g[1]).dropna()
    if len(d) < 3:
        return np.nan, np.nan, len(d)
    return float(d.mean()), float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))), len(d)


def quintile_table(ev: pd.DataFrame, cols=("day0", "pre_entry", "car_1_5"),
                   n_groups: int = tcfg.N_GROUPS) -> pd.DataFrame:
    """每组的平均超额收益和公告数，最后两行是「最高 − 最低」及其 t 统计量。"""
    ev = ev.dropna(subset=["car_1_5"]).copy()
    ev["group"] = assign_groups(ev["score"], n_groups)
    tab = ev.groupby("group")[list(cols)].mean()
    tab["n"] = ev.groupby("group").size()
    tab["score_mean"] = ev.groupby("group")["score"].mean()
    tab.index = [f"Q{i}" for i in tab.index]
    hi, lo = ev[ev["group"] == n_groups], ev[ev["group"] == 1]
    diff = {c: hi[c].mean() - lo[c].mean() for c in cols}
    tw = {c: _welch(hi[c].to_numpy(), lo[c].to_numpy()) for c in cols}
    tc = {c: _week_clustered(ev, c, n_groups)[1] for c in cols}
    tab.loc[f"Q{n_groups}−Q1"] = {**diff, "n": len(hi) + len(lo)}
    tab.loc["t (Welch)"] = tw
    tab.loc["t (按周聚类)"] = tc
    return tab


def path_by_group(ev: pd.DataFrame, n_groups: int = tcfg.N_GROUPS) -> pd.DataFrame:
    """各组围绕反应日的平均累计超额收益路径（列 = 相对天数）。"""
    ev = ev.dropna(subset=["car_1_5"]).copy()
    ev["group"] = assign_groups(ev["score"], n_groups)
    cols = sorted([c for c in ev.columns if c.startswith("cum_")], key=lambda c: int(c[4:]))
    p = ev.groupby("group")[cols].mean()
    p.columns = [int(c[4:]) for c in cols]
    return p
