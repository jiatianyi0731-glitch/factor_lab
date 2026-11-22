"""每次运行时的标普 500 成分股名单（维基百科），按内容存快照，并记下来源和抓取时间。

* 抓取方式和 ``data/download.py`` 的 ``fetch_constituents`` 相同（同一个网址、同一个 User-Agent、
  同样的列名和 ``BRK.B -> BRK-B`` 转换），但**不会**改写 ``data/sp500_constituents.csv``。
* 快照按内容去重存在 ``paper/universe/snapshots/<sha256 前 16 位>.csv``；每次抓取（不管内容变没变）
  都在 ``paper/universe/fetch_log.jsonl`` 里追加一条，带哈希链。
* 调仓日 t 的名单（:meth:`SnapshotStore.members_asof`）：
  1. 优先用 t 收盘后（美东 16:00）到下一个交易日开盘前抓到的最早一份（准时运行时就是当天那份）；
  2. 没有的话（补跑），用之后最早的一份，并去掉 ``date_added`` 晚于 t 的股票；
     这时 t 之后才被剔除的股票找不回来，记录里会写明 ``method``；
  3. 都没有（比如这次维基百科抓取失败），用 t 之前最近的一份。
  三种情况都会去掉 ``date_added`` 晚于 t 的股票。
"""
from __future__ import annotations

import datetime as dt
import hashlib
import io
from pathlib import Path

import pandas as pd

from paper import frozen, tradingcal
from paper.ledger import Ledger

COLUMNS = ["ticker", "name", "sector", "sub_industry", "date_added"]


def fetch_wikipedia() -> pd.DataFrame:
    """抓取当前的标普 500 成分股表（只读网络，不写任何文件）。"""
    import requests

    from data.download import UA, WIKI_URL
    assert WIKI_URL == frozen.UNIVERSE_SOURCE
    html = requests.get(WIKI_URL, headers=UA, timeout=30).text
    t = pd.read_html(io.StringIO(html))[0]
    t = t.rename(columns={"Symbol": "ticker", "Security": "name", "GICS Sector": "sector",
                          "GICS Sub-Industry": "sub_industry", "Date added": "date_added"})
    t["ticker"] = t["ticker"].astype(str).str.replace(".", "-", regex=False)
    t = t[COLUMNS]
    if len(t) < 400 or t["ticker"].duplicated().any():
        raise ValueError(f"维基百科成分股表看起来不对：{len(t)} 行")
    return t


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in COLUMNS:
        if c not in df:
            df[c] = ""
    df = df[COLUMNS].astype(str).replace({"nan": ""})
    return df.sort_values("ticker").reset_index(drop=True)


class SnapshotStore:
    def __init__(self, root):
        self.dir = Path(root) / "universe"
        self.log = Ledger(self.dir / "fetch_log.jsonl")

    def record(self, df: pd.DataFrame, fetched_at: dt.datetime, source: str = frozen.UNIVERSE_SOURCE) -> dict:
        """存一份抓取结果，返回日志记录。"""
        df = _normalize(df)
        blob = df.to_csv(index=False).encode("utf-8")
        sha = hashlib.sha256(blob).hexdigest()
        rel = f"universe/snapshots/{sha[:16]}.csv"
        path = self.dir.parent / rel
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(blob)
        return self.log.append({"fetched_at": fetched_at.astimezone(tradingcal.UTC).isoformat(),
                                "source": source, "sha256": sha, "file": rel, "n": len(df)})

    def entries(self) -> list[dict]:
        return self.log.verify()

    def load(self, entry: dict) -> pd.DataFrame:
        path = self.dir.parent / entry["file"]
        blob = path.read_bytes()
        if hashlib.sha256(blob).hexdigest() != entry["sha256"]:
            raise RuntimeError(f"成分股快照 {entry['file']} 的内容和哈希对不上")
        return pd.read_csv(io.BytesIO(blob), dtype=str, keep_default_na=False)

    def members_asof(self, d) -> tuple[list[str], dict]:
        """调仓日 d 的成分股和说明（见模块说明）。"""
        d = pd.Timestamp(d).date()
        lo = tradingcal.et(d, frozen.SNAPSHOT_FROM_ET)
        hi = tradingcal.deadline(d)
        ents = [(dt.datetime.fromisoformat(e["fetched_at"]), e) for e in self.entries()]
        on_time = [x for x in ents if lo <= x[0] <= hi]
        later = [x for x in ents if x[0] > hi]
        earlier = [x for x in ents if x[0] < lo]
        if on_time:
            when, e = min(on_time, key=lambda x: x[0])
            method = "当天收盘后的名单"
        elif later:
            when, e = min(later, key=lambda x: x[0])
            method = "补跑：之后最早的名单，去掉 date_added 晚于调仓日的股票（之后才被剔除的股票无法找回）"
        elif earlier:
            when, e = max(earlier, key=lambda x: x[0])
            method = "抓取失败：调仓日之前最近的名单"
        else:
            raise RuntimeError("没有任何成分股快照")
        df = self.load(e)
        added = pd.to_datetime(df["date_added"], errors="coerce")
        late_add = df.loc[added > pd.Timestamp(d), "ticker"].tolist()
        members = sorted(set(df["ticker"]) - set(late_add))
        meta = {"method": method, "fetched_at": e["fetched_at"], "source": e["source"],
                "snapshot_file": e["file"], "snapshot_sha256": e["sha256"], "n_snapshot": int(e["n"]),
                "excluded_added_after": sorted(late_add), "n_members": len(members)}
        return members, meta
