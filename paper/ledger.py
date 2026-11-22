"""只追加的 JSONL 账本，每条记录带上一条的 SHA-256，形成哈希链。

每一行是一条记录的规范 JSON（键排序、紧凑分隔符、不允许 NaN）。记录里有：

* ``seq``：从 0 开始的序号；
* ``prev_hash``：上一条记录的 ``hash``（第一条是 64 个 0）；
* ``hash``：这条记录去掉 ``hash`` 字段后的规范 JSON 的 SHA-256。

:meth:`Ledger.verify` 逐条重算：改了任何一条的任何字段、删掉或调换了某条、改了行的写法，都会报
:class:`LedgerTampered`。追加前一定先校验，链断了就拒绝写。
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

GENESIS = "0" * 64


class LedgerTampered(RuntimeError):
    """哈希链校验失败。"""


def clean(obj):
    """把 numpy 标量、NaN 变成 JSON 能表示的值（NaN / inf -> None）。"""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if hasattr(obj, "item") and not isinstance(obj, (str, bytes)):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def canonical(rec: dict) -> str:
    return json.dumps(rec, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def record_hash(rec: dict) -> str:
    body = {k: v for k, v in rec.items() if k != "hash"}
    return hashlib.sha256(canonical(body).encode("utf-8")).hexdigest()


def file_sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Ledger:
    """``path`` 上的一本账。``key`` 是去重用的字段（同一个 key 只能有一条，重复追加直接跳过）。"""

    def __init__(self, path, key: str | None = None):
        self.path = Path(path)
        self.key = key

    def verify(self) -> list[dict]:
        """校验整条链，返回全部记录。"""
        if not self.path.exists():
            return []
        recs, prev = [], GENESIS
        seen = set()
        raw = self.path.read_text(encoding="utf-8")
        if raw and not raw.endswith("\n"):
            raise LedgerTampered(f"{self.path.name}：最后一行不完整")
        for i, line in enumerate(raw.splitlines()):
            where = f"{self.path.name} 第 {i + 1} 行"
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                raise LedgerTampered(f"{where}：不是合法 JSON（{e}）") from e
            if canonical(rec) != line:
                raise LedgerTampered(f"{where}：行的写法被改过（不是规范 JSON）")
            if rec.get("seq") != i:
                raise LedgerTampered(f"{where}：序号是 {rec.get('seq')}，应该是 {i}（有记录被删掉或调换）")
            if rec.get("prev_hash") != prev:
                raise LedgerTampered(f"{where}：prev_hash 和上一条的 hash 对不上")
            if rec.get("hash") != record_hash(rec):
                raise LedgerTampered(f"{where}：内容和 hash 对不上（记录被改过）")
            if self.key is not None:
                k = rec.get(self.key)
                if k in seen:
                    raise LedgerTampered(f"{where}：{self.key}={k} 重复")
                seen.add(k)
            recs.append(rec)
            prev = rec["hash"]
        return recs

    def keys(self) -> set:
        return {r.get(self.key) for r in self.verify()} if self.key else set()

    def append(self, rec: dict) -> dict | None:
        """校验后追加一条。``key`` 已存在时不写，返回 None（幂等）。"""
        recs = self.verify()
        rec = clean(dict(rec))
        if self.key is not None and any(r.get(self.key) == rec.get(self.key) for r in recs):
            return None
        rec.pop("hash", None)
        rec["seq"] = len(recs)
        rec["prev_hash"] = recs[-1]["hash"] if recs else GENESIS
        rec["hash"] = record_hash(rec)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(canonical(rec) + "\n")
            f.flush()
            os.fsync(f.fileno())
        return rec
