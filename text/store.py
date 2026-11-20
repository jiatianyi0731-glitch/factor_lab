"""打分结果的版本化存储（不覆盖旧版本）。

每个「版本」= (模型名, 模型修订号, 提示词/打分规则版本, 变体) 对应一个目录::

    data/cache/text_scores/{模型}__{修订号前 10 位}__{提示词版本}__{变体}/
        meta.json            模型名、修订号、提示词版本、提示词全文、参数
        part-00000.parquet   每批新打分的公告追加一个文件，已有的文件从不改写
        part-00001.parquet
        ...

改了提示词或打分规则就换一个版本号，自然落进新目录。同一个版本里，已经
打过分的 accession 会被跳过（断点续传）。
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import pandas as pd

from text import config as tcfg



def read_meta(path: Path) -> dict:
    """读 meta.json。一律按 UTF-8 写；早先在 Windows 上没指定编码写出的文件是 GBK，读的时候兼容。"""
    raw = Path(path).read_bytes()
    try:
        return json.loads(raw.decode("utf-8"))
    except UnicodeDecodeError:
        return json.loads(raw.decode("gbk"))


def write_meta(path: Path, info: dict) -> None:
    Path(path).write_text(json.dumps(info, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)


class ScoreStore:
    def __init__(self, model: str, revision: str, prompt_version: str, variant: str = "raw",
                 root: Path = tcfg.SCORES_DIR, meta: dict | None = None):
        self.model, self.revision = model, revision or "unknown"
        self.prompt_version, self.variant = prompt_version, variant
        self.dir = Path(root) / "__".join([_slug(model), _slug(self.revision[:10]),
                                           _slug(prompt_version), _slug(variant)])
        self.dir.mkdir(parents=True, exist_ok=True)
        mpath = self.dir / "meta.json"
        info = {"model": model, "revision": self.revision, "prompt_version": prompt_version,
                "variant": variant, **(meta or {})}
        if mpath.exists():
            old = read_meta(mpath)
            for k in ("model", "revision", "prompt_version", "variant", "prompt"):
                if k in info and k in old and old[k] != info[k]:
                    raise ValueError(f"版本 {self.dir.name} 的 {k} 和已有的不一致；改了提示词请换版本号")
        else:
            info["created"] = time.strftime("%Y-%m-%d %H:%M:%S")
            write_meta(mpath, info)

    def parts(self) -> list[Path]:
        return sorted(self.dir.glob("part-*.parquet"))

    def load(self) -> pd.DataFrame:
        parts = self.parts()
        if not parts:
            return pd.DataFrame()
        return pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)

    def done_ids(self) -> set[str]:
        ids = set()
        for p in self.parts():
            ids.update(pd.read_parquet(p, columns=["accession"])["accession"])
        return ids

    def append(self, df: pd.DataFrame) -> Path | None:
        """追加一批结果（自动补上模型/版本列，跳过已经存在的 accession）。"""
        if df.empty:
            return None
        df = df[~df["accession"].isin(self.done_ids())].copy()
        if df.empty:
            return None
        df["model"], df["model_revision"] = self.model, self.revision
        df["prompt_version"], df["variant"] = self.prompt_version, self.variant
        df["scored_at"] = pd.Timestamp.now()
        k = len(self.parts())
        path = self.dir / f"part-{k:05d}.parquet"
        while path.exists():
            k += 1
            path = self.dir / f"part-{k:05d}.parquet"
        tmp = path.with_suffix(".tmp")
        df.to_parquet(tmp)
        os.replace(tmp, path)
        return path


def list_versions(root: Path = tcfg.SCORES_DIR) -> pd.DataFrame:
    """所有已存的打分版本（每个目录一行，含行数）。"""
    rows = []
    for d in sorted(Path(root).glob("*__*")):
        if not (d / "meta.json").exists():
            continue
        meta = read_meta(d / "meta.json")
        n = sum(len(pd.read_parquet(p, columns=["accession"])) for p in d.glob("part-*.parquet"))
        rows.append({"dir": d.name, **{k: meta.get(k) for k in
                     ("model", "revision", "prompt_version", "variant", "created")}, "n": n})
    return pd.DataFrame(rows)


def duplicate_report(df: pd.DataFrame, tol: float = 1e-6) -> dict:
    """同一个 accession 出现多行的情况：``rows`` 多出来的行数，``accessions`` 涉及的公告数，
    ``inconsistent`` 其中各行结果不一致的公告数（数值列差 > ``tol``，或文字列不同；不比 scored_at）。

    来源：同一份公告挂在两个 CIK 下（正文表里有两行），或者 PC 上同时开着两个运行、往同一个
    版本目录写了重复的分块。"""
    dup = df[df["accession"].duplicated(keep=False)]
    out = {"rows": int(df["accession"].duplicated().sum()), "accessions": int(dup["accession"].nunique()),
           "inconsistent": 0}
    if dup.empty:
        return out
    skip = {"accession", "scored_at", "model", "model_revision", "prompt_version", "variant"}
    num = [c for c in dup.columns if c not in skip and pd.api.types.is_numeric_dtype(dup[c])]
    txt = [c for c in dup.columns if c not in skip and c not in num]
    g = dup.groupby("accession")
    bad = pd.Series(False, index=g.size().index)
    if num:
        bad |= ((g[num].max() - g[num].min()).abs() > tol).any(axis=1)
    if txt:
        bad |= (g[txt].nunique(dropna=False) > 1).any(axis=1)
    out["inconsistent"] = int(bad.sum())
    return out


def load_version(dirname: str, root: Path = tcfg.SCORES_DIR, dedupe: bool = True) -> pd.DataFrame:
    """读一个版本的全部分块。``dedupe=True`` 时每个 accession 只留最早打分的一行
    （重复情况用 ``duplicate_report`` 查看）。"""
    d = Path(root) / dirname
    df = pd.concat([pd.read_parquet(p) for p in sorted(d.glob("part-*.parquet"))], ignore_index=True)
    if dedupe and "accession" in df:
        order = df.sort_values("scored_at", kind="stable") if "scored_at" in df else df
        df = order.drop_duplicates("accession", keep="first").sort_index().reset_index(drop=True)
    return df
