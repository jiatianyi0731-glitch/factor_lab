"""N1：把每份 10-K 的 Item 1 转成一个向量（本地句向量模型，Mac 上跑）。

    .venv/bin/python -m text.network_embed                   # 只给开发期（可用日 < HOLDOUT_START）的年报做向量
    .venv/bin/python -m text.network_embed --include-holdout # 项目收尾时再跑：补上保留集期间的年报

做法：

* 模型 ``BAAI/bge-small-en-v1.5``，修订号固定在 ``network_config.EMBED_REVISION``（理由见那里）。
* 长文本切段：按英文词切成每段 ``CHUNK_WORDS`` 个词，只取前 ``MAX_CHUNKS`` 段；最后一段太短
  （< 50 词）就并进前一段。每段单独编码（模型自带 L2 归一化），各段向量取平均，再归一化。
  这样两份年报的余弦相似度就是两个平均向量的点积。
* 结果按 accession 缓存在 ``data/cache/network/``（``vectors__<版本>.npy`` + 同名 ``.parquet`` 索引），
  已经算过、而且正文没变（按正文的 SHA-1 判断）的不重算，所以收尾时只补新的年报。版本名里写了模型、修订号和切段参数。
"""
from __future__ import annotations

import argparse
import hashlib
import time

import numpy as np
import pandas as pd

import config
from text import network_config as ncfg

MIN_LAST_CHUNK = 50


def version_name(model: str = ncfg.EMBED_MODEL, revision: str = ncfg.EMBED_REVISION,
                 chunk_words: int = ncfg.CHUNK_WORDS, max_chunks: int = ncfg.MAX_CHUNKS) -> str:
    return f"{model.split('/')[-1]}@{revision[:8]}__w{chunk_words}x{max_chunks}"


def chunk_words(text: str, size: int = ncfg.CHUNK_WORDS, max_chunks: int = ncfg.MAX_CHUNKS) -> list[str]:
    """按词切段；最后一段不到 ``MIN_LAST_CHUNK`` 个词就并进前一段。"""
    w = text.split()
    chunks = [w[i: i + size] for i in range(0, len(w), size)][:max_chunks]
    if len(chunks) > 1 and len(chunks[-1]) < MIN_LAST_CHUNK:
        chunks[-2] = chunks[-2] + chunks[-1]
        chunks = chunks[:-1]
    return [" ".join(c) for c in chunks if c]


def mean_vector(chunk_vecs: np.ndarray) -> np.ndarray:
    v = chunk_vecs.mean(axis=0)
    return v / max(np.linalg.norm(v), 1e-12)


def load_model(device: str | None = None):
    import torch
    from sentence_transformers import SentenceTransformer

    if device is None:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    return SentenceTransformer(ncfg.EMBED_MODEL, revision=ncfg.EMBED_REVISION, device=device)


def embed_texts(model, texts: list[str], batch_size: int = 64) -> tuple[np.ndarray, list[int]]:
    """每篇文本 → 一个向量。返回 (向量矩阵, 每篇的段数)。"""
    chunks, owner = [], []
    for i, t in enumerate(texts):
        cs = chunk_words(t)
        chunks += cs
        owner += [i] * len(cs)
    owner = np.asarray(owner)
    cv = model.encode(chunks, batch_size=batch_size, normalize_embeddings=True,
                      convert_to_numpy=True, show_progress_bar=False)
    out = np.zeros((len(texts), cv.shape[1]), dtype=np.float32)
    n = np.bincount(owner, minlength=len(texts))
    for i in range(len(texts)):
        if n[i]:
            out[i] = mean_vector(cv[owner == i])
    return out, n.tolist()


def text_hash(t: str) -> str:
    return hashlib.sha1(t.encode("utf-8")).hexdigest()[:16]


def paths(version: str | None = None):
    version = version or version_name()
    return ncfg.EMBED_DIR / f"vectors__{version}.npy", ncfg.EMBED_DIR / f"vectors__{version}.parquet"


def load_vectors(version: str | None = None, include_holdout: bool = False) -> tuple[pd.DataFrame, np.ndarray]:
    """读向量：(索引表, 矩阵)。索引表每行一份年报（cik, accession, available_date, …），行号 = 矩阵行号。

    默认只返回开发期（可用日 < HOLDOUT_START）的年报。
    """
    vp, ip = paths(version)
    idx = pd.read_parquet(ip)
    vec = np.load(vp)
    if not include_holdout:
        keep = (idx["available_date"] < config.HOLDOUT_START).to_numpy()
        idx, vec = idx[keep].reset_index(drop=True), vec[keep]
    return idx, vec


def build(include_holdout: bool = False, batch_docs: int = 64, log=print) -> None:
    docs = pd.read_parquet(ncfg.TENK_DOCS)
    docs = docs[docs["ok"]]
    if not include_holdout:
        docs = docs[docs["available_date"] < config.HOLDOUT_START]
    vp, ip = paths()
    ncfg.EMBED_DIR.mkdir(parents=True, exist_ok=True)
    if ip.exists():
        idx, vec = pd.read_parquet(ip), np.load(vp)
    else:
        idx, vec = pd.DataFrame(), np.zeros((0, 384), dtype=np.float32)
    docs = docs.assign(text_sha1=docs["item1"].map(text_hash))
    if len(idx):
        # 正文变了（例如改进了 Item 1 抽取规则）的年报要重算；不再出现的年报从缓存里去掉
        if "text_sha1" not in idx:
            idx["text_sha1"] = ""
        cur = docs.set_index("accession")["text_sha1"]
        keep = (idx["accession"].map(cur) == idx["text_sha1"]).to_numpy()
        if not keep.all():
            log(f"  {int((~keep).sum()):,} 份的正文变了或已不在正文表里，重算")
        idx, vec = idx[keep].reset_index(drop=True), vec[keep]
    done = set(idx["accession"]) if len(idx) else set()
    todo = docs[~docs["accession"].isin(done)].reset_index(drop=True)
    log(f"向量版本 {version_name()}：已有 {len(done):,} 份，本次要算 {len(todo):,} 份")
    if todo.empty:
        return
    model = load_model()
    t0 = time.time()
    new_vecs, new_rows = [], []
    for s in range(0, len(todo), batch_docs):
        part = todo.iloc[s: s + batch_docs]
        v, n = embed_texts(model, part["item1"].tolist())
        new_vecs.append(v)
        new_rows.append(part[["cik", "tickers", "accession", "form", "filing_date", "acceptance_et",
                              "available_date", "company", "method", "n_words", "text_sha1"]].assign(n_chunks=n))
        if (s // batch_docs) % 20 == 0:
            log(f"  {s + len(part):,}/{len(todo):,} 份，{(time.time() - t0) / 60:.1f} 分钟")
    idx = pd.concat([idx, *new_rows], ignore_index=True)
    vec = np.vstack([vec, *new_vecs]).astype(np.float32)
    np.save(vp, vec)
    idx.to_parquet(ip)
    log(f"完成：共 {len(idx):,} 份，{(time.time() - t0) / 60:.1f} 分钟")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--include-holdout", action="store_true")
    args = ap.parse_args(argv)
    build(include_holdout=args.include_holdout)


if __name__ == "__main__":
    main()
