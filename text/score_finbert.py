"""T3 模型 A：FinBERT（``ProsusAI/finbert``）按句打分。

整篇分数 = 各句正面概率的均值 − 各句负面概率的均值，范围 [−1, 1]。

    .venv/bin/python -m text.score_finbert --earnings-only        # 先跑 Item 2.02
    .venv/bin/python -m text.score_finbert                        # 全部 8-K
    .venv/bin/python -m text.score_finbert --device cuda --batch-size 256   # 台式机

送进模型的文本：EX-99.1（新闻稿）正文在前，8-K 主文件的 Item 部分在后；
按 :func:`text.parse.split_sentences` 切句、去掉套话和数字为主的句子，最多取
``FINBERT_MAX_SENTENCES`` 句。打分规则写进版本号 ``SCORER_VERSION``，改了就换号。
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from text import config as tcfg
from text.parse import split_sentences
from text.store import ScoreStore

SCORER_VERSION = f"fb-v1-s{tcfg.FINBERT_MAX_SENTENCES}-t{tcfg.FINBERT_MAX_TOKENS}"


def pick_device(pref: str | None = None) -> str:
    import torch

    if pref:
        return pref
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def model_revision(model_name: str) -> str:
    """Hugging Face 本地缓存里模型的提交号（refs/main），记进打分版本。"""
    from pathlib import Path

    from huggingface_hub import constants

    ref = Path(constants.HF_HUB_CACHE) / f"models--{model_name.replace('/', '--')}" / "refs" / "main"
    return ref.read_text().strip() if ref.exists() else "unknown"


def doc_sentences(body: str, ex99: str, max_sentences: int = tcfg.FINBERT_MAX_SENTENCES) -> list[str]:
    sents = split_sentences(ex99 or "") + split_sentences(body or "")
    return sents[:max_sentences]


class FinBERT:
    def __init__(self, device: str | None = None, model_name: str = tcfg.FINBERT_MODEL,
                 max_tokens: int = tcfg.FINBERT_MAX_TOKENS):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = pick_device(device)
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(self.device).eval()
        if self.device in ("cuda", "mps"):  # fp16：MPS 上约 3 倍速度，和 fp32 的概率最大差 0.0035、平均差 0.0003
            self.model = self.model.half()
        self.revision = model_revision(model_name)
        lab = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self.i_pos, self.i_neg, self.i_neu = lab["positive"], lab["negative"], lab["neutral"]
        self.max_tokens = max_tokens

    def sentence_probs(self, sentences: list[str], batch_size: int = 64) -> np.ndarray:
        """每句 [正面, 负面, 中性] 概率。按长度排序后分批，减少 padding。"""
        if not sentences:
            return np.zeros((0, 3))
        order = np.argsort([len(s) for s in sentences])
        out = np.zeros((len(sentences), 3), dtype=np.float32)
        with self.torch.inference_mode():
            for i in range(0, len(order), batch_size):
                idx = order[i:i + batch_size]
                enc = self.tok([sentences[j] for j in idx], padding=True, truncation=True,
                               max_length=self.max_tokens, pad_to_multiple_of=16,
                               return_tensors="pt").to(self.device)
                p = self.torch.softmax(self.model(**enc).logits.float(), dim=-1).cpu().numpy()
                out[idx] = p[:, [self.i_pos, self.i_neg, self.i_neu]]
        return out

    def score_docs(self, docs: pd.DataFrame, batch_size: int = 64) -> pd.DataFrame:
        """一批公告 → 每篇的分数。把多篇的句子拼在一起打分，再按篇汇总。"""
        sents, owner = [], []
        for k, (b, e) in enumerate(zip(docs["body_text"], docs["ex99_text"])):
            s = doc_sentences(b, e)
            sents += s
            owner += [k] * len(s)
        probs = self.sentence_probs(sents, batch_size)
        owner = np.asarray(owner, dtype=int)
        rows = []
        for k, acc in enumerate(docs["accession"]):
            p = probs[owner == k]
            if len(p) == 0:
                rows.append({"accession": acc, "n_sent": 0, "pos": np.nan, "neg": np.nan,
                             "neu": np.nan, "score": np.nan})
                continue
            pos, neg, neu = p.mean(axis=0)
            rows.append({"accession": acc, "n_sent": len(p), "pos": float(pos), "neg": float(neg),
                         "neu": float(neu), "score": float(pos - neg)})
        return pd.DataFrame(rows)


def run(docs: pd.DataFrame, device: str | None = None, batch_size: int = 64,
        docs_per_chunk: int = 64, variant: str = "raw", log=None) -> ScoreStore:
    from functools import partial

    log = log or partial(print, flush=True)
    fb = FinBERT(device)
    store = ScoreStore(tcfg.FINBERT_MODEL, fb.revision, SCORER_VERSION, variant,
                       meta={"max_sentences": tcfg.FINBERT_MAX_SENTENCES,
                             "max_tokens": tcfg.FINBERT_MAX_TOKENS, "device": fb.device})
    todo = docs[~docs["accession"].isin(store.done_ids())]
    log(f"FinBERT（{fb.device}，修订号 {fb.revision[:10]}）：{len(todo):,} 份待打分，"
        f"{len(docs) - len(todo):,} 份已有")
    t0, n_sent = time.time(), 0
    for i in range(0, len(todo), docs_per_chunk):
        part = todo.iloc[i:i + docs_per_chunk]
        res = fb.score_docs(part, batch_size)
        store.append(res)
        n_sent += int(res["n_sent"].sum())
        el = time.time() - t0
        log(f"  {min(i + docs_per_chunk, len(todo)):,}/{len(todo):,} 份，{n_sent:,} 句，"
            f"{n_sent / el:.0f} 句/秒，已用 {el / 60:.1f} 分钟")
    return store


def main(argv=None):
    from text.build_docs import load_docs

    ap = argparse.ArgumentParser()
    ap.add_argument("--earnings-only", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--variant", default="raw", choices=["raw", "anon"],
                    help="anon：先匿名化再打分（T4 对照：FinBERT 不该受匿名化影响）")
    ap.add_argument("--accessions", default=None, help="只打分这个文件里列出的 accession（每行一个）")
    args = ap.parse_args(argv)
    docs = load_docs(columns=["accession", "cik", "tickers", "company", "is_earnings", "body_text",
                              "ex99_text", "available_date"])
    if args.earnings_only:
        docs = docs[docs["is_earnings"]]
    if args.accessions:
        keep = set(open(args.accessions).read().split())
        docs = docs[docs["accession"].isin(keep)]
    docs = docs.sort_values("available_date").reset_index(drop=True)
    if args.limit:
        docs = docs.head(args.limit)
    if args.variant == "anon":
        from text.anonymize import anonymize_docs

        docs = docs.assign(body_text=anonymize_docs(docs, list(docs["body_text"].fillna(""))),
                           ex99_text=anonymize_docs(docs, list(docs["ex99_text"].fillna(""))))
    run(docs, args.device, args.batch_size, variant=args.variant)


if __name__ == "__main__":
    main()
