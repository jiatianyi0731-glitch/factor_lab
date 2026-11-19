"""T3 模型 B：本地 Qwen 指令模型打分，输出 JSON。

Mac（调试，1.5B–3B，小样本）::

    .venv/bin/python -m text.score_llm --model Qwen/Qwen2.5-1.5B-Instruct --sample 40 --variants raw anon

Windows PC（RTX 5070 Ti 16 GB，7B 4-bit，全部业绩公告；由 text/pc/run_on_pc.ps1 调用）::

    python -m text.score_llm --model Qwen/Qwen2.5-7B-Instruct --device cuda --quant nf4 \
        --batch-size 16 --earnings-only --variants raw anon

* 贪心解码（``do_sample=False``，等价于 temperature 0），结果可复现。
* 长文件按 ``LLM_CHUNK_TOKENS`` 切段，最多 ``LLM_MAX_CHUNKS`` 段，逐段打分再汇总：
  情绪分按段长加权平均；业绩指引只要有一段说上调（且没有段说下调）就算上调，反之亦然；
  事件类型取第一段的。
* 提示词全文和版本号存进 ``meta.json``；改提示词必须改 ``PROMPT_VERSION``。
"""
from __future__ import annotations

import argparse
import json
import re
import time

import numpy as np
import pandas as pd

from text import config as tcfg
from text.store import ScoreStore

PROMPT_VERSION = "qwen-v1"
GUIDANCE = ("raised", "lowered", "maintained", "not_mentioned")
EVENT_TYPES = ("earnings", "guidance", "management_change", "merger_acquisition", "financing",
               "dividend_buyback", "legal_regulatory", "restructuring", "shareholder_vote",
               "other")
SYSTEM_PROMPT = (
    "You are a careful equity analyst. You read excerpts of SEC Form 8-K filings and press "
    "releases and judge how the news would be received by the company's shareholders. "
    "Judge only from the text you are given. Reply with a single JSON object and nothing else.")
USER_TEMPLATE = (
    "Filing excerpt (part {part} of {n_parts}):\n\"\"\"\n{text}\n\"\"\"\n\n"
    "Return JSON with exactly these keys:\n"
    "  \"sentiment\": a number from -1 (very negative for shareholders) to 1 (very positive), "
    "0 if neutral or purely administrative;\n"
    "  \"guidance\": one of " + ", ".join(f'"{g}"' for g in GUIDANCE) +
    " (whether the company raised, lowered or maintained its financial outlook / guidance);\n"
    "  \"event_type\": one of " + ", ".join(f'"{e}"' for e in EVENT_TYPES) + ".\n"
    "JSON:")


def parse_reply(reply: str) -> dict:
    """从模型回复里取出 JSON；不合格的字段记为缺失，``parse_ok`` 标记是否完整。"""
    out = {"sentiment": np.nan, "guidance": None, "event_type": None, "parse_ok": False}
    m = re.search(r"\{.*?\}", reply, re.S)
    obj = None
    if m:
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            obj = None
    if obj is None:  # 宽松回退：逐个字段用正则找
        obj = {}
        s = re.search(r"\"?sentiment\"?\s*[:=]\s*(-?\d+(?:\.\d+)?)", reply)
        if s:
            obj["sentiment"] = s.group(1)
        for key in ("guidance", "event_type"):
            g = re.search(rf"\"?{key}\"?\s*[:=]\s*\"?([a-z_]+)", reply)
            if g:
                obj[key] = g.group(1)
    try:
        out["sentiment"] = float(np.clip(float(obj.get("sentiment")), -1, 1))
    except (TypeError, ValueError):
        pass
    g = str(obj.get("guidance", "")).strip().lower()
    out["guidance"] = g if g in GUIDANCE else None
    e = str(obj.get("event_type", "")).strip().lower()
    out["event_type"] = e if e in EVENT_TYPES else ("other" if e else None)
    out["parse_ok"] = bool(np.isfinite(out["sentiment"]) and out["guidance"] and out["event_type"])
    return out


def aggregate_chunks(chunks: list[dict], lengths: list[int]) -> dict:
    """把一篇里各段的结果汇总成整篇结果。"""
    w = np.asarray(lengths, dtype=float)
    s = np.asarray([c["sentiment"] for c in chunks], dtype=float)
    ok = np.isfinite(s)
    sent = float(np.average(s[ok], weights=w[ok])) if ok.any() else np.nan
    gs = [c["guidance"] for c in chunks if c["guidance"]]
    if "raised" in gs and "lowered" not in gs:
        guid = "raised"
    elif "lowered" in gs and "raised" not in gs:
        guid = "lowered"
    elif "raised" in gs and "lowered" in gs:
        guid = next(g for g in gs if g in ("raised", "lowered"))  # 两种都有：取先出现的
    elif "maintained" in gs:
        guid = "maintained"
    else:
        guid = "not_mentioned" if gs else None
    ev = next((c["event_type"] for c in chunks if c["event_type"]), None)
    return {"sentiment": sent, "guidance": guid, "event_type": ev,
            "n_chunks": len(chunks), "parse_ok_frac": float(np.mean([c["parse_ok"] for c in chunks]))}


QUANT_CHOICES = ("none", "nf4", "int8")


def prompt_version(quant: str = "none") -> str:
    """打分版本号：量化会改变结果，所以写进版本号（qwen-v1 / qwen-v1-nf4）。"""
    return PROMPT_VERSION if quant in (None, "none") else f"{PROMPT_VERSION}-{quant}"


class QwenScorer:
    """``quant="nf4"``：bitsandbytes 4-bit NF4（双重量化，bf16 计算），7B 约占 5.5 GB 显存，
    16 GB 的卡放得下；``"int8"``：LLM.int8()，约 8 GB，但生成慢得多。量化只支持 CUDA。"""

    def __init__(self, model_name: str, device: str | None = None, dtype: str = "auto",
                 quant: str = "none"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from text.score_finbert import pick_device

        self.torch = torch
        self.model_name = model_name
        self.device = pick_device(device)
        self.quant = quant or "none"
        torch_dtype = {"auto": (torch.bfloat16 if self.device == "cuda" else
                                torch.float16 if self.device == "mps" else torch.float32),
                       "bfloat16": torch.bfloat16, "float16": torch.float16,
                       "float32": torch.float32}[dtype]
        self.tok = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        if self.quant == "none":
            self.model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch_dtype)
            self.model.to(self.device).eval()
        else:
            from transformers import BitsAndBytesConfig

            if self.device != "cuda":
                raise ValueError("bitsandbytes 量化只支持 CUDA")
            qc = (BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                     bnb_4bit_use_double_quant=True,
                                     bnb_4bit_compute_dtype=torch.bfloat16)
                  if self.quant == "nf4" else BitsAndBytesConfig(load_in_8bit=True))
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name, quantization_config=qc, dtype=torch.bfloat16, device_map={"": 0})
            self.model.eval()
        from text.score_finbert import model_revision

        self.revision = model_revision(model_name)

    def chunk(self, text: str, chunk_tokens: int = tcfg.LLM_CHUNK_TOKENS,
              max_chunks: int = tcfg.LLM_MAX_CHUNKS) -> list[str]:
        ids = self.tok(text, add_special_tokens=False)["input_ids"]
        pieces = [ids[i:i + chunk_tokens] for i in range(0, len(ids), chunk_tokens)][:max_chunks]
        return [self.tok.decode(p) for p in pieces] or [""]

    def _prompt(self, text: str, part: int, n_parts: int) -> str:
        msgs = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": USER_TEMPLATE.format(part=part, n_parts=n_parts, text=text)}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def generate(self, prompts: list[str], max_new_tokens: int = tcfg.LLM_MAX_NEW_TOKENS) -> list[str]:
        enc = self.tok(prompts, return_tensors="pt", padding=True).to(self.device)
        with self.torch.inference_mode():
            out = self.model.generate(**enc, do_sample=False, max_new_tokens=max_new_tokens,
                                      pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        new = out[:, enc["input_ids"].shape[1]:]
        return self.tok.batch_decode(new, skip_special_tokens=True)

    def _generate_safe(self, prompts: list[str]) -> list[str]:
        """显存不够（CUDA OOM）时把这一批对半拆开重试，直到 batch = 1。"""
        try:
            return self.generate(prompts)
        except self.torch.cuda.OutOfMemoryError:
            if len(prompts) == 1:
                raise
            self.torch.cuda.empty_cache()
            h = len(prompts) // 2
            print(f"  CUDA 显存不足，batch {len(prompts)} → {h}", flush=True)
            return self._generate_safe(prompts[:h]) + self._generate_safe(prompts[h:])

    def score_texts(self, texts: list[str], batch_size: int = 1) -> list[dict]:
        jobs = []  # (doc index, prompt, chunk length)
        for k, t in enumerate(texts):
            chunks = self.chunk(t)
            for j, c in enumerate(chunks):
                jobs.append((k, self._prompt(c, j + 1, len(chunks)), len(c)))
        replies = []
        for i in range(0, len(jobs), batch_size):
            replies += self._generate_safe([p for _, p, _ in jobs[i:i + batch_size]])
        per_doc: dict[int, list] = {}
        for (k, _, n), r in zip(jobs, replies):
            per_doc.setdefault(k, []).append((parse_reply(r), n, r))
        out = []
        for k in range(len(texts)):
            items = per_doc.get(k, [])
            agg = aggregate_chunks([c for c, _, _ in items], [n for _, n, _ in items])
            agg["raw_reply"] = items[0][2] if items else ""
            out.append(agg)
        return out


def doc_text(body: str, ex99: str) -> str:
    """送进大模型的文本：新闻稿（EX-99.1）在前，8-K Item 部分在后。"""
    return ((ex99 or "").strip() + "\n\n" + (body or "").strip()).strip()


def run(docs: pd.DataFrame, model_name: str, variants=("raw",), device=None, dtype="auto",
        batch_size: int = 1, docs_per_part: int = 20, quant: str = "none", log=None) -> dict:
    from functools import partial

    from text.anonymize import anonymize_docs

    log = log or partial(print, flush=True)
    scorer = QwenScorer(model_name, device, dtype, quant)
    meta = {"system_prompt": SYSTEM_PROMPT, "prompt": USER_TEMPLATE,
            "chunk_tokens": tcfg.LLM_CHUNK_TOKENS, "max_chunks": tcfg.LLM_MAX_CHUNKS,
            "max_new_tokens": tcfg.LLM_MAX_NEW_TOKENS, "decoding": "greedy (temperature 0)",
            "device": scorer.device, "quantization": scorer.quant}
    stores = {}
    texts_raw = [doc_text(b, e) for b, e in zip(docs["body_text"], docs["ex99_text"])]
    for v in variants:
        store = ScoreStore(model_name, scorer.revision, prompt_version(scorer.quant), v, meta=meta)
        stores[v] = store
        texts = texts_raw if v == "raw" else anonymize_docs(docs, texts_raw)
        done = store.done_ids()
        todo = [i for i, a in enumerate(docs["accession"]) if a not in done]
        log(f"{model_name}（{scorer.device}，{v}）：{len(todo):,} 份待打分，{len(docs) - len(todo):,} 份已有")
        t0 = time.time()
        for s in range(0, len(todo), docs_per_part):
            idx = todo[s:s + docs_per_part]
            res = scorer.score_texts([texts[i] for i in idx], batch_size)
            df = pd.DataFrame(res)
            df.insert(0, "accession", docs["accession"].iloc[idx].to_numpy())
            store.append(df)
            el = time.time() - t0
            log(f"  {v}: {s + len(idx):,}/{len(todo):,} 份，{el / (s + len(idx)):.1f} 秒/份")
    return stores


def main(argv=None):
    from text.build_docs import load_docs

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=tcfg.QWEN_MAC_MODEL)
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--earnings-only", action="store_true")
    ap.add_argument("--sample", type=int, default=None, help="随机抽 N 份（种子固定），Mac 调试用")
    ap.add_argument("--variants", nargs="+", default=["raw"], choices=["raw", "anon"])
    ap.add_argument("--start", default=None, help="只打分 available_date >= START 的公告")
    ap.add_argument("--quant", default="none", choices=QUANT_CHOICES,
                    help="nf4：bitsandbytes 4-bit（16 GB 显存跑 7B 用这个）")
    args = ap.parse_args(argv)
    docs = load_docs(columns=["accession", "cik", "tickers", "company", "is_earnings", "body_text",
                              "ex99_text", "available_date"])
    if args.earnings_only or args.sample:
        docs = docs[docs["is_earnings"]]
    if args.start:
        docs = docs[docs["available_date"] >= pd.Timestamp(args.start)]
    docs = docs.sort_values("available_date").reset_index(drop=True)
    if args.sample:
        docs = sample_for_llm(docs, args.sample)
    run(docs, args.model, args.variants, args.device, args.dtype, args.batch_size, quant=args.quant)


def sample_for_llm(docs: pd.DataFrame, n: int, seed: int = 42) -> pd.DataFrame:
    """Mac 调试样本：一半在截止日期之前、一半在之后（之后 = 截止上限到保留集开始前），种子固定。"""
    import config as base

    cut = tcfg.MODEL_CUTOFFS[tcfg.QWEN_DESKTOP_MODEL]["cutoff_max"]
    pre = docs[docs["available_date"] < cut]
    post = docs[(docs["available_date"] >= cut) & (docs["available_date"] < base.HOLDOUT_START)]
    k_post = min(len(post), n // 2)
    out = pd.concat([pre.sample(min(len(pre), n - k_post), random_state=seed),
                     post.sample(k_post, random_state=seed)])
    return out.sort_values("available_date").reset_index(drop=True)


if __name__ == "__main__":
    main()
