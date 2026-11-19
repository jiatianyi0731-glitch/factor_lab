"""T3 模型 B，第 2 版（``qwen-v2``）：Qwen 指令模型 + 受约束的单 token 回答 + 下一个 token 的概率。

v1 让模型直接写 −1 到 1 的数字，结果扎堆在几个整数附近，而且要生成几十个 token。v2 改成：

* **每个字段只回答一个 token**。助手回答的格式事先定好，由代码逐个字段喂进去::

      revenue: up            营收相对去年同期：up / down / flat / none（none = 文中没说）
      profit: down           净利润或 EPS 相对去年同期：同上
      expectations: beat     有没有说超出 / 低于 / 符合预期（市场共识或公司之前的指引）：beat / miss / inline / none
      guidance: raised       业绩指引：raised / lowered / maintained / none（none = 没给指引）
      one_off: no            有没有重大一次性项目（减值、重组费用、诉讼和解、出售损益、税收一次性项）：yes / no / none
                             （none 和 no 同义：1.5B 小样本里模型常答 none，只允许 yes / no 时 valid_mass 只有 0.6–0.8）
      outlook: 5             管理层对后市的语气，7 档：1 = 很悲观 … 4 = 中性 … 7 = 很乐观
      tone: 6                整体对股东是好是坏，7 档：1 = 很负面 … 4 = 中性或纯行政事项 … 7 = 很正面

  先问事实（营收、利润、是否超预期、指引、一次性项目），最后才问语气和整体判断，
  让后两档能参考前面的回答。

* **读概率，不靠生成文本**。每个字段的位置上，取模型下一个 token 在这个字段允许的
  标签上的概率（在这些标签上做 softmax），所以不存在解析失败。然后按概率最大的标签
  喂进去，接着问下一个字段（等价于受约束的贪心解码，temperature 0）。保存的量：

  - 7 档字段（outlook、tone）：7 档概率 ``*_p1..p7``；期望值 E 缩放到 [−1, 1]：
    ``(E − 4) / 3``；归一化熵 ``*_entropy`` = H / ln 7，在 0（确定）到 1（完全不确定）之间。
  - 分类字段：每个标签的概率 ``*_p_<标签>``、概率最大的标签；有方向的字段另给连续分
    ``revenue_score`` = P(up) − P(down)，``profit_score`` 同理，``expectations_score``
    = P(beat) − P(miss)，``guidance_score`` = P(raised) − P(lowered)；``one_off_p_yes``。
  - ``valid_mass``：模型在整张词表上分给允许标签的概率之和（所有字段、所有段里取最小值），
    用来检查模型是不是真的在按格式回答。
  - ``sentiment`` = ``tone_score``（整篇主分数，和 v1 的列名一致，方便 T4–T6 直接用）。

* **一次前向 + 7 个很短的增量步**：整篇提示词（约 1,850 token）只做一次 prefill，之后每个
  字段只喂 1 个标签 token 加 3–4 个字段名 token，全部复用 KV cache，只算最后一个位置的
  logits（``logits_to_keep=1``）。耗时几乎全在 prefill 上。

* **长文件切段**：和 v1 一样按 ``LLM_CHUNK_TOKENS`` 切，最多 ``LLM_MAX_CHUNKS`` 段，每段
  单独问一遍；整篇的各字段概率 = 各段概率按段长（token 数）加权平均，再由平均后的概率
  算期望值、熵和标签。

* **按长度分批**：所有段按 token 长度从长到短排序，按 token 预算（``token_budget``）和
  ``max_batch`` 凑批，减少 padding；CUDA 显存不足时把这一批对半拆开重试。PC 上默认每批最多 8 段、
  16,384 token（7B NF4 峰值约 9–11 GB）；第一次用 32 段 / 32,768 token 时峰值约 12–16 GB，超出显存后
  Windows 驱动悄悄借用共享内存，速度慢了几十倍又不报错，所以现在给 PyTorch 设显存上限（默认 85%，
  环境变量 ``QWEN_MEM_FRACTION``），超了就抛 OOM 触发拆批。每 ``docs_per_part``
  份公告写一个 parquet 分块，中断后重跑会跳过已经打过分的公告（断点续跑）。

* 原文（raw）和匿名化（anon）两版用完全相同的提示词、切段和分批设置；量化方式写进版本号
  （``qwen-v2-nf4``）；提示词全文、字段定义和全部设置写进 ``meta.json``。

Mac（调试，1.5B，小样本）::

    .venv/bin/python -m text.score_llm2 --sample 60 --variants raw anon

Windows PC（RTX 5070 Ti 16 GB，7B 4-bit，全部业绩公告；由 text/pc/run_on_pc.ps1 调用）::

    python -m text.score_llm2 --model Qwen/Qwen2.5-7B-Instruct --device cuda --quant nf4 \\
        --earnings-only --variants raw
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from text import config as tcfg
from text.score_llm import QUANT_CHOICES, QwenScorer, doc_text, sample_for_llm
from text.store import ScoreStore

PROMPT_VERSION = "qwen-v2"
SCALE = ("1", "2", "3", "4", "5", "6", "7")
# (字段名, 允许的标签)；顺序就是回答的顺序
FIELDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("revenue", ("up", "down", "flat", "none")),
    ("profit", ("up", "down", "flat", "none")),
    ("expectations", ("beat", "miss", "inline", "none")),
    ("guidance", ("raised", "lowered", "maintained", "none")),
    ("one_off", ("yes", "no", "none")),
    ("outlook", SCALE),
    ("tone", SCALE),
)
SCALE_FIELDS = ("outlook", "tone")
SIGNED = {"revenue": ("up", "down"), "profit": ("up", "down"),
          "expectations": ("beat", "miss"), "guidance": ("raised", "lowered")}

SYSTEM_PROMPT = (
    "You are a careful equity analyst. You read excerpts of SEC Form 8-K filings and earnings "
    "press releases and assess them from the point of view of the company's shareholders. "
    "Judge only from the text you are given. Answer in exactly the requested format: one field "
    "per line, each with one of the allowed values and nothing else.")
USER_TEMPLATE = (
    "Filing excerpt (part {part} of {n_parts}):\n\"\"\"\n{text}\n\"\"\"\n\n"
    "Answer each field below with one allowed value, one field per line, in this order.\n"
    "revenue: up / down / flat / none - revenue compared with the same period a year earlier "
    "(none = not stated in this excerpt)\n"
    "profit: up / down / flat / none - net income or earnings per share compared with the same "
    "period a year earlier (none = not stated)\n"
    "expectations: beat / miss / inline / none - does the text say results were above, below or "
    "in line with expectations, analyst consensus or the company's own previous guidance "
    "(none = no such statement)\n"
    "guidance: raised / lowered / maintained / none - change to the company's financial outlook "
    "or guidance (none = no outlook or guidance given)\n"
    "one_off: yes / no / none - does the text report a significant one-time item, such as an "
    "impairment, restructuring charge, litigation settlement, gain or loss on a sale, or one-time "
    "tax effect (no or none = no such item)\n"
    "outlook: 1-7 - management's tone about the company's future: 1 = very pessimistic, "
    "2 = pessimistic, 3 = slightly pessimistic, 4 = neutral or no comment, 5 = slightly "
    "optimistic, 6 = optimistic, 7 = very optimistic\n"
    "tone: 1-7 - overall, how would shareholders receive this news: 1 = very negative, "
    "2 = negative, 3 = slightly negative, 4 = neutral or purely administrative, 5 = slightly "
    "positive, 6 = positive, 7 = very positive")


def field_steps(tok) -> list[dict]:
    """每个字段要喂的 token：``prefix``（字段名和冒号，第 2 个字段起前面带换行）和每个标签的
    单个 token id。标签必须在分词后只差最后一个 token，否则报错（换模型时会马上发现）。"""
    steps = []
    for i, (name, labels) in enumerate(FIELDS):
        head = ("" if i == 0 else "\n") + name + ":"
        seqs = [tok(head + " " + lab, add_special_tokens=False)["input_ids"] for lab in labels]
        n = min(len(s) for s in seqs)
        cp = 0
        while cp < n and len({s[cp] for s in seqs}) == 1:
            cp += 1
        if any(len(s) != cp + 1 for s in seqs):
            raise ValueError(f"字段 {name} 的标签不是单个 token：{seqs}")
        ids = [s[-1] for s in seqs]
        if len(set(ids)) != len(ids):
            raise ValueError(f"字段 {name} 的标签 token 重复")
        steps.append({"name": name, "labels": labels, "prefix": seqs[0][:cp], "label_ids": ids})
    return steps


def entropy(p: np.ndarray) -> np.ndarray:
    """归一化熵（除以 ln K），0 = 完全确定，1 = 均匀分布。``p`` 的最后一维是 K 档。"""
    p = np.clip(np.asarray(p, dtype=float), 1e-12, 1)
    return -(p * np.log(p)).sum(-1) / np.log(p.shape[-1])


def summarize(probs: dict[str, np.ndarray], mass: float, n_chunks: int, n_tokens: int) -> dict:
    """一篇公告的字段概率 → 一行结果（期望值、熵、标签、有方向的连续分）。"""
    row: dict = {}
    for name, labels in FIELDS:
        p = np.asarray(probs[name], dtype=float)
        if name in SCALE_FIELDS:
            for k, lab in enumerate(labels):
                row[f"{name}_p{lab}"] = p[k]
            ev = float((p * np.arange(1, 8)).sum())
            row[f"{name}_ev"] = ev
            row[f"{name}_score"] = (ev - 4) / 3
            row[f"{name}_entropy"] = float(entropy(p))
            row[name] = int(np.argmax(p)) + 1
        else:
            for k, lab in enumerate(labels):
                row[f"{name}_p_{lab}"] = p[k]
            row[name] = labels[int(np.argmax(p))]
            if name in SIGNED:
                a, b = SIGNED[name]
                row[f"{name}_score"] = p[labels.index(a)] - p[labels.index(b)]
    row["sentiment"] = row["tone_score"]
    row["valid_mass"] = mass
    row["n_chunks"] = n_chunks
    row["n_tokens"] = n_tokens
    return row


def aggregate(chunk_probs: list[dict[str, np.ndarray]], lengths: list[int]) -> dict[str, np.ndarray]:
    """各段的字段概率按段长加权平均。"""
    w = np.asarray(lengths, dtype=float)
    w = w / w.sum() if w.sum() > 0 else np.full(len(w), 1 / len(w))
    return {name: sum(wi * c[name] for wi, c in zip(w, chunk_probs)) for name, _ in FIELDS}


def make_batches(lengths: list[int], max_batch: int, token_budget: int) -> list[list[int]]:
    """按长度从长到短排序后凑批：每批不超过 ``max_batch`` 条，且 条数 × 最长长度 ≤ ``token_budget``
    （至少 1 条）。返回每批的下标。"""
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i])
    batches, cur = [], []
    for i in order:
        if cur and (len(cur) >= max_batch or (len(cur) + 1) * lengths[cur[0]] > token_budget):
            batches.append(cur)
            cur = []
        cur.append(i)
    if cur:
        batches.append(cur)
    return batches


class QwenProbScorer(QwenScorer):
    def __init__(self, model_name: str, device: str | None = None, dtype: str = "auto",
                 quant: str = "none", max_batch: int = 16, token_budget: int = 16384):
        super().__init__(model_name, device, dtype, quant)
        if self.device == "cuda":
            # Windows 驱动显存不够时默认不报 OOM，而是悄悄借用共享内存（系统内存），速度慢几十倍。
            # 给 PyTorch 设上限，超了就真的抛 OutOfMemoryError，触发下面的对半拆批。
            frac = float(os.environ.get("QWEN_MEM_FRACTION", "0.85"))
            self.torch.cuda.set_per_process_memory_fraction(frac)
            self.mem_cap = frac * self.torch.cuda.get_device_properties(0).total_memory / 1e9
        self.steps = field_steps(self.tok)
        self.max_batch, self.token_budget = max_batch, token_budget
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id

    def _prompt(self, text: str, part: int, n_parts: int) -> str:
        msgs = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": USER_TEMPLATE.format(part=part, n_parts=n_parts, text=text)}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def encode(self, text: str, part: int, n_parts: int) -> list[int]:
        """一段的完整输入：聊天模板 + 第一个字段的字段名（之后由 ``forward_batch`` 逐个字段喂）。"""
        ids = self.tok(self._prompt(text, part, n_parts), add_special_tokens=False)["input_ids"]
        return ids + self.steps[0]["prefix"]

    def forward_batch(self, seqs: list[list[int]]) -> tuple[list[dict], np.ndarray]:
        """一批（左侧 padding）：一次 prefill，之后每个字段喂「上一个字段选中的标签 + 本字段名」，
        复用 KV cache。返回每条的 {字段: 标签概率} 和每条的最小 valid_mass。"""
        torch = self.torch
        B, L = len(seqs), max(len(s) for s in seqs)
        ids = torch.full((B, L), self.pad_id, dtype=torch.long)
        am = torch.zeros((B, L), dtype=torch.long)
        for i, s in enumerate(seqs):
            ids[i, L - len(s):] = torch.tensor(s)
            am[i, L - len(s):] = 1
        ids, am = ids.to(self.device), am.to(self.device)
        pos = (am.cumsum(-1) - 1).clamp(min=0)
        probs = [dict() for _ in range(B)]
        mass = torch.ones(B, device=self.device)
        with torch.inference_mode():
            out = self.model(input_ids=ids, attention_mask=am, position_ids=pos, use_cache=True,
                             logits_to_keep=1)
            past, last = out.past_key_values, pos[:, -1]
            chosen = None
            for fi, st in enumerate(self.steps):
                if fi > 0:
                    pre = torch.tensor(st["prefix"], device=self.device).expand(B, -1)
                    new = torch.cat([chosen[:, None], pre], dim=1)
                    k = new.shape[1]
                    am = torch.cat([am, torch.ones((B, k), dtype=am.dtype, device=self.device)], dim=1)
                    p = last[:, None] + torch.arange(1, k + 1, device=self.device)
                    last = p[:, -1]
                    out = self.model(input_ids=new, attention_mask=am, position_ids=p,
                                     past_key_values=past, use_cache=True, logits_to_keep=1)
                    past = out.past_key_values
                logp = torch.log_softmax(out.logits[:, -1].float(), dim=-1)
                lab = torch.tensor(st["label_ids"], device=self.device)
                sub = logp[:, lab]
                mass = torch.minimum(mass, sub.exp().sum(-1))
                pr = torch.softmax(sub, dim=-1)
                chosen = lab[pr.argmax(-1)]
                pr = pr.cpu().numpy()
                for i in range(B):
                    probs[i][st["name"]] = pr[i]
        del past, out
        return probs, mass.cpu().numpy()

    def _forward_safe(self, seqs):
        """CUDA 显存不足时把这一批对半拆开重试，直到 batch = 1。"""
        try:
            return self.forward_batch(seqs)
        except self.torch.cuda.OutOfMemoryError:
            if len(seqs) == 1:
                raise
            self.torch.cuda.empty_cache()
            h = len(seqs) // 2
            print(f"  CUDA 显存不足，batch {len(seqs)} → {h}", flush=True)
            a, ma = self._forward_safe(seqs[:h])
            b, mb = self._forward_safe(seqs[h:])
            return a + b, np.concatenate([ma, mb])

    def peak_gb(self) -> float:
        return self.torch.cuda.max_memory_allocated() / 1e9 if self.device == "cuda" else float("nan")

    def score_texts(self, texts: list[str], log=None) -> list[dict]:
        """``log`` 不为空时每一批打印用时和显存峰值（第一个分块用，方便尽早发现速度异常）。"""
        jobs = []  # (doc index, 段长 token 数, 输入 ids)
        for k, t in enumerate(texts):
            chunks = self.chunk(t)
            for j, c in enumerate(chunks):
                n = len(self.tok(c, add_special_tokens=False)["input_ids"])
                jobs.append((k, n, self.encode(c, j + 1, len(chunks))))
        res: list = [None] * len(jobs)
        batches = make_batches([len(s) for _, _, s in jobs], self.max_batch, self.token_budget)
        for bi, b in enumerate(batches):
            t0 = time.time()
            pr, ms = self._forward_safe([jobs[i][2] for i in b])
            if log:
                log(f"    批 {bi + 1}/{len(batches)}：{len(b)} 段，最长 {len(jobs[b[0]][2])} token，"
                    f"{time.time() - t0:.1f} 秒，显存峰值 {self.peak_gb():.1f} GB")
            for i, p, m in zip(b, pr, ms):
                res[i] = (p, float(m))
        per_doc: dict[int, list] = {}
        for (k, n, _), r in zip(jobs, res):
            per_doc.setdefault(k, []).append((r[0], r[1], n))
        out = []
        for k in range(len(texts)):
            items = per_doc[k]
            agg = aggregate([p for p, _, _ in items], [n for _, _, n in items])
            out.append(summarize(agg, min(m for _, m, _ in items), len(items),
                                 sum(n for _, _, n in items)))
        return out


def prompt_version(quant: str = "none") -> str:
    return PROMPT_VERSION if quant in (None, "none") else f"{PROMPT_VERSION}-{quant}"


def run(docs: pd.DataFrame, model_name: str, variants=("raw",), device=None, dtype="auto",
        max_batch: int = 8, token_budget: int = 16384, docs_per_part: int = 200,
        quant: str = "none", log=None) -> dict:
    from functools import partial

    from text.anonymize import anonymize_docs

    log = log or partial(print, flush=True)
    scorer = QwenProbScorer(model_name, device, dtype, quant, max_batch, token_budget)
    meta = {"system_prompt": SYSTEM_PROMPT, "prompt": USER_TEMPLATE,
            "fields": [{"name": s["name"], "labels": list(s["labels"]), "prefix_ids": s["prefix"],
                        "label_ids": s["label_ids"]} for s in scorer.steps],
            "scale": "1-7 -> score = (E - 4) / 3 in [-1, 1]; entropy = H / ln 7",
            "chunk_tokens": tcfg.LLM_CHUNK_TOKENS, "max_chunks": tcfg.LLM_MAX_CHUNKS,
            "chunk_aggregation": "按段长（token）加权平均各字段概率",
            "decoding": "constrained greedy: next-token softmax restricted to label tokens, "
                        "argmax label fed back (temperature 0)",
            "batching": {"max_batch": max_batch, "token_budget": token_budget,
                         "order": "chunks sorted by token length, descending"},
            "device": scorer.device, "quantization": scorer.quant}
    stores = {}
    texts_raw = [doc_text(b, e) for b, e in zip(docs["body_text"], docs["ex99_text"])]
    for v in variants:
        store = ScoreStore(model_name, scorer.revision, prompt_version(scorer.quant), v, meta=meta)
        if not store.parts():  # 还没有任何结果：meta.json 换成这次的设置（之前中断的运行可能用了别的分批参数）
            mp = store.dir / "meta.json"
            info = {**json.loads(mp.read_text()), **meta}
            mp.write_text(json.dumps(info, indent=2, ensure_ascii=False, default=str))
        stores[v] = store
        texts = texts_raw if v == "raw" else anonymize_docs(docs, texts_raw)
        done = store.done_ids()
        todo = [i for i, a in enumerate(docs["accession"]) if a not in done]
        todo.sort(key=lambda i: -len(texts[i]))  # 长的先跑：相近长度的公告放进同一个分块
        log(f"{model_name}（{scorer.device}，{v}，{prompt_version(scorer.quant)}）："
            f"{len(todo):,} 份待打分，{len(docs) - len(todo):,} 份已有")
        t0, ntok = time.time(), 0
        for s in range(0, len(todo), docs_per_part):
            idx = todo[s:s + docs_per_part]
            df = pd.DataFrame(scorer.score_texts([texts[i] for i in idx], log if s == 0 else None))
            df.insert(0, "accession", docs["accession"].iloc[idx].to_numpy())
            store.append(df)
            ntok += int(df["n_tokens"].sum())
            el = time.time() - t0
            done_n = s + len(idx)
            eta = el / done_n * (len(todo) - done_n) / 3600
            log(f"  {v}: {done_n:,}/{len(todo):,} 份，{el / done_n:.2f} 秒/份，"
                f"{ntok / el:,.0f} 正文 token/秒，显存峰值 {scorer.peak_gb():.1f} GB，预计还要 {eta:.1f} 小时")
    return stores


def main(argv=None):
    from text.build_docs import load_docs

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=tcfg.QWEN_MAC_MODEL)
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--batch-size", type=int, default=8, help="每批最多几段")
    ap.add_argument("--token-budget", type=int, default=16384, help="每批 条数 × 最长长度 的上限")
    ap.add_argument("--docs-per-part", type=int, default=200, help="每写一个分块的公告数（断点粒度）")
    ap.add_argument("--earnings-only", action="store_true")
    ap.add_argument("--sample", type=int, default=None, help="随机抽 N 份（种子固定），Mac 调试用")
    ap.add_argument("--variants", nargs="+", default=["raw"], choices=["raw", "anon"])
    ap.add_argument("--quant", default="none", choices=QUANT_CHOICES)
    args = ap.parse_args(argv)
    docs = load_docs(columns=["accession", "cik", "tickers", "company", "is_earnings", "body_text",
                              "ex99_text", "available_date"])
    if args.earnings_only or args.sample:
        docs = docs[docs["is_earnings"]]
    docs = docs.drop_duplicates("accession").sort_values("available_date").reset_index(drop=True)
    if args.sample:
        docs = sample_for_llm(docs, args.sample)
    run(docs, args.model, args.variants, args.device, args.dtype, args.batch_size,
        args.token_budget, args.docs_per_part, args.quant)


if __name__ == "__main__":
    main()
