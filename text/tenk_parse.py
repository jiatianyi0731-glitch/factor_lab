"""N1：从 10-K 主文件里抽出 Item 1（Business，业务描述），存成正文表（离线，只读缓存）。

    .venv/bin/python -m text.tenk_parse            # 解析全部已下载的 10-K → docs_10k_item1.parquet

抽取规则（:func:`extract_item1`）：

1. HTML → 纯文本用第 4 步的 ``text.parse.html_to_text``（去掉脚本、隐藏的 XBRL、数字为主的表格）。
2. 找所有「行首的 Item 1 … Business」标题（前面不能是引号，排除正文里的交叉引用）（允许 "Items 1 and 2. Business and Properties"、
   标题和 Business 之间有换行、没有标点等写法；排除 Item 1A/1B），从每个标题到下一个
   「行首的 Item 1A / 1B / 2 / 3」为一段，取最长的一段。目录里的标题只有一行长，取最长段就跳过了目录。
   后面找不到收尾标题的段（多是 MD&A 里行首的交叉引用，会一直延伸到文末）只在没有别的段可用时才用。
3. 如果还不到 ``MIN_ITEM1_CHARS``，退回整份文件的正文（``whole_doc``，只取开头 ``MAX_CHUNKS`` 段）：
   多是交叉索引格式的银行年报（Item 1 的内容在年报正文里、不在 Item 1 标题下）或者标题不带编号。
   第 4 步的 ``extract_10k_item1`` 在这些文件上会抓到「目录一直到文末」，所以不用它。
4. 整份文件也太短的记为失败（``ok = False``），那一年这家公司沿用上一份年报的向量（不超过 ``STALE_DAYS``）。
"""
from __future__ import annotations

import argparse
import re
import time
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from text import network_config as ncfg
from text.parse import html_to_text

_PREFIX = r"^[^\w\n“”\"'‘’]{0,10}(?:part\s*i\s*[.,:\-–—]?\s*)?"
_START = re.compile(
    _PREFIX + r"items?\s*1(?![0-9]|\s*[ab]\b)[.:\-–—\s]{0,4}"
    r"(?:(?:and|&)\s*(?:items?\s*)?2[.:\-–—\s]{0,4})?(?:\(?\w+\)?\s*){0,2}busines\s*s",
    re.I | re.M)
_END = re.compile(_PREFIX + r"item\s*(?:1\s*a|1\s*b|2|3)(?![0-9])\b", re.I | re.M)
_WS = re.compile(r"[ \t ]+")


def extract_item1(text: str, min_chars: int = ncfg.MIN_ITEM1_CHARS, max_chars: int = 200_000) -> tuple[str, str]:
    """返回 ``(Item 1 正文, 方法)``。

    方法 "main"：找到了 Item 1 标题；"whole_doc"：找不到（或太短），退回整份文件的正文
    （交叉索引格式的银行年报、标题不带 Item 编号的年报），向量化时只取前 ``MAX_CHUNKS`` 段；
    "fail"：整份文件也不到 ``min_chars``。
    """
    ended, open_ = "", ""
    for m in _START.finditer(text):
        st = m.end()
        end = _END.search(text, st)
        if end:
            seg = text[st: end.start()].strip()
            if len(seg) > len(ended):
                ended = seg
        else:
            seg = text[st: st + max_chars].strip()
            if len(seg) > len(open_):
                open_ = seg
    # 优先用后面有 Item 1A/1B/2/3 标题收尾的段：没有收尾的段多半是正文里行首的交叉引用
    # （例如 MD&A 里的 “see Item 1. Business – Regulation”），会一直延伸到文末
    best = ended if len(ended) >= min_chars else open_
    best = best[:max_chars]
    if len(best) >= min_chars:
        return best, "main"
    whole = text.strip()[:max_chars]
    if len(whole) >= min_chars:
        return whole, "whole_doc"
    return whole, "fail"


def clean(text: str) -> str:
    """压缩空白，去掉孤立的页码行。"""
    lines = []
    for ln in text.splitlines():
        ln = _WS.sub(" ", ln).strip()
        if not ln or re.fullmatch(r"(page\s*)?[-–]?\s*\d{1,3}\s*[-–]?|table of contents", ln, re.I):
            continue
        lines.append(ln)
    return "\n".join(lines)


def _parse_one(args):
    cik, acc, primary = args
    from text.edgar import EdgarClient, read_document

    c = EdgarClient(offline=True)       # 只读缓存，不联网
    try:
        raw = read_document(c, cik, acc, primary)
    except FileNotFoundError:
        return {"accession": acc, "item1": "", "method": "missing", "n_chars": 0}
    txt = html_to_text(raw)
    item1, method = extract_item1(txt)
    item1 = clean(item1)
    return {"accession": acc, "item1": item1, "method": method, "n_chars": len(item1),
            "n_words": len(item1.split()), "doc_chars": len(txt)}


def build_docs(filings: pd.DataFrame, workers: int = 6, log=print) -> pd.DataFrame:
    jobs = list(zip(filings["cik"], filings["accession"], filings["primary_doc"]))
    out, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, r in enumerate(ex.map(_parse_one, jobs, chunksize=8), 1):
            out.append(r)
            if i % 1000 == 0:
                log(f"  解析 {i}/{len(jobs)}，{(time.time() - t0) / 60:.1f} 分钟")
    df = pd.DataFrame(out)
    meta = filings[["cik", "tickers", "accession", "form", "filing_date", "report_date",
                    "acceptance_et", "available_date", "company"]]
    df = meta.merge(df, on="accession", how="left")
    df["ok"] = df["method"].isin(["main", "whole_doc"])
    return df


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args(argv)
    filings = pd.read_parquet(ncfg.TENK_TABLE)
    df = build_docs(filings, workers=args.workers)
    df.to_parquet(ncfg.TENK_DOCS)
    print(df["method"].value_counts().to_string())
    print(df.groupby(df["filing_date"].str[:4])["ok"].mean().round(3).to_string())


if __name__ == "__main__":
    main()
