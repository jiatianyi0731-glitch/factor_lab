"""把已下载的 8-K 原始文件解析成正文表（离线，只读缓存）。

    .venv/bin/python -m text.build_docs            # 全部已下载的公告
    .venv/bin/python -m text.build_docs --years 2023 2024

输出 ``data/cache/edgar/docs_8k/{year}.parquet``，每份公告一行：
accession, cik, tickers, items, is_earnings, acceptance_raw, acceptance_et,
reaction_date, available_date, company, body_text（8-K 主文件 Item 部分，去掉 9.01）,
ex99_text（EX-99.1 正文，没有则为空）, has_ex99。
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from text import config as tcfg
from text.edgar import EdgarClient, _done_path, read_document
from text.parse import extract_8k_body, html_to_text

DOCS_DIR = tcfg.EDGAR_CACHE / "docs_8k"


def _parse_one(rec: dict) -> dict | None:
    client = EdgarClient(offline=True)
    done = _done_path(client, rec["cik"], rec["accession"])
    if not done.exists():
        return None
    meta = json.loads(done.read_text())
    try:
        body = html_to_text(read_document(client, rec["cik"], rec["accession"], meta["primary"]))
        ex = meta.get("EX-99.1")
        ex_text = html_to_text(read_document(client, rec["cik"], rec["accession"], ex)) if ex else ""
    except Exception as exc:  # 个别文件坏了：记下来，不中断
        return {"accession": rec["accession"], "parse_error": f"{type(exc).__name__}: {exc}"}
    return {"accession": rec["accession"], "body_text": extract_8k_body(body),
            "ex99_text": ex_text, "has_ex99": bool(ex), "accepted_index": meta.get("accepted"),
            "parse_error": None}


def load_docs(years=None, columns=None) -> pd.DataFrame:
    """读正文表（可以只读某些年份 / 某些列）。"""
    files = sorted(DOCS_DIR.glob("*.parquet"))
    if years is not None:
        files = [f for f in files if int(f.stem) in set(years)]
    if not files:
        raise FileNotFoundError("还没有正文表：先运行 python -m text.download_8k 和 python -m text.build_docs")
    return pd.concat([pd.read_parquet(f, columns=columns) for f in files], ignore_index=True)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--years", type=int, nargs="*")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    filings = pd.read_parquet(tcfg.FILINGS_TABLE)
    filings["year"] = pd.to_datetime(filings["filing_date"]).dt.year
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    years = args.years or sorted(filings["year"].unique())
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for y in years:
            f = filings[filings["year"] == y]
            recs = f[["cik", "accession"]].to_dict("records")
            parsed = [r for r in ex.map(_parse_one, recs, chunksize=32) if r is not None]
            if not parsed:
                print(f"{y}: 没有已下载的公告")
                continue
            p = pd.DataFrame(parsed)
            out = f.drop(columns=["year"]).merge(p, on="accession", how="inner")
            out.to_parquet(DOCS_DIR / f"{y}.parquet")
            n_err = int(out["parse_error"].notna().sum())
            print(f"{y}: {len(out):,}/{len(f):,} 份已解析，{int(out['has_ex99'].sum()):,} 份有 EX-99.1，"
                  f"解析失败 {n_err}")


if __name__ == "__main__":
    main()
