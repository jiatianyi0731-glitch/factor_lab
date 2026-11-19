"""T1：下载标普 500 成分股 2015 年至今的全部 8-K（可断点续传，适合后台跑）。

    .venv/bin/python -m text.download_8k                 # 列公告 + 下载（业绩公告 Item 2.02 优先）
    .venv/bin/python -m text.download_8k --list-only     # 只更新公告列表
    .venv/bin/python -m text.download_8k --limit 50      # 试跑

输出（都在 ``data/cache/edgar/``，不进 git）：

* ``filings_8k.parquet`` —— 每份 8-K 一行：cik, tickers, accession, form, filing_date,
  acceptance_raw, items, primary_doc, … 以及对齐后的 acceptance_et / reaction_date / available_date；
* ``www/Archives/...`` —— 主文件、EX-99.1 和索引页的原始文件（gzip）；
* ``download.log`` —— 进度日志。

下载完成后运行 ``python -m text.build_docs`` 解析成正文表。
"""
from __future__ import annotations

import argparse
import time

import pandas as pd

from data.universe import load_constituents
from text import config as tcfg
from text.align import align_filings
from text.edgar import EdgarClient, bulk_download, list_filings, ticker_cik_map


def sp500_ciks(client: EdgarClient) -> pd.DataFrame:
    """成分股（第 1 步的快照）→ CIK。一个 CIK 可能对应多个代码（GOOGL/GOOG）。"""
    cons = load_constituents()[["ticker", "name"]]
    m = ticker_cik_map(client)
    out = cons.merge(m, on="ticker", how="left")
    return out


def build_filings_table(client: EdgarClient, log=print) -> pd.DataFrame:
    tick = sp500_ciks(client)
    missing = tick[tick["cik"].isna()]["ticker"].tolist()
    if missing:
        log(f"对照表里找不到 CIK 的代码：{missing}")
    tick = tick.dropna(subset=["cik"]).astype({"cik": int})
    tickers_by_cik = tick.groupby("cik")["ticker"].apply(lambda s: ",".join(sorted(s)))
    frames = []
    for i, cik in enumerate(tickers_by_cik.index, 1):
        f = list_filings(client, cik, forms=("8-K",), start=tcfg.EDGAR_START)
        f["tickers"] = tickers_by_cik[cik]
        frames.append(f)
        if i % 50 == 0:
            log(f"  submissions {i}/{len(tickers_by_cik)}")
    df = pd.concat(frames, ignore_index=True)
    df["is_earnings"] = df["items"].fillna("").str.contains(r"\b2\.02\b")
    return align_filings(df)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list-only", action="store_true")
    ap.add_argument("--refresh-list", action="store_true", help="重新生成公告列表（submissions 仍读缓存）")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--earnings-only", action="store_true")
    args = ap.parse_args(argv)

    tcfg.EDGAR_CACHE.mkdir(parents=True, exist_ok=True)
    logf = open(tcfg.EDGAR_CACHE / "download.log", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    client = EdgarClient()
    log(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')} 开始，限速 {client.limiter.interval ** -1:.0f} 次/秒")
    if tcfg.FILINGS_TABLE.exists() and not args.refresh_list:
        filings = pd.read_parquet(tcfg.FILINGS_TABLE)
    else:
        filings = build_filings_table(client, log)
        filings.to_parquet(tcfg.FILINGS_TABLE)
    log(f"8-K 共 {len(filings):,} 份（{filings['cik'].nunique()} 家公司），"
        f"其中 Item 2.02 {int(filings['is_earnings'].sum()):,} 份")
    if args.list_only:
        return
    todo = filings.sort_values(["is_earnings", "acceptance_raw"], ascending=[False, True])
    if args.earnings_only:
        todo = todo[todo["is_earnings"]]
    if args.limit:
        todo = todo.head(args.limit)
    res = bulk_download(client, todo, doc_types=("EX-99.1",), workers=args.workers, log=log)
    errs = res[res.get("error").notna()] if "error" in res else res.iloc[:0]
    log(f"完成：{len(res) - len(errs):,} 份成功，{len(errs):,} 份失败")
    if len(errs):
        errs.to_csv(tcfg.EDGAR_CACHE / "download_errors.csv", index=False)
        log(errs["error"].str.slice(0, 80).value_counts().head(10).to_string())


if __name__ == "__main__":
    main()
