"""N1：下载标普 500 成分股 2005 年至今的 10-K 主文件（可断点续传，适合后台跑）。

    .venv/bin/python -m text.tenk_download              # 列年报 + 下载
    .venv/bin/python -m text.tenk_download --list-only  # 只生成年报列表
    .venv/bin/python -m text.tenk_download --limit 20   # 试跑

复用第 4 步的 EDGAR 管道（``text.edgar``）：同一个跨进程限速器（合计每秒 8 次）、
5xx/限流时退避重试、原始文件 gzip 缓存在 ``data/cache/edgar/www/Archives/...``，已下载的不重复下载。
每份 10-K 只下主文件（``doc_types=()``，1 次请求，不请求索引页）。

10-K 可以一直下到现在（保留集的年报留给项目收尾时用），分析脚本只用开发期。

输出：``data/cache/edgar/filings_10k.parquet``（每份 10-K 一行：cik, tickers, accession, form,
filing_date, report_date, acceptance_raw, primary_doc, … 以及对齐后的 acceptance_et /
reaction_date / available_date）；日志 ``data/cache/edgar/download_10k.log``。
"""
from __future__ import annotations

import argparse
import time

import pandas as pd

from text import config as tcfg
from text import network_config as ncfg
from text.align import align_filings
from text.download_8k import sp500_ciks
from text.edgar import EdgarClient, bulk_download, list_filings


def build_10k_table(client: EdgarClient, log=print) -> pd.DataFrame:
    tick = sp500_ciks(client)
    missing = tick[tick["cik"].isna()]["ticker"].tolist()
    if missing:
        log(f"对照表里找不到 CIK 的代码：{missing}")
    tick = tick.dropna(subset=["cik"]).astype({"cik": int})
    tickers_by_cik = tick.groupby("cik")["ticker"].apply(lambda s: ",".join(sorted(s)))
    frames = []
    for i, cik in enumerate(tickers_by_cik.index, 1):
        f = list_filings(client, cik, forms=ncfg.TENK_FORMS, start=ncfg.TENK_START)
        f["tickers"] = tickers_by_cik[cik]
        frames.append(f)
        if i % 100 == 0:
            log(f"  submissions {i}/{len(tickers_by_cik)}")
    df = pd.concat(frames, ignore_index=True)
    return align_filings(df)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list-only", action="store_true")
    ap.add_argument("--refresh-list", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args(argv)

    tcfg.EDGAR_CACHE.mkdir(parents=True, exist_ok=True)
    logf = open(tcfg.EDGAR_CACHE / "download_10k.log", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    client = EdgarClient()
    log(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')} 开始（10-K）")
    if ncfg.TENK_TABLE.exists() and not args.refresh_list:
        filings = pd.read_parquet(ncfg.TENK_TABLE)
    else:
        filings = build_10k_table(client, log)
        filings.to_parquet(ncfg.TENK_TABLE)
    log(f"10-K 共 {len(filings):,} 份（{filings['cik'].nunique()} 家公司）；"
        f"按表单：{filings['form'].value_counts().to_dict()}")
    if args.list_only:
        return
    todo = filings.sort_values("acceptance_raw")
    if args.limit:
        todo = todo.head(args.limit)
    res = bulk_download(client, todo, doc_types=(), workers=args.workers, log=log)
    errs = res[res["error"].notna()] if "error" in res else res.iloc[:0]
    log(f"完成：{len(res) - len(errs):,} 份成功，{len(errs):,} 份失败")
    if len(errs):
        errs.to_csv(tcfg.EDGAR_CACHE / "download_10k_errors.csv", index=False)
        log(errs["error"].str.slice(0, 80).value_counts().head(10).to_string())


if __name__ == "__main__":
    main()
