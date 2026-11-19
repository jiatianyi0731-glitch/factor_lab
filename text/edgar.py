"""SEC EDGAR 下载管道（第 4 步 8-K、第 5 步 10-K 共用）。

公共接口::

    from text.edgar import EdgarClient, ticker_cik_map, list_filings, filing_index, download_filing

    client = EdgarClient()                         # User-Agent 从 text/sec_ua.local 或 $SEC_USER_AGENT 读
    ciks = ticker_cik_map(client)                  # ticker -> cik, title
    f = list_filings(client, 320193, forms=("10-K",), start="2015-01-01")   # 一家公司的全部 10-K
    docs = download_filing(client, f.iloc[0], doc_types=())                 # 只要主文件
    docs["primary"].read_bytes()

    # 批量（断点续传：已下载的跳过）
    bulk_download(client, filings_df, doc_types=("EX-99.1",), workers=4)

设计要点

* **频率限制**：所有请求经过同一个限速器，默认每秒不超过 8 次（SEC 上限 10 次）。
  被限流（HTTP 403/429）或服务器错误（5xx）时指数退避重试。
* **User-Agent**：SEC 要求写真实姓名和邮箱。不写进代码，从不进 git 的
  ``text/sec_ua.local``（一行）或环境变量 ``SEC_USER_AGENT`` 读取。
* **缓存**：原始文件存在 ``data/cache/edgar/`` 下，路径和 SEC 的 URL 一一对应，
  先写临时文件再改名，进程中断也不会留下半个文件。已经存在的文件不重复下载。
  每份公告下载完成后写一个 ``_done.json``，批量下载靠它断点续传。
* **submissions 接口**：``data.sec.gov/submissions/CIK##########.json`` 只在
  ``filings.recent`` 里放最近的约 1000 份，更早的在 ``filings.files`` 列出的分页文件里，
  :func:`list_filings` 会把它们都取回来再按表单类型和日期过滤。
"""
from __future__ import annotations

import gzip
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable

import pandas as pd

from text import config as tcfg

SEC_WWW = "https://www.sec.gov"
SEC_DATA = "https://data.sec.gov"
TICKERS_URL = f"{SEC_WWW}/files/company_tickers.json"


# ----------------------------------------------------------------------------
# 客户端：User-Agent、限速、重试、磁盘缓存
# ----------------------------------------------------------------------------
def load_user_agent(path: Path = tcfg.UA_FILE) -> str:
    """读取 User-Agent（"姓名 邮箱"）。优先环境变量 ``SEC_USER_AGENT``，其次 ``text/sec_ua.local``。"""
    ua = os.environ.get("SEC_USER_AGENT", "").strip()
    if not ua and Path(path).exists():
        ua = Path(path).read_text(encoding="utf-8").strip().splitlines()[0].strip()
    if not ua or "@" not in ua:
        raise RuntimeError(
            "没有可用的 SEC User-Agent。请在 text/sec_ua.local 写一行「姓名 邮箱」，"
            "或设置环境变量 SEC_USER_AGENT（SEC fair access 要求写真实联系方式）。")
    return ua


class RateLimiter:
    """跨线程、跨进程的最小间隔限速器：任意两次请求的开始时间至少相隔 1/max_per_sec 秒。

    「下一次允许请求的时刻」存在一个共享文件里（默认 ``data/cache/edgar/.ratelimit``），
    用 ``fcntl`` 文件锁保护，所以同一台机器上同时运行的多个下载进程（例如第 4 步和
    第 5 步）加起来也不会超过上限。``lock_path=None`` 时只在本进程内限速。
    """

    def __init__(self, max_per_sec: float, lock_path: Path | None = None):
        self.interval = 1.0 / max_per_sec
        self._lock = threading.Lock()
        self._next = 0.0
        self.lock_path = Path(lock_path) if lock_path else None
        if self.lock_path:
            self.lock_path.parent.mkdir(parents=True, exist_ok=True)
            self.lock_path.touch(exist_ok=True)

    def _reserve(self) -> float:
        """预约一个请求时刻（墙上时间），返回它。"""
        if self.lock_path is None:
            now = time.time()
            t = max(now, self._next)
            self._next = t + self.interval
            return t
        import fcntl

        with open(self.lock_path, "r+") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                raw = fh.read().strip()
                nxt = float(raw) if raw else 0.0
                now = time.time()
                t = max(now, nxt)
                fh.seek(0)
                fh.truncate()
                fh.write(repr(t + self.interval))
                fh.flush()
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)
        return t

    def wait(self) -> None:
        with self._lock:
            t = self._reserve()
        delay = t - time.time()
        if delay > 0:
            time.sleep(delay)


class EdgarClient:
    """带限速、重试和磁盘缓存的 SEC HTTP 客户端。

    ``get(url)`` 返回字节内容；同一个 URL 第二次请求直接读缓存。缓存路径由 URL
    决定（``www.sec.gov/Archives/...`` → ``cache_dir/Archives/...``），用 gzip 压缩存储。
    """

    def __init__(self, user_agent: str | None = None,
                 max_per_sec: float = tcfg.MAX_REQUESTS_PER_SEC,
                 cache_dir: Path = tcfg.EDGAR_CACHE, max_retries: int = 6,
                 timeout: float = 30.0, session=None, offline: bool = False):
        import requests

        if max_per_sec > 10:
            raise ValueError("SEC fair access 上限是每秒 10 次")
        self.cache_dir = Path(cache_dir)
        self.offline = offline
        self.user_agent = None if offline else (user_agent or load_user_agent())
        self.limiter = RateLimiter(max_per_sec, None if offline else self.cache_dir / ".ratelimit")
        self.max_retries = max_retries
        self.timeout = timeout
        self.session = session or requests.Session()
        if self.user_agent:
            self.session.headers.update({"User-Agent": self.user_agent,
                                         "Accept-Encoding": "gzip, deflate"})
        self.n_requests = 0
        self._count_lock = threading.Lock()

    # -- cache ---------------------------------------------------------------
    def cache_path(self, url: str) -> Path:
        m = re.match(r"https?://(www\.sec\.gov|data\.sec\.gov)/(.*)$", url)
        if not m:
            raise ValueError(f"不是 SEC 的 URL：{url}")
        host, rest = m.groups()
        rest = rest.split("?")[0]
        sub = "data" if host.startswith("data") else "www"
        return self.cache_dir / sub / (rest + ".gz")

    def cached(self, url: str) -> bool:
        return self.cache_path(url).exists()

    def get(self, url: str, refresh: bool = False) -> bytes:
        """下载 ``url``（有缓存就读缓存）。404 抛 ``FileNotFoundError``。"""
        path = self.cache_path(url)
        if path.exists() and not refresh:
            with gzip.open(path, "rb") as fh:
                return fh.read()
        if self.offline:
            raise FileNotFoundError(f"离线模式，缓存里没有：{url}")
        body = self._fetch(url)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}_{threading.get_ident()}")
        with gzip.open(tmp, "wb", compresslevel=6) as fh:
            fh.write(body)
        os.replace(tmp, path)
        return body

    def get_json(self, url: str, refresh: bool = False):
        return json.loads(self.get(url, refresh=refresh))

    def _fetch(self, url: str) -> bytes:
        delay = 2.0
        for attempt in range(self.max_retries):
            self.limiter.wait()
            with self._count_lock:
                self.n_requests += 1
            try:
                r = self.session.get(url, timeout=self.timeout)
            except Exception as exc:  # 网络错误：退避重试
                err = exc
            else:
                if r.status_code == 200:
                    return r.content
                if r.status_code == 404:
                    raise FileNotFoundError(url)
                err = RuntimeError(f"HTTP {r.status_code} {url}")
                if r.status_code in (403, 429):  # SEC 限流时返回 403
                    delay = max(delay, 10.0)
                elif r.status_code < 500:
                    raise err
            time.sleep(delay)
            delay = min(delay * 2, 120.0)
        raise err


# ----------------------------------------------------------------------------
# 股票代码 ↔ CIK，submissions
# ----------------------------------------------------------------------------
def ticker_cik_map(client: EdgarClient, refresh: bool = False) -> pd.DataFrame:
    """SEC 的股票代码与 CIK 对照表：列 ``ticker``（SEC 写法，如 BRK-B）、``cik``（int）、``title``。"""
    raw = client.get_json(TICKERS_URL, refresh=refresh)
    df = pd.DataFrame(list(raw.values())).rename(columns={"cik_str": "cik"})
    df["ticker"] = df["ticker"].str.upper().str.replace(".", "-", regex=False)
    return df[["ticker", "cik", "title"]].drop_duplicates("ticker").reset_index(drop=True)


def submissions(client: EdgarClient, cik: int, refresh: bool = False) -> dict:
    """``data.sec.gov/submissions/CIK##########.json``（公司信息 + 最近的公告列表）。"""
    return client.get_json(f"{SEC_DATA}/submissions/CIK{int(cik):010d}.json", refresh=refresh)


_FILING_COLS = {
    "accessionNumber": "accession", "form": "form", "filingDate": "filing_date",
    "reportDate": "report_date", "acceptanceDateTime": "acceptance_raw", "items": "items",
    "primaryDocument": "primary_doc", "primaryDocDescription": "primary_desc", "size": "size",
}


def list_filings(client: EdgarClient, cik: int, forms: Iterable[str] = ("8-K",),
                 start: str | None = tcfg.EDGAR_START, end: str | None = None,
                 refresh: bool = False) -> pd.DataFrame:
    """一家公司指定表单类型的全部公告（包括 submissions 分页里的旧公告）。

    ``forms`` 按表单类型精确匹配（"8-K" 不包括 "8-K/A"；要修订版就把 "8-K/A" 也写上）。
    ``start``/``end`` 按 filingDate 过滤（闭区间）。返回列：cik, accession, form,
    filing_date, report_date, acceptance_raw（SEC 原样字符串）, items, primary_doc,
    primary_desc, size, company。
    """
    sub = submissions(client, cik, refresh=refresh)
    frames = [pd.DataFrame(sub["filings"]["recent"])]
    for f in sub["filings"].get("files", []):
        # 分页文件覆盖的时间段在 filingFrom/filingTo；整页都早于 start 的可以跳过
        if start is not None and f.get("filingTo") and f["filingTo"] < start:
            continue
        frames.append(pd.DataFrame(client.get_json(f"{SEC_DATA}/submissions/{f['name']}",
                                                   refresh=refresh)))
    df = pd.concat(frames, ignore_index=True)
    if df.empty:
        return pd.DataFrame(columns=["cik", *_FILING_COLS.values(), "company"])
    df = df[[c for c in _FILING_COLS if c in df.columns]].rename(columns=_FILING_COLS)
    forms = set(forms)
    df = df[df["form"].isin(forms)]
    if start is not None:
        df = df[df["filing_date"] >= start]
    if end is not None:
        df = df[df["filing_date"] <= end]
    df.insert(0, "cik", int(cik))
    df["company"] = sub.get("name", "")
    return df.drop_duplicates("accession").sort_values("acceptance_raw").reset_index(drop=True)


def company_names(client: EdgarClient, cik: int) -> list[str]:
    """公司现名和曾用名（submissions 的 name 和 formerNames），匿名化时用。"""
    sub = submissions(client, cik)
    names = [sub.get("name", "")] + [f.get("name", "") for f in sub.get("formerNames", [])]
    return [n for n in dict.fromkeys(names) if n]


# ----------------------------------------------------------------------------
# 单份公告：索引页、文件下载
# ----------------------------------------------------------------------------
def archive_dir(cik: int, accession: str) -> str:
    return f"{SEC_WWW}/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}"


def normalize_doc_type(t: str) -> str:
    """把附件类型写法统一：'EX-99.01' / 'EX-99.1 ' / 'ex-99.1' → 'EX-99.1'。"""
    t = (t or "").strip().upper()
    m = re.match(r"^EX-(\d+)(?:\.0*(\d+))?", t)
    if m:
        return f"EX-{int(m.group(1))}" + (f".{int(m.group(2))}" if m.group(2) else "")
    return t


def filing_index(client: EdgarClient, cik: int, accession: str) -> tuple[pd.DataFrame, dict]:
    """解析公告的索引页 ``{accession}-index.htm``。

    返回 ``(docs, header)``：``docs`` 每行一个文件（seq, description, document, type,
    type_norm, size）；``header`` 是页头信息（如 ``Accepted``、``Filing Date``、
    ``Period of Report``、``Items``），T2 人工核对接收时间时用。
    """
    from lxml import html as lh

    url = f"{archive_dir(cik, accession)}/{accession}-index.htm"
    tree = lh.fromstring(client.get(url))
    header = {}
    for grp in tree.xpath('//div[@class="formGrouping"]'):
        heads = grp.xpath('./div[@class="infoHead"]')
        infos = grp.xpath('./div[@class="info"]')
        for h, i in zip(heads, infos):
            header[h.text_content().strip()] = " ".join(i.text_content().split())
    rows = []
    for tbl in tree.xpath('//table[@class="tableFile"]'):
        if "Document Format Files" not in (tbl.get("summary") or ""):
            continue
        for tr in tbl.xpath(".//tr")[1:]:
            tds = tr.xpath("./td")
            if len(tds) < 5:
                continue
            a = tds[2].xpath(".//a/@href")
            href = a[0] if a else ""
            href = href.replace("/ix?doc=", "")
            doc = href.rsplit("/", 1)[-1] if href else tds[2].text_content().strip()
            rows.append({"seq": tds[0].text_content().strip(),
                         "description": tds[1].text_content().strip(),
                         "document": doc.split(" ")[0],
                         "type": tds[3].text_content().strip(),
                         "size": tds[4].text_content().strip()})
    docs = pd.DataFrame(rows, columns=["seq", "description", "document", "type", "size"])
    docs["type_norm"] = docs["type"].map(normalize_doc_type)
    return docs, header


def _done_path(client: EdgarClient, cik: int, accession: str) -> Path:
    return client.cache_path(f"{archive_dir(cik, accession)}/_done.json").with_suffix("")


def download_filing(client: EdgarClient, filing, doc_types: Iterable[str] = ("EX-99.1",),
                    fallback_ex99: bool = True) -> dict:
    """下载一份公告的主文件和指定类型的附件。

    ``filing`` 是 :func:`list_filings` 的一行（需要 cik, accession, primary_doc）。
    ``doc_types`` 是要下载的附件类型（统一写法，见 :func:`normalize_doc_type`）；
    传空元组就只下载主文件，也不请求索引页（第 5 步 10-K 用这种方式）。
    ``fallback_ex99=True`` 时，如果没有 EX-99.1 但有 EX-99，就用 EX-99。

    返回 ``{"primary": 文件名, "EX-99.1": 文件名或 None, "accepted": 索引页上的接收时间}``，
    同时写入 ``_done.json``，下次直接读它（断点续传）。
    """
    cik, acc = int(filing["cik"]), filing["accession"]
    done = _done_path(client, cik, acc)
    if done.exists():
        return json.loads(done.read_text())
    base = archive_dir(cik, acc)
    out = {"cik": cik, "accession": acc, "primary": filing["primary_doc"]}
    client.get(f"{base}/{filing['primary_doc']}")
    doc_types = tuple(normalize_doc_type(t) for t in doc_types)
    if doc_types:
        docs, header = filing_index(client, cik, acc)
        out["accepted"] = header.get("Accepted")
        for t in doc_types:
            hit = docs[docs["type_norm"] == t]
            if hit.empty and fallback_ex99 and t == "EX-99.1":
                hit = docs[docs["type_norm"] == "EX-99"]
            name = hit["document"].iloc[0] if len(hit) else None
            if name and name != filing["primary_doc"] and re.search(r"\.(htm|html|txt)$", name, re.I):
                client.get(f"{base}/{name}")
            else:
                name = None
            out[t] = name
    done.parent.mkdir(parents=True, exist_ok=True)
    done.write_text(json.dumps(out))
    return out


def read_document(client: EdgarClient, cik: int, accession: str, name: str) -> bytes:
    """从缓存（或网络）读取公告里的一个文件。"""
    return client.get(f"{archive_dir(cik, accession)}/{name}")


def bulk_download(client: EdgarClient, filings: pd.DataFrame,
                  doc_types: Iterable[str] = ("EX-99.1",), workers: int = 4,
                  log_every: int = 200, log=print) -> pd.DataFrame:
    """批量下载（多线程共用一个限速器，所以总频率仍不超过上限）。可以随时中断再运行。

    返回每份公告的下载结果（:func:`download_filing` 的返回值）；失败的记在 ``error`` 列。
    """
    doc_types = tuple(doc_types)
    results, t0, n, req0 = [], time.time(), len(filings), client.n_requests
    rows = filings.to_dict("records")
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(download_filing, client, r, doc_types): r for r in rows}
        for i, fut in enumerate(as_completed(futs), 1):
            r = futs[fut]
            try:
                results.append(fut.result())
            except Exception as exc:  # 记下来，继续下一份
                results.append({"cik": r["cik"], "accession": r["accession"],
                                "error": f"{type(exc).__name__}: {exc}"})
            if i % log_every == 0 or i == n:
                el = time.time() - t0
                nreq = client.n_requests - req0
                log(f"[{time.strftime('%H:%M:%S')}] {i}/{n} 份，本批 {nreq} 次请求，"
                    f"{nreq / max(el, 1e-9):.1f} 次/秒，已用 {el / 60:.1f} 分钟")
    return pd.DataFrame(results)
