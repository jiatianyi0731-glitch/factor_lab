"""S1: download S&P 500 daily bars + SPY once, store a long table in the cache.

Usage (one-off, needs network)::

    python -m data.download            # constituents snapshot + all prices
    python -m data.download --refresh  # re-download even if the cache exists

Everything downstream only reads ``data/cache/prices.parquet`` through
:func:`data.loader.load_prices`; nothing re-downloads.

Output schema (long table, one row per date x ticker)::

    date (datetime64) | ticker (str) | open | high | low | close | adj_close | volume

``close`` is yfinance's split-adjusted close, ``adj_close`` is split- and
dividend-adjusted.  Rows where yfinance has no data are simply absent; the
loader aligns them to the SPY trading calendar and forward-fills <= 5 days.
"""
from __future__ import annotations

import argparse
import io
import time

import pandas as pd

import config

WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
UA = {"User-Agent": "factor_lab-research-script/0.1"}
FIELDS = {"Open": "open", "High": "high", "Low": "low", "Close": "close",
          "Adj Close": "adj_close", "Volume": "volume"}


WIKI_INDEX = "https://en.wikipedia.org/w/index.php"


def fetch_constituents(revision: int | None = config.WIKI_REVISION) -> pd.DataFrame:
    """Download the S&P 500 member list (and the changes table) from Wikipedia.

    By default this fetches the fixed page revision ``config.WIKI_REVISION`` so the
    universe is identical on every machine; ``revision=None`` fetches the live page.
    Writes ``data/cache/sp500_constituents.csv`` and ``data/cache/sp500_changes.csv``
    (third-party data: cached locally, never committed).
    """
    import requests

    if revision is None:
        html = requests.get(WIKI_URL, headers=UA, timeout=30).text
    else:
        html = requests.get(WIKI_INDEX, params={"title": "List_of_S&P_500_companies",
                                                "oldid": revision},
                            headers=UA, timeout=30).text
    tables = pd.read_html(io.StringIO(html))
    cons = tables[0].rename(columns={"Symbol": "ticker", "Security": "name",
                                     "GICS Sector": "sector",
                                     "GICS Sub-Industry": "sub_industry",
                                     "Date added": "date_added"})
    cons["ticker"] = cons["ticker"].str.replace(".", "-", regex=False)  # BRK.B -> BRK-B (yfinance)
    cons = cons[["ticker", "name", "sector", "sub_industry", "date_added"]]
    cons["snapshot_date"] = (config.WIKI_SNAPSHOT_DATE if revision == config.WIKI_REVISION
                             else str(pd.Timestamp.today().normalize().date()))
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cons.to_csv(config.CONSTITUENTS_PATH, index=False)
    if len(tables) > 1:
        tables[1].to_csv(config.CHANGES_PATH, index=False)
    return cons


def _download_batch(tickers: list[str], start: str, retries: int = 3) -> pd.DataFrame:
    import yfinance as yf

    for attempt in range(retries):
        try:
            raw = yf.download(tickers, start=start, auto_adjust=False, actions=False,
                              group_by="column", threads=True, progress=False)
            break
        except Exception as exc:  # network hiccups / rate limits
            if attempt == retries - 1:
                raise
            print(f"  retry {attempt + 1} after error: {exc}")
            time.sleep(10 * (attempt + 1))
    if raw.empty:
        return pd.DataFrame()
    if not isinstance(raw.columns, pd.MultiIndex):  # single ticker
        raw.columns = pd.MultiIndex.from_product([raw.columns, tickers])
    long = (raw.stack(level=1, future_stack=True)
               .rename_axis(["date", "ticker"]).reset_index())
    long = long.rename(columns=FIELDS)[["date", "ticker", *FIELDS.values()]]
    return long.dropna(subset=["adj_close"])


def download_prices(tickers: list[str], start: str = config.START_DATE,
                    batch_size: int = 50, pause: float = 2.0) -> pd.DataFrame:
    """Download daily bars for ``tickers`` in batches and return the long table."""
    parts = []
    for i in range(0, len(tickers), batch_size):
        batch = tickers[i:i + batch_size]
        print(f"batch {i // batch_size + 1}/{-(-len(tickers) // batch_size)}: {batch[0]}..{batch[-1]}")
        parts.append(_download_batch(batch, start))
        time.sleep(pause)
    df = pd.concat(parts, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None).dt.normalize()
    df["ticker"] = df["ticker"].astype(str)
    return df.sort_values(["date", "ticker"]).reset_index(drop=True)


def _ensure_vix(refresh: bool) -> None:
    """第 2 步和收尾要用的 VIX（^VIX）也一并下载，存在 data/cache/vix.parquet。"""
    from vol import settings as vs
    from vol.data import download_vix
    if refresh or not vs.VIX_PATH.exists():
        download_vix()


def main(refresh: bool = False) -> None:
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if refresh or not config.CONSTITUENTS_PATH.exists():
        cons = fetch_constituents()
        print(f"wrote {len(cons)} constituents (Wikipedia revision {config.WIKI_REVISION}) "
              f"-> {config.CONSTITUENTS_PATH}")
    else:
        cons = pd.read_csv(config.CONSTITUENTS_PATH)
    _ensure_vix(refresh)
    if config.PRICES_PATH.exists() and not refresh:
        print(f"{config.PRICES_PATH} exists; use --refresh to re-download")
        return
    tickers = sorted(set(cons["ticker"])) + [config.BENCHMARK]
    df = download_prices(tickers)
    missing = sorted(set(tickers) - set(df["ticker"]))
    if missing:
        print(f"no data for {len(missing)} tickers: {missing}")
    df.to_parquet(config.PRICES_PATH, index=False)
    print(f"wrote {len(df):,} rows, {df['ticker'].nunique()} tickers, "
          f"{df['date'].min().date()}..{df['date'].max().date()} -> {config.PRICES_PATH}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--refresh", action="store_true")
    main(p.parse_args().refresh)
