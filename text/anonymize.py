"""T4：匿名化——把公司名、股票代码、产品名换成占位符，减少大模型凭记忆作答。

替换规则（按顺序）：

1. 公司名：SEC 登记名、曾用名、成分股表里的名字，以及去掉 Inc./Corporation/
   Holdings 等后缀后的简称（至少 3 个字符），一律换成 ``Company A``；所有格
   （"Apple's"）一起处理。
2. 股票代码：独立出现、全大写的代码（以及 "NASDAQ: AAPL" 这样的写法）换成 ``TICKER-A``。
   太短又是常见英文词的代码（如 "A"、"ALL"、"ON"）只替换 "交易所: 代码" 和括号里的写法。
3. 产品名：带 ®、™、(R)、(TM) 的词组视为商标/产品名，在全文里换成
   ``Product 1``、``Product 2``…（同一个名字用同一个编号）。

日期、金额、行业词不处理，所以模型仍可能从「2020 年第二季度、疫情」之类的
上下文推断出公司和结果。这一点写在 README 里。
"""
from __future__ import annotations

import re

_SUFFIX = re.compile(
    r"[,\s]+(inc|incorporated|corp|corporation|co|company|companies|ltd|limited|plc|llc|l\.p|lp|"
    r"n\.v|s\.a|ag|se|holdings?|group|trust|the)\.?$", re.I)
_COMMON_WORD_TICKERS = {
    "A", "ALL", "ON", "IT", "ARE", "CAT", "KEY", "LOW", "MAR", "MO", "NOW", "PH", "PM", "SO", "T",
    "TECH", "BALL", "HAS", "WELL", "D", "F", "K", "L", "O", "C", "V", "J", "DAY", "GE", "HD", "MS",
    "UPS", "EL", "ED", "AN", "AM", "BE", "DO", "GO", "IR", "MA", "PG", "RE", "ROK", "STE", "WAT",
}
_TRADEMARK = re.compile(
    r"((?:[A-Z][\w\-+&.]*|[a-z]+[A-Z][\w\-+]*)(?:\s+(?:[A-Z0-9][\w\-+&.]*)){0,3})\s*(?:®|™|\(R\)|\(TM\))")


def name_variants(names) -> list[str]:
    """公司名的各种写法：原名、去掉后缀的简称（可以连续去掉多个后缀）。"""
    out = set()
    for n in names:
        n = (n or "").strip()
        if not n:
            continue
        n = re.sub(r"\s*/[A-Z]{2}/?$", "", n)  # SEC 名字结尾的州代码，如 "APPLE INC /CA/"
        cur = n
        out.add(cur)
        while True:
            nxt = _SUFFIX.sub("", cur).strip(" ,.")
            if nxt == cur or len(nxt) < 3:
                break
            out.add(nxt)
            cur = nxt
    # 长的先替换，避免 "Apple" 先把 "Apple Inc." 拆开
    return sorted(out, key=len, reverse=True)


def anonymize(text: str, names, tickers, company_tag: str = "Company A",
              ticker_tag: str = "TICKER-A") -> tuple[str, dict]:
    """返回 ``(匿名化后的文本, 统计)``；统计里有每类替换的次数。"""
    stats = {"company": 0, "ticker": 0, "product": 0}
    # 1) 产品名（先做，避免公司名替换后把 "Apple Watch®" 变成 "Company A Watch®"）
    products: dict[str, str] = {}
    for m in _TRADEMARK.finditer(text):
        p = m.group(1).strip()
        if len(p) >= 3 and p not in products:
            products[p] = f"Product {len(products) + 1}"
    for p in sorted(products, key=len, reverse=True):
        pat = re.compile(r"(?<![\w])" + re.escape(p) + r"(?:\s*(?:®|™|\(R\)|\(TM\)))?(?![\w])")
        text, k = pat.subn(products[p], text)
        stats["product"] += k
    # 2) 公司名（忽略大小写，含所有格）
    for n in name_variants(names):
        pat = re.compile(r"(?<![\w])" + re.escape(n) + r"(?![\w])", re.I)
        text, k = pat.subn(company_tag, text)
        stats["company"] += k
    # 3) 股票代码
    for t in tickers:
        t = t.strip().upper()
        if not t:
            continue
        alts = {t, t.replace("-", "."), t.replace("-", "")}
        for a in sorted(alts, key=len, reverse=True):
            esc = re.escape(a)
            ctx = re.compile(r"((?:NYSE|NASDAQ|Nasdaq|NYSE American|Cboe|BZX)\s*(?:GS|GM|CM)?\s*[:\-]\s*)" + esc + r"\b")
            text, k = ctx.subn(r"\1" + ticker_tag, text)
            stats["ticker"] += k
            text, k = re.subn(r"\(\s*" + esc + r"\s*\)", f"({ticker_tag})", text)
            stats["ticker"] += k
            if a not in _COMMON_WORD_TICKERS and len(a) >= 2:
                text, k = re.subn(r"(?<![\w\-.])" + esc + r"(?![\w\-])", ticker_tag, text)
                stats["ticker"] += k
    return text, stats


def _constituent_names() -> dict[str, str]:
    from data.universe import load_constituents

    c = load_constituents()
    return dict(zip(c["ticker"], c["name"]))


def anonymize_docs(docs, texts=None) -> list[str]:
    """对正文表里的每篇公告做匿名化。

    名字来源：SEC 登记名（``company`` 列）、成分股表里的名字；代码来自 ``tickers`` 列
    （逗号分隔）。``texts`` 不传时用 ``body_text`` + ``ex99_text``。
    """
    cons = _constituent_names()
    if texts is None:
        texts = [((e or "") + "\n\n" + (b or "")).strip()
                 for b, e in zip(docs["body_text"], docs["ex99_text"])]
    out = []
    for t, comp, ticks in zip(texts, docs["company"], docs["tickers"]):
        tl = [x for x in str(ticks).split(",") if x]
        names = [comp] + [cons.get(x, "") for x in tl]
        out.append(anonymize(t, names, tl)[0])
    return out
