"""把 EDGAR 的 HTML 文件变成干净的正文和句子（第 4、5 步共用）。

* :func:`html_to_text` —— 去掉脚本、样式、隐藏的 XBRL 头（``ix:header``）、
  以数字为主的表格（财务报表），保留段落换行。
* :func:`split_sentences` —— 按句切分，过滤太短、以数字为主的句子和法律套话
  （前瞻性声明、"shall not be deemed filed" 之类，每份新闻稿都有，只会稀释情绪）。
* :func:`extract_8k_body` —— 8-K 主文件里从第一个 "Item x.xx" 到签名前的部分。
* :func:`extract_10k_item1` —— 10-K 的 Item 1（业务描述），第 5 步用。
"""
from __future__ import annotations

import re

_BLOCK_TAGS = {"p", "div", "br", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6", "table",
               "section", "article", "blockquote", "pre", "title", "center"}
_DROP_TAGS = {"script", "style", "head", "noscript"}
_WS = re.compile(r"[ \t\r\f\v  ​]+")


def decode(raw: bytes) -> str:
    for enc in ("utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _numeric_share(s: str) -> float:
    chars = [c for c in s if not c.isspace()]
    if not chars:
        return 1.0
    num = sum(c.isdigit() or c in "$%(),.-—–" for c in chars)
    return num / len(chars)


def html_to_text(raw: bytes | str, max_table_numeric: float = 0.35) -> str:
    """HTML/TXT → 纯文本，段落之间用换行分隔。

    表格：非空白字符里数字和货币符号占比超过 ``max_table_numeric`` 的整张表丢掉
    （财务报表对情绪打分只是噪声）；其余表格（常用来排版正文）按行保留。
    """
    from lxml import etree
    from lxml import html as lh

    s = decode(raw) if isinstance(raw, bytes) else raw
    if not re.search(r"<(html|body|div|p|table|font)\b", s[:20000], re.I):
        return _clean_lines(s)  # 纯文本文件
    s = re.sub(r"<\?xml[^>]*>", "", s)
    s = re.sub(r"<ix:header>.*?</ix:header>", " ", s, flags=re.S | re.I)
    try:
        root = lh.fromstring(s)
    except (etree.ParserError, ValueError):
        return _clean_lines(re.sub(r"<[^>]+>", " ", s))
    drop = []
    for el in root.iter():
        if not isinstance(el.tag, str):
            drop.append(el)  # 注释、处理指令
            continue
        tag = el.tag.split("}")[-1].lower()
        style = (el.get("style") or "").replace(" ", "").lower()
        if tag in _DROP_TAGS or "display:none" in style:
            drop.append(el)
    for el in drop:  # 先收集再删除，边遍历边删会跳过元素
        if el.getparent() is not None:
            el.drop_tree()
    for tbl in list(root.iter("table")):
        if _numeric_share(tbl.text_content()) > max_table_numeric:
            if tbl.getparent() is not None:
                tbl.drop_tree()
    parts: list[str] = []

    def walk(el):
        tag = el.tag.split("}")[-1].lower() if isinstance(el.tag, str) else ""
        if tag in _BLOCK_TAGS:
            parts.append("\n")
        if tag in ("td", "th"):
            parts.append(" ")
        if el.text and isinstance(el.tag, str):
            parts.append(el.text)
        for ch in el:
            walk(ch)
            if ch.tail:
                parts.append(ch.tail)
        if tag in _BLOCK_TAGS:
            parts.append("\n")

    walk(root)
    return _clean_lines("".join(parts))


def _clean_lines(s: str) -> str:
    lines = (_WS.sub(" ", ln).strip() for ln in s.splitlines())
    out, blank = [], False
    for ln in lines:
        if ln:
            out.append(ln)
            blank = False
        elif not blank:
            out.append("")
            blank = True
    return "\n".join(out).strip()


# ----------------------------------------------------------------------------
# 句子
# ----------------------------------------------------------------------------
_BOILERPLATE = re.compile(
    r"forward[- ]looking|safe harbor|undue reliance|Private Securities Litigation Reform|"
    r"shall not be deemed|deemed (to be )?\"?filed|Section 18 of the (Securities )?Exchange Act|"
    r"incorporated by reference|pursuant to the requirements of the Securities Exchange Act|"
    r"duly caused this report|furnished (herewith|as Exhibit|pursuant)|"
    r"non-GAAP financial measures? (should|is|are) not|reconciliation of (these|the|such) non-GAAP|"
    r"risk factors? (described|discussed|included)|annual report on form 10-k|"
    r"undertakes no obligation|could cause actual results|^Item \d{1,2}\.\d{2}\b",
    re.I)
_SENT_SPLIT = re.compile(r"(?<=[.!?])[\"')\]]?\s+(?=[\"'(\[]?[A-Z0-9•])")
_ABBREV = re.compile(r"\b(Inc|Corp|Co|Ltd|No|Mr|Mrs|Ms|Dr|Jr|Sr|St|vs|approx|U\.S|N\.A|L\.P|"
                     r"L\.L\.C|S\.A|N\.V|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.$")


_END_PUNCT = re.compile(r"[.!?:;\"”’)\]]$")


def _merge_wrapped_lines(text: str) -> list[str]:
    """把被硬换行切开的段落接回去：上一行没有句末标点、下一行以小写字母开头时合并。"""
    paras: list[str] = []
    for ln in text.split("\n"):
        ln = ln.strip()
        if not ln:
            paras.append("")
            continue
        if paras and paras[-1] and not _END_PUNCT.search(paras[-1]) and (ln[0].islower() or ln[0] in ",;"):
            paras[-1] += " " + ln
        else:
            paras.append(ln)
    return paras


def split_sentences(text: str, min_words: int = 5, max_words: int = 120,
                    max_numeric: float = 0.40, drop_boilerplate: bool = True) -> list[str]:
    """按段落、再按句号切分；过滤太短 / 以数字为主 / 套话的句子。

    太长的句子（表格残片、无标点的大段）按 ``max_words`` 个词截断。
    """
    out = []
    for para in _merge_wrapped_lines(text):
        para = para.strip()
        if not para:
            continue
        pieces = _SENT_SPLIT.split(para)
        merged: list[str] = []
        for p in pieces:  # 把缩写（"Inc."、"U.S."）后面误切的句子接回去
            if merged and _ABBREV.search(merged[-1]):
                merged[-1] += " " + p
            else:
                merged.append(p)
        for s in merged:
            s = s.strip(" •·-–—\t")
            words = s.split()
            if len(words) < min_words:
                continue
            if _numeric_share(s) > max_numeric:
                continue
            if drop_boilerplate and _BOILERPLATE.search(s):
                continue
            out.append(" ".join(words[:max_words]))
    return out


# ----------------------------------------------------------------------------
# 8-K / 10-K 的结构
# ----------------------------------------------------------------------------
_ITEM_RE = re.compile(r"^\s*item\s*(\d{1,2}\.\d{2})\b", re.I | re.M)
_SIG_RE = re.compile(r"^\s*(SIGNATURES?|Signature\(s\))\s*$", re.M)


def items_in_text(text: str) -> list[str]:
    """正文里出现的 Item 编号（如 ['2.02', '9.01']）。"""
    return list(dict.fromkeys(m.group(1) for m in _ITEM_RE.finditer(text)))


def extract_8k_body(text: str, drop_9_01: bool = True) -> str:
    """8-K 主文件中从第一个 Item 到签名之前的部分；默认去掉 Item 9.01（附件清单）。"""
    m = _ITEM_RE.search(text)
    body = text[m.start():] if m else text
    sig = _SIG_RE.search(body)
    if sig:
        body = body[:sig.start()]
    if drop_9_01:
        m9 = re.search(r"^\s*item\s*9\.01\b", body, re.I | re.M)
        if m9:
            nxt = _ITEM_RE.search(body, m9.end())
            body = body[:m9.start()] + (body[nxt.start():] if nxt else "")
    return body.strip()


def extract_10k_item1(text: str, max_chars: int = 200_000) -> str:
    """10-K 的 Item 1（Business）：取最后一个「Item 1. Business」到「Item 1A/Item 2」之间
    最长的一段（目录里也会出现一次标题，取最长的那段就能跳过目录）。"""
    starts = [m.end() for m in re.finditer(r"^\s*item\s*1\s*[.:\-–—]?\s*business\b", text, re.I | re.M)]
    best = ""
    for st in starts:
        end = re.search(r"^\s*item\s*(1a|1b|2)\s*[.:\-–—]", text[st:], re.I | re.M)
        seg = text[st: st + end.start()] if end else text[st: st + max_chars]
        if len(seg) > len(best):
            best = seg
    return best.strip()[:max_chars]
