"""HTML 解析、切句、匿名化、大模型 JSON 解析、版本化存储。"""
import numpy as np
import pandas as pd
import pytest

from text.anonymize import anonymize, name_variants
from text.edgar import normalize_doc_type
from text.parse import extract_8k_body, extract_10k_item1, html_to_text, items_in_text, split_sentences
from text.score_llm import aggregate_chunks, parse_reply
from text.store import ScoreStore

HTML_8K = b"""<html><head><style>.x{color:red}</style></head><body>
<ix:header><ix:hidden>dei:EntityCentralIndexKey 0000320193</ix:hidden></ix:header>
<div style="display:none">hidden junk</div>
<p>UNITED STATES SECURITIES AND EXCHANGE COMMISSION</p>
<p><b>Item 2.02 Results of Operations and Financial Condition.</b></p>
<p>On August 3, 2023, Apple Inc. issued a press release regarding its financial results.
The information in this Item 2.02 shall not be deemed "filed" for purposes of Section 18.</p>
<table><tr><td>Revenue</td><td>$81,797</td><td>$82,959</td></tr><tr><td>Net income</td><td>19,881</td><td>19,442</td></tr></table>
<p>Item 9.01 Financial Statements and Exhibits.</p><p>Exhibit 99.1 Press release.</p>
<p>SIGNATURE</p><p>Pursuant to the requirements of the Securities Exchange Act of 1934, the registrant has duly caused this report.</p>
</body></html>"""


def test_html_to_text_and_body():
    t = html_to_text(HTML_8K)
    assert "hidden junk" not in t and "EntityCentralIndexKey" not in t and "color:red" not in t
    assert "81,797" not in t  # 数字表格被去掉
    assert items_in_text(t) == ["2.02", "9.01"]
    body = extract_8k_body(t)
    assert body.startswith("Item 2.02")
    assert "Exhibit 99.1" not in body and "duly caused" not in body


def test_split_sentences_filters():
    text = ("Revenue grew 12% to a record $5.1 billion, driven by strong demand. "
            "This press release contains forward-looking statements that involve risks. "
            "Short one. "
            "1,234 5,678 9,012 3,456 7,890 1,111\n"
            "Apple Inc. reported results. The U.S. business was strong this quarter overall.")
    s = split_sentences(text)
    assert s[0].startswith("Revenue grew 12%")
    assert not any("forward-looking" in x for x in s)
    assert not any("Short one" in x for x in s)
    assert not any(x.startswith("1,234") for x in s)
    assert any("U.S. business was strong" in x for x in s)  # 缩写不切断


def test_split_sentences_merges_wrapped_lines():
    text = ("AMETEK today announced its financial results\nfor the three month and full year periods.\n"
            "Fourth Quarter Adjusted Earnings per Share up 15%\nSales were up 9% over the same period last year.")
    s = split_sentences(text)
    assert s[0] == "AMETEK today announced its financial results for the three month and full year periods."
    assert s[1] == "Fourth Quarter Adjusted Earnings per Share up 15%"  # 标题不和下一句合并
    assert len(s) == 3


def test_10k_item1_skips_table_of_contents():
    t = ("Table of Contents\nItem 1. Business 3\nItem 1A. Risk Factors 10\n"
         "PART I\nItem 1. Business\nWe design and sell widgets to many customers worldwide. " * 1
         + "More text about our business. " * 20 + "\nItem 1A. Risk Factors\nRisks...")
    b = extract_10k_item1(t)
    assert b.startswith("We design") and "Risks..." not in b


def test_normalize_doc_type():
    assert normalize_doc_type("EX-99.01") == "EX-99.1"
    assert normalize_doc_type(" ex-99.1 ") == "EX-99.1"
    assert normalize_doc_type("EX-99") == "EX-99"
    assert normalize_doc_type("8-K") == "8-K"


def test_anonymize():
    text = ("Apple Inc. (NASDAQ: AAPL) today announced results. Apple's iPhone® revenue grew, "
            "and iPhone sales in China rose. AAPL shares rose. APPLE INC /CA/ filed. "
            "Apple Watch® and Apple Watch Ultra did well.")
    out, st = anonymize(text, ["APPLE INC /CA/", "Apple Inc."], ["AAPL"])
    assert "Apple" not in out and "APPLE" not in out and "AAPL" not in out and "iPhone" not in out
    assert "Company A" in out and "TICKER-A" in out and "Product 1" in out
    assert st["company"] >= 3 and st["ticker"] >= 2 and st["product"] >= 2
    assert "Apple Inc." in name_variants(["Apple Inc."]) and "Apple" in name_variants(["Apple Inc."])


def test_anonymize_common_word_ticker():
    out, _ = anonymize("All of our ALL shares (NYSE: ALL) are listed.", ["The Allstate Corporation"], ["ALL"])
    assert out.startswith("All of our ALL shares") and "(NYSE: TICKER-A)" in out


def test_parse_reply():
    r = parse_reply('```json\n{"sentiment": 0.6, "guidance": "raised", "event_type": "earnings"}\n```')
    assert r == {"sentiment": 0.6, "guidance": "raised", "event_type": "earnings", "parse_ok": True}
    r = parse_reply('{"sentiment": 3, "guidance": "up", "event_type": "weird"}')
    assert r["sentiment"] == 1.0 and r["guidance"] is None and r["event_type"] == "other"
    assert not r["parse_ok"]
    r = parse_reply("sentiment: -0.4, guidance: lowered, event_type: earnings")
    assert r["sentiment"] == -0.4 and r["guidance"] == "lowered" and r["parse_ok"]
    assert np.isnan(parse_reply("no idea")["sentiment"])


def test_aggregate_chunks():
    c = [{"sentiment": 0.5, "guidance": "not_mentioned", "event_type": "earnings", "parse_ok": True},
         {"sentiment": -0.5, "guidance": "raised", "event_type": "other", "parse_ok": True},
         {"sentiment": np.nan, "guidance": None, "event_type": None, "parse_ok": False}]
    a = aggregate_chunks(c, [300, 100, 50])
    assert a["sentiment"] == pytest.approx(0.25)
    assert a["guidance"] == "raised" and a["event_type"] == "earnings"
    assert a["n_chunks"] == 3 and a["parse_ok_frac"] == pytest.approx(2 / 3)


def test_score_store_versions(tmp_path):
    s = ScoreStore("m/x", "abc123", "v1", root=tmp_path, meta={"prompt": "P1"})
    s.append(pd.DataFrame({"accession": ["a", "b"], "score": [0.1, 0.2]}))
    s.append(pd.DataFrame({"accession": ["b", "c"], "score": [9.9, 0.3]}))  # b 已有，跳过
    df = s.load()
    assert sorted(df["accession"]) == ["a", "b", "c"]
    assert df.set_index("accession").loc["b", "score"] == 0.2
    assert set(df["prompt_version"]) == {"v1"} and set(df["model_revision"]) == {"abc123"}
    assert len(s.parts()) == 2
    with pytest.raises(ValueError):  # 同一版本号却换了提示词
        ScoreStore("m/x", "abc123", "v1", root=tmp_path, meta={"prompt": "P2"})
    s2 = ScoreStore("m/x", "abc123", "v2", root=tmp_path, meta={"prompt": "P2"})
    assert s2.dir != s.dir and s2.load().empty
