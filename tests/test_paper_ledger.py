"""模拟盘账本（paper/ledger.py）：哈希链校验，篡改任何一条都能查出来；重复追加是幂等的。"""
from __future__ import annotations

import json

import pytest

from paper.ledger import GENESIS, Ledger, LedgerTampered, canonical, record_hash


def _book(tmp_path, n=5):
    lg = Ledger(tmp_path / "book.jsonl", key="date")
    for i in range(n):
        lg.append({"date": f"2026-12-{i + 1:02d}", "positions": [{"ticker": "AAA", "weight": 0.5},
                                                                 {"ticker": f"B{i}", "weight": 0.5}],
                   "late": False, "x": 1.0 / (i + 3)})
    return lg


def _lines(lg):
    return lg.path.read_text().splitlines()


def _write(lg, lines):
    lg.path.write_text("\n".join(lines) + "\n")


def test_chain_is_valid_and_linked(tmp_path):
    lg = _book(tmp_path)
    recs = lg.verify()
    assert [r["seq"] for r in recs] == list(range(5))
    assert recs[0]["prev_hash"] == GENESIS
    for a, b in zip(recs, recs[1:]):
        assert b["prev_hash"] == a["hash"]
    for r in recs:
        assert r["hash"] == record_hash(r)


@pytest.mark.parametrize("k", range(5))
def test_editing_any_record_is_detected(tmp_path, k):
    lg = _book(tmp_path)
    lines = _lines(lg)
    rec = json.loads(lines[k])
    rec["positions"][0]["weight"] = 0.51          # 改一个权重，其余不动
    lines[k] = canonical(rec)
    _write(lg, lines)
    with pytest.raises(LedgerTampered):
        lg.verify()


@pytest.mark.parametrize("k", range(5))
def test_editing_and_rehashing_one_record_breaks_the_next_link(tmp_path, k):
    lg = _book(tmp_path)
    lines = _lines(lg)
    rec = json.loads(lines[k])
    rec["late"] = True
    rec["hash"] = record_hash(rec)                # 连这一条的 hash 一起改
    lines[k] = canonical(rec)
    _write(lg, lines)
    if k == 4:
        # 最后一条重新算了 hash：链本身仍然自洽，只能靠 git 提交历史发现（见 test_paper_run 的 git 测试）
        lg.verify()
    else:
        with pytest.raises(LedgerTampered, match="prev_hash"):
            lg.verify()


def test_deleting_reordering_and_truncating_are_detected(tmp_path):
    lg = _book(tmp_path)
    lines = _lines(lg)
    for bad in (lines[:2] + lines[3:], [lines[1], lines[0]] + lines[2:]):
        _write(lg, bad)
        with pytest.raises(LedgerTampered):
            lg.verify()
    lg.path.write_text("\n".join(lines) + "\n" + lines[-1][:20])   # 写了一半的行
    with pytest.raises(LedgerTampered):
        lg.verify()
    _write(lg, [lines[0].replace(":", ": ", 1)] + lines[1:])        # 只改写法
    with pytest.raises(LedgerTampered):
        lg.verify()


def test_append_refuses_on_broken_chain_and_is_idempotent(tmp_path):
    lg = _book(tmp_path, 3)
    before = lg.path.read_bytes()
    assert lg.append({"date": "2026-12-02", "positions": []}) is None    # 同一个 key 不重复写
    assert lg.path.read_bytes() == before
    lines = _lines(lg)
    rec = json.loads(lines[1])
    rec["x"] = 0.0
    lines[1] = canonical(rec)
    _write(lg, lines)
    with pytest.raises(LedgerTampered):
        lg.append({"date": "2026-12-09", "positions": []})


def test_nan_is_stored_as_null(tmp_path):
    lg = Ledger(tmp_path / "b.jsonl")
    lg.append({"v": float("nan")})
    assert lg.verify()[0]["v"] is None
