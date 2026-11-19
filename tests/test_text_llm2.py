"""qwen-v2 打分：标签 token、概率汇总、分批，以及左侧 padding + KV cache 的增量前向和逐条计算一致。"""
import numpy as np
import pytest

from text import score_llm2 as s2


@pytest.fixture(scope="module")
def tok():
    tr = pytest.importorskip("transformers")
    try:
        return tr.AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct", padding_side="left",
                                                local_files_only=True)
    except OSError:
        pytest.skip("本机没有 Qwen 分词器缓存")


def test_field_steps_single_token(tok):
    steps = s2.field_steps(tok)
    assert [s["name"] for s in steps] == [f for f, _ in s2.FIELDS]
    for st, (_, labels) in zip(steps, s2.FIELDS):
        assert len(st["label_ids"]) == len(labels)
        for lab, i in zip(labels, st["label_ids"]):
            assert tok.decode([i]).strip() == lab
    # 拼起来的回答和直接分词一致
    ids = []
    for st, (_, labels) in zip(steps, s2.FIELDS):
        ids += st["prefix"] + [st["label_ids"][0]]
    text = "\n".join(f"{n}: {labels[0]}" for n, labels in s2.FIELDS)
    assert ids == tok(text, add_special_tokens=False)["input_ids"]


def test_entropy_and_summarize():
    assert s2.entropy(np.full(7, 1 / 7)) == pytest.approx(1.0)
    assert s2.entropy(np.eye(7)[3]) == pytest.approx(0.0, abs=1e-9)
    probs = {name: np.full(len(labels), 1 / len(labels)) for name, labels in s2.FIELDS}
    probs["tone"] = np.array([0, 0, 0, 0, 0, 0.5, 0.5])
    probs["guidance"] = np.array([0.7, 0.1, 0.1, 0.1])
    r = s2.summarize(probs, 0.9, 2, 3000)
    assert r["tone_ev"] == pytest.approx(6.5) and r["tone_score"] == pytest.approx(2.5 / 3)
    assert r["sentiment"] == r["tone_score"] and r["tone"] == 6
    assert r["guidance"] == "raised" and r["guidance_score"] == pytest.approx(0.6)
    assert r["outlook_score"] == pytest.approx(0.0) and r["outlook_entropy"] == pytest.approx(1.0)
    assert sum(r[f"tone_p{k}"] for k in s2.SCALE) == pytest.approx(1.0)


def test_aggregate_weights_by_length():
    a = {n: np.eye(len(l))[0] for n, l in s2.FIELDS}
    b = {n: np.eye(len(l))[1] for n, l in s2.FIELDS}
    g = s2.aggregate([a, b], [1500, 500])
    assert g["tone"][0] == pytest.approx(0.75) and g["tone"][1] == pytest.approx(0.25)


def test_make_batches():
    lens = [100, 900, 500, 1000, 50, 950]
    bs = s2.make_batches(lens, max_batch=2, token_budget=2000)
    assert sorted(i for b in bs for i in b) == list(range(6))
    for b in bs:
        assert len(b) <= 2 and len(b) * max(lens[i] for i in b) <= 2000
    assert bs[0] == [3, 5]  # 最长的先
    assert s2.make_batches([5000], 4, 100) == [[0]]  # 超预算也至少一条


def test_forward_batch_matches_unbatched(tok):
    """很小的随机 Qwen2：左侧 padding 的一批，结果和每条单独算一致（位置编码、mask、KV cache 都对）。"""
    torch = pytest.importorskip("torch")
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128,
                      num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                      max_position_embeddings=512)
    sc = object.__new__(s2.QwenProbScorer)
    sc.torch, sc.tok, sc.device = torch, tok, "cpu"
    sc.model = Qwen2ForCausalLM(cfg).eval()
    sc.steps = s2.field_steps(tok)
    sc.pad_id = tok.pad_token_id
    sc.max_batch, sc.token_budget = 8, 10_000
    seqs = [sc.encode(t, 1, 1) for t in ["Revenue rose 12% to a record.",
                                          "The company announced a net loss and cut its outlook " * 5,
                                          "Item 5.02 Departure of Directors."]]
    batched, mb = sc.forward_batch(seqs)
    for s, pb, m in zip(seqs, batched, mb):
        single, ms = sc.forward_batch([s])
        for name, _ in s2.FIELDS:
            np.testing.assert_allclose(pb[name], single[0][name], atol=2e-4)
            assert pb[name].sum() == pytest.approx(1.0, abs=1e-5)
        assert m == pytest.approx(ms[0], abs=1e-4)
    out = sc.score_texts(["Revenue rose 12% to a record. " * 3, "Net loss widened."])
    assert len(out) == 2 and all(-1 <= r["sentiment"] <= 1 for r in out)
