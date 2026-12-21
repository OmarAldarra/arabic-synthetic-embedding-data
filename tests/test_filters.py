import numpy as np

from arsynth.filters import (
    filter_queries,
    is_dialect,
    rule_reason,
    semantic_duplicates,
    source_ranks,
    summarize,
)
from arsynth.split import assign_splits
from arsynth.textnorm import lexical_overlap, normalize_for_matching

CFG = {
    "min_query_chars": 5,
    "max_query_chars": 200,
    "min_arabic_ratio": 0.7,
    "max_lexical_overlap": {"paraphrase": 0.6},
    "dedup_threshold": 0.95,
    "roundtrip": {"enabled": True, "top_k": {"train": 1, "dev": 2, "test": 2}},
}
CHUNKS = [
    {"chunk_id": "a-0", "doc_id": "a", "text": "تأسست جامعة الملك سعود عام 1957 في مدينة الرياض."},
    {"chunk_id": "b-0", "doc_id": "b", "text": "يبلغ طول سهل تهامة الساحلي حوالي 1100 كيلومتر."},
]
SPLITS = {"a": "train", "b": "train"}


def query(qid, chunk, text, qtype="factual_question"):
    return {"query_id": qid, "chunk_id": chunk, "doc_id": chunk[0], "query_type": qtype, "text": text}


class FakeEncoder:
    """Bag-of-words vectors: texts that share words are similar. No model download."""

    def __init__(self, texts):
        vocab = sorted({w for t in texts for w in normalize_for_matching(t).split()})
        self.index = {w: i for i, w in enumerate(vocab)}

    def _encode(self, texts):
        vecs = np.zeros((len(texts), len(self.index)))
        for row, text in enumerate(texts):
            for word in normalize_for_matching(text).split():
                if word in self.index:
                    vecs[row, self.index[word]] += 1
        return vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-9)

    encode_queries = encode_passages = _encode


def test_normalize_for_matching():
    assert normalize_for_matching("إلى المدرسةِ الكُبرى!") == "الي المدرسه الكبري"


def test_lexical_overlap():
    passage = CHUNKS[0]["text"]
    assert lexical_overlap("متى تأسست جامعة الملك سعود؟", passage) == 1.0
    assert lexical_overlap("ما أقدم مؤسسة للتعليم العالي؟", passage) == 0.0


def test_rule_reasons():
    passage = CHUNKS[0]["text"]
    assert rule_reason(query("q", "a-0", None), passage, CFG) == "empty"
    assert rule_reason(query("q", "a-0", "ما؟"), passage, CFG) == "too_short"
    assert rule_reason(query("q", "a-0", "When was King Saud University founded?"), passage, CFG) == "not_arabic"
    copied = query("q", "a-0", "متى تأسست جامعة الملك سعود؟", "paraphrase")
    assert rule_reason(copied, passage, CFG) == "copied_from_passage"
    # The same text is fine as a factual question: the overlap limit is per query type.
    assert rule_reason({**copied, "query_type": "factual_question"}, passage, CFG) is None


def test_is_dialect():
    assert is_dialect("متى فتحوا الجامعة اللي بالرياض؟")
    assert not is_dialect("متى تأسست جامعة الملك سعود؟")


def test_semantic_duplicates_and_ranks():
    vecs = np.array([[1.0, 0.0], [0.99, 0.141], [0.0, 1.0]])
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    assert semantic_duplicates(vecs, 0.95) == [None, 0, None]
    passages = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert source_ranks(vecs, passages, [0, 0, 0]) == [1, 1, 2]


def test_assign_splits_is_stable_and_complete():
    docs = [f"d{i}" for i in range(20)]
    splits = assign_splits(docs, {"train": 0.8, "dev": 0.1, "test": 0.1}, seed=1)
    assert splits == assign_splits(list(reversed(docs)), {"train": 0.8, "dev": 0.1, "test": 0.1}, seed=1)
    counts = {name: list(splits.values()).count(name) for name in ("train", "dev", "test")}
    assert counts == {"train": 16, "dev": 2, "test": 2}
    small = assign_splits(["x", "y", "z"], {"train": 0.8, "dev": 0.1, "test": 0.1})
    assert sorted(small.values()) == ["dev", "test", "train"]


def test_filter_queries_end_to_end():
    queries = [
        query("a-0-f-0", "a-0", "متى تأسست جامعة الملك سعود؟"),
        query("a-0-k-0", "a-0", "متى تأسست جامعة الملك سعود"),  # same after normalization
        query("a-0-p-0", "a-0", "كم طول سهل تهامة الساحلي؟"),  # answered by the other chunk
        query("b-0-f-0", "b-0", "ما طول سهل تهامة الساحلي بالكيلومتر؟"),
        query("b-0-f-1", "b-0", None),
    ]
    encoder = FakeEncoder([c["text"] for c in CHUNKS] + [q["text"] or "" for q in queries])
    kept, rejected = filter_queries(queries, CHUNKS, SPLITS, CFG, encoder)

    assert [q["query_id"] for q in kept] == ["a-0-f-0", "b-0-f-0"]
    assert {r["query_id"]: r["reason"] for r in rejected} == {
        "a-0-k-0": "duplicate",
        "a-0-p-0": "roundtrip",
        "b-0-f-1": "empty",
    }
    assert all(q["roundtrip_rank"] == 1 and q["split"] == "train" for q in kept)
    assert summarize(kept, rejected)["rejected_by_reason"]["roundtrip"] == 1


def test_judge_rejects_unanswerable():
    queries = [query("a-0-f-0", "a-0", "متى تأسست جامعة الملك سعود؟"),
               query("b-0-f-0", "b-0", "ما عدد سكان سهل تهامة؟")]

    def judge_fn(records, passages):
        return [not r["text"].startswith("ما عدد") for r in records]

    kept, rejected = filter_queries(queries, CHUNKS, SPLITS, {**CFG, "roundtrip": {"enabled": False}},
                                    encoder=None, judge_fn=judge_fn)
    assert [q["query_id"] for q in kept] == ["a-0-f-0"]
    assert kept[0]["judge_answerable"] is True
    assert rejected[0]["reason"] == "judge_not_answerable"


def test_llm_judge_caches_verdicts(tmp_path):
    import asyncio
    import json
    from types import SimpleNamespace

    from arsynth.filters import judge

    calls = []

    async def create(**kwargs):
        calls.append(kwargs)
        answerable = "سكان" not in kwargs["messages"][1]["content"]
        content = json.dumps({"answerable": answerable})
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))], usage=None)

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    records = [query("a-0-f-0", "a-0", "متى تأسست جامعة الملك سعود؟"),
               query("b-0-f-0", "b-0", "ما عدد سكان سهل تهامة؟")]
    passages = [c["text"] for c in CHUNKS[:2]]
    cache = tmp_path / "judge_cache.jsonl"

    def run_judge():
        return asyncio.run(judge(records, passages, "{query} | {passage}", "sys", {"model": "fake"}, client, cache))

    assert run_judge() == [True, False]
    assert run_judge() == [True, False]
    assert len(calls) == 2  # the second run read the cache

    records[1]["text"] = "ما طول سهل تهامة؟"  # changed query: asked again
    assert run_judge() == [True, True]
    assert len(calls) == 3


def test_msa_ay_is_not_dialect():
    # "أي" is MSA; it becomes "اي" after hamza normalisation.
    assert not is_dialect("في أي عام تأسست الجامعة؟")
