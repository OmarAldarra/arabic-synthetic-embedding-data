import json

from arsynth.export import build_exports, check_exports, write_exports

CHUNKS = [
    {"chunk_id": "a-0", "doc_id": "a", "title": "أ", "text": "نص المقطع الأول من المستند أ."},
    {"chunk_id": "a-1", "doc_id": "a", "title": "أ", "text": "نص المقطع الثاني من المستند أ."},
    {"chunk_id": "b-0", "doc_id": "b", "title": "ب", "text": "نص المقطع الأول من المستند ب."},
    {"chunk_id": "c-0", "doc_id": "c", "title": "ج", "text": "نص المقطع الأول من المستند ج."},
]
SPLITS = {"a": "train", "b": "dev", "c": "test"}
QUERIES = [
    {"query_id": "a-0-f-0", "chunk_id": "a-0", "doc_id": "a", "split": "train",
     "query_type": "factual_question", "text": "سؤال عن المستند أ؟"},
    {"query_id": "b-0-f-0", "chunk_id": "b-0", "doc_id": "b", "split": "dev",
     "query_type": "factual_question", "text": "سؤال عن المستند ب؟"},
    {"query_id": "c-0-k-0", "chunk_id": "c-0", "doc_id": "c", "split": "test",
     "query_type": "keyword_query", "text": "كلمات المستند ج", "is_dialect": False},
]
NEGATIVES = [{"query_id": "a-0-f-0", "positive_id": "a-0", "negative_ids": ["a-1"]}]


def test_build_exports_formats():
    files = build_exports(CHUNKS, QUERIES, NEGATIVES, SPLITS, {})
    assert files["train/pairs.jsonl"] == [{"anchor": "سؤال عن المستند أ؟", "positive": CHUNKS[0]["text"]}]
    assert files["train/triplets.jsonl"] == [
        {"anchor": "سؤال عن المستند أ؟", "positive": CHUNKS[0]["text"], "negative": CHUNKS[1]["text"]}
    ]
    assert len(files["beir/corpus.jsonl"]) == 4  # "all": every passage is in the eval corpus
    assert [q["_id"] for q in files["beir/queries.jsonl"]] == ["b-0-f-0", "c-0-k-0"]
    assert files["beir/queries.jsonl"][1]["metadata"]["query_type"] == "keyword_query"
    assert files["beir/qrels/dev.tsv"] == [("b-0-f-0", "b-0", 1)]
    assert files["beir/qrels/test.tsv"] == [("c-0-k-0", "c-0", 1)]
    eval_only = build_exports(CHUNKS, QUERIES, NEGATIVES, SPLITS, {"eval_corpus": "eval"})
    assert [d["_id"] for d in eval_only["beir/corpus.jsonl"]] == ["b-0", "c-0"]


def test_checks_pass_on_clean_data():
    files = build_exports(CHUNKS, QUERIES, NEGATIVES, SPLITS, {})
    assert check_exports(CHUNKS, QUERIES, NEGATIVES, SPLITS, files) == []


def test_checks_catch_leakage():
    leaky_negatives = [{"query_id": "a-0-f-0", "positive_id": "a-0", "negative_ids": ["c-0"]}]
    same_question = [*QUERIES, {**QUERIES[1], "query_id": "a-1-f-0", "chunk_id": "a-1",
                                "doc_id": "a", "split": "train"}]
    files = build_exports(CHUNKS, same_question, leaky_negatives, SPLITS, {})
    problems = check_exports(CHUNKS, same_question, leaky_negatives, SPLITS, files)
    assert any("non-train document" in p for p in problems)
    assert any("also appears in train" in p for p in problems)


def test_write_exports_beir_layout(tmp_path):
    files = build_exports(CHUNKS, QUERIES, NEGATIVES, SPLITS, {})
    write_exports(files, tmp_path)
    assert (tmp_path / "beir/qrels/test.tsv").read_text(encoding="utf-8") == "query-id\tcorpus-id\tscore\nc-0-k-0\tc-0\t1\n"
    first = json.loads((tmp_path / "beir/corpus.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert first == {"_id": "a-0", "title": "أ", "text": CHUNKS[0]["text"]}
