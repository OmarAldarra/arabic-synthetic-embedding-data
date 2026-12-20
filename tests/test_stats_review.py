import csv
import json

from arsynth.review import (
    COLUMNS,
    score_markdown,
    score_sheet,
    select,
    stratified_sample,
    write_sheet,
)
from arsynth.stats import compute, describe, histogram, to_markdown
from scripts.download_wikipedia import keep_article, safe_filename


def test_describe_and_histogram():
    d = describe([1, 2, 3, 4, 100])
    assert d["count"] == 5 and d["median"] == 3 and d["max"] == 100
    assert describe([]) == {"count": 0}
    assert histogram([0, 99, 100, 250, 999], [0, 100, 200]) == {"0-99": 2, "100-199": 1, "200+": 2}


def test_compute_and_markdown(tmp_path):
    def write(name, rows):
        (tmp_path / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))

    write("documents_clean.jsonl", [{"n_chars": 500}])
    write("chunks.jsonl", [{"chunk_id": "a-0", "n_tokens": 120}, {"chunk_id": "a-1", "n_tokens": 300}])
    write("queries_raw.jsonl", [
        {"query_type": "factual_question", "text": "سؤال واحد هنا؟"},
        {"query_type": "factual_question", "text": "سؤال آخر هنا؟"},
        {"query_type": "keyword_query", "text": None},
    ])
    write("queries.jsonl", [{"query_type": "factual_question", "text": "سؤال واحد هنا؟", "split": "train",
                             "roundtrip_rank": 1}])
    write("queries_rejected.jsonl", [{"reason": "roundtrip"}])
    (tmp_path / "splits.json").write_text('{"a": "train"}')

    s = compute(tmp_path)
    assert s["counts"]["queries_generated"] == 2 and s["counts"]["empty_answers"] == 1
    assert s["query_types"]["factual_question"]["kept_share"] == 0.5
    assert s["roundtrip"] == {"rank_1_share": 1.0, "rank_le_3_share": 1.0, "rejected": 1, "pass_rate": 0.5}
    assert "| factual_question | 2 | 1 | 50% |" in to_markdown(s)


def test_review_sample_and_score(tmp_path):
    queries = [{"query_id": f"q{i}", "chunk_id": "c", "split": "train", "text": f"سؤال {i}",
                "query_type": "factual_question" if i < 10 else "keyword_query"} for i in range(13)]
    sample = stratified_sample(queries, 6, "query_type", seed=1)
    assert sorted(q["query_type"] for q in sample) == ["factual_question"] * 3 + ["keyword_query"] * 3

    path = tmp_path / "review.csv"
    write_sheet(path, sample[:2], {"c": "نص المقطع"})
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    rows[0].update(answerable="1", natural="1", type_ok="1")
    rows[1].update(answerable="0", natural="1", type_ok="1")
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    result = score_sheet(path)
    assert result["reviewed"] == 2 and result["pass_rate"] == 0.5 and result["answerable"] == 0.5
    report = score_markdown(result)
    assert "| answerable | 50.0% |" in report and "| factual_question |" in report


def test_wikipedia_article_filter():
    assert keep_article("الرياض", "ن" * 2000, 1500, 8000)
    assert not keep_article("قائمة المدن السعودية", "ن" * 2000, 1500, 8000)
    assert not keep_article("مكة (توضيح)", "ن" * 2000, 1500, 8000)
    assert not keep_article("قرية", "ن" * 300, 1500, 8000)
    for title in ("10 مارس", "3 تشرين الأول", "1989", "500 قبل الميلاد", "عقد 1990", "القرن 19"):
        assert not keep_article(title, "ن" * 2000, 1500, 8000), title
    assert keep_article("مارس (كوكب)", "ن" * 2000, 1500, 8000)
    assert safe_filename("الرياض/نجد: تاريخ") == "الرياض_نجد_تاريخ"


def test_review_select_splits_and_all():
    queries = [{"query_id": f"q{i}", "split": ["train", "dev", "test"][i % 3], "query_type": "t"} for i in range(30)]
    chosen = select(queries, {"splits": ["dev", "test"], "sample_size": None}, seed=1)
    assert len(chosen) == 20 and {q["split"] for q in chosen} == {"dev", "test"}
    assert select(queries, {"splits": ["dev", "test"], "sample_size": None}, seed=1) == chosen  # same order each time
    assert len(select(queries, {"sample_size": 6}, seed=1)) == 6
