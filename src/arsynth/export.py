"""Step 8: write the final datasets and check them.

export/
  train/pairs.jsonl       {"anchor", "positive"}             -> MultipleNegativesRankingLoss
  train/triplets.jsonl    {"anchor", "positive", "negative"} -> MNRL with hard negatives
  dev/pairs.jsonl, test/pairs.jsonl (same format, for validation loss or quick checks)
  beir/corpus.jsonl       {"_id", "title", "text"}
  beir/queries.jsonl      {"_id", "text", "metadata"}       (dev and test queries)
  beir/qrels/dev.tsv, beir/qrels/test.tsv   query-id <tab> corpus-id <tab> score
The beir/ folder loads directly with BEIR's GenericDataLoader and MTEB custom retrieval tasks.
"""
import csv
import json
import logging
from collections import Counter
from pathlib import Path

from arsynth.jsonl import read_jsonl, write_jsonl
from arsynth.textnorm import normalize_for_matching

log = logging.getLogger(__name__)
EVAL_SPLITS = ("dev", "test")


def build_exports(chunks, queries, negatives, splits, cfg) -> dict:
    """Return every output file's records, keyed by relative path."""
    text = {c["chunk_id"]: c["text"] for c in chunks}
    files: dict[str, list] = {}

    for split in ("train", *EVAL_SPLITS):
        files[f"{split}/pairs.jsonl"] = [
            {"anchor": q["text"], "positive": text[q["chunk_id"]]} for q in queries if q["split"] == split
        ]
    query_text = {q["query_id"]: q["text"] for q in queries}
    files["train/triplets.jsonl"] = [
        {"anchor": query_text[n["query_id"]], "positive": text[n["positive_id"]], "negative": text[neg]}
        for n in negatives
        for neg in n["negative_ids"]
    ]

    # Evaluation corpus. "all": every passage (as in BEIR; other documents act as distractors).
    # "eval": only passages of dev/test documents (smaller and easier).
    if cfg.get("eval_corpus", "all") == "eval":
        corpus_chunks = [c for c in chunks if splits[c["doc_id"]] in EVAL_SPLITS]
    else:
        corpus_chunks = chunks
    files["beir/corpus.jsonl"] = [
        {"_id": c["chunk_id"], "title": c.get("title", ""), "text": c["text"]} for c in corpus_chunks
    ]
    eval_queries = [q for q in queries if q["split"] in EVAL_SPLITS]
    files["beir/queries.jsonl"] = [
        {
            "_id": q["query_id"],
            "text": q["text"],
            "metadata": {"query_type": q["query_type"], "split": q["split"], "is_dialect": q.get("is_dialect", False)},
        }
        for q in eval_queries
    ]
    for split in EVAL_SPLITS:
        files[f"beir/qrels/{split}.tsv"] = [
            (q["query_id"], q["chunk_id"], 1) for q in eval_queries if q["split"] == split
        ]
    return files


def check_exports(chunks, queries, negatives, splits, files) -> list[str]:
    """Return a list of problems; an empty list means the export is valid."""
    problems = []
    chunk_doc = {c["chunk_id"]: c["doc_id"] for c in chunks}

    # 1. Leakage: a document belongs to one split only, and so do its queries.
    for q in queries:
        if splits[q["doc_id"]] != q["split"] or chunk_doc[q["chunk_id"]] != q["doc_id"]:
            problems.append(f"query {q['query_id']} is not in the split of its document")
    for n in negatives:
        for neg in n["negative_ids"]:
            if splits[chunk_doc[neg]] != "train":
                problems.append(f"negative {neg} of {n['query_id']} comes from a non-train document")
    train_texts = {normalize_for_matching(q["text"]) for q in queries if q["split"] == "train"}
    for q in queries:
        if q["split"] in EVAL_SPLITS and normalize_for_matching(q["text"]) in train_texts:
            problems.append(f"eval query {q['query_id']} also appears in train")

    # 2. BEIR files are consistent: every id in qrels exists, ids are strings, no empty text.
    corpus_ids = {d["_id"] for d in files["beir/corpus.jsonl"]}
    query_ids = {d["_id"] for d in files["beir/queries.jsonl"]}
    for split in EVAL_SPLITS:
        for query_id, corpus_id, _ in files[f"beir/qrels/{split}.tsv"]:
            if query_id not in query_ids:
                problems.append(f"qrels/{split}: unknown query {query_id}")
            if corpus_id not in corpus_ids:
                problems.append(f"qrels/{split}: unknown passage {corpus_id}")
    for name in ("beir/corpus.jsonl", "beir/queries.jsonl"):
        for d in files[name]:
            if not isinstance(d["_id"], str) or not d["text"].strip():
                problems.append(f"{name}: bad record {d['_id']!r}")
    return problems


def write_exports(files: dict, export_dir: Path) -> None:
    for name, records in files.items():
        path = export_dir / name
        if name.endswith(".tsv"):
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", encoding="utf-8", newline="") as f:
                writer = csv.writer(f, delimiter="\t", lineterminator="\n")
                writer.writerow(["query-id", "corpus-id", "score"])
                writer.writerows(records)
        else:
            write_jsonl(path, records)


def main() -> None:
    """Run this step alone: python -m arsynth.export [--config ...] [--set key=value]"""
    import argparse

    from arsynth.config import load_config

    parser = argparse.ArgumentParser(description="Export training and evaluation files.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(args.config, args.set)
    out_dir = Path(cfg["output_dir"])
    chunks = list(read_jsonl(out_dir / "chunks.jsonl"))
    queries = list(read_jsonl(out_dir / "queries.jsonl"))
    negatives_path = out_dir / "negatives.jsonl"
    negatives = list(read_jsonl(negatives_path)) if negatives_path.exists() else []
    splits = json.loads((out_dir / "splits.json").read_text(encoding="utf-8"))

    files = build_exports(chunks, queries, negatives, splits, cfg.get("export", {}))
    problems = check_exports(chunks, queries, negatives, splits, files)
    if problems:
        for p in problems[:20]:
            log.error(p)
        raise SystemExit(f"Export check failed with {len(problems)} problem(s); nothing written.")

    export_dir = out_dir / "export"
    write_exports(files, export_dir)
    counts = {name: len(records) for name, records in files.items()}
    counts["documents_by_split"] = dict(Counter(splits.values()))
    (export_dir / "export_stats.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    for name, n in counts.items():
        log.info("%-24s %s", name, n)
    log.info("Export checks passed. Files are in %s", export_dir)


if __name__ == "__main__":
    main()
