"""Statistics of a finished run: counts, length distributions, query types, filter results.

Writes stats.json (for scripts) and stats.md (tables to paste into the report).
"""
import bisect
import itertools
import json
import logging
from collections import Counter
from pathlib import Path

import numpy as np

from arsynth.jsonl import read_jsonl

log = logging.getLogger(__name__)


def describe(values) -> dict:
    """Count, mean and percentiles of a list of numbers."""
    if not values:
        return {"count": 0}
    a = np.asarray(values, dtype=float)
    return {
        "count": int(a.size),
        "mean": round(float(a.mean()), 1),
        "min": int(a.min()),
        "p5": int(np.percentile(a, 5)),
        "median": int(np.median(a)),
        "p95": int(np.percentile(a, 95)),
        "max": int(a.max()),
    }


def histogram(values, edges: list[int]) -> dict:
    """Counts per bucket: edges [0, 100, 200] -> {"0-99": n, "100-199": n, "200+": n}."""
    labels = [f"{low}-{high - 1}" for low, high in itertools.pairwise(edges)] + [f"{edges[-1]}+"]
    counts = dict.fromkeys(labels, 0)
    for v in values:
        counts[labels[max(bisect.bisect_right(edges, v) - 1, 0)]] += 1
    return counts


def compute(out_dir: Path) -> dict:
    def load(name):
        path = out_dir / name
        return list(read_jsonl(path)) if path.exists() else []

    docs, clean, chunks = load("documents.jsonl"), load("documents_clean.jsonl"), load("chunks.jsonl")
    raw, kept, rejected = load("queries_raw.jsonl"), load("queries.jsonl"), load("queries_rejected.jsonl")
    negatives = load("negatives.jsonl")
    splits = json.loads((out_dir / "splits.json").read_text()) if (out_dir / "splits.json").exists() else {}
    generated = [q for q in raw if q.get("text")]
    ranks = [q["roundtrip_rank"] for q in kept if "roundtrip_rank" in q]
    roundtrip_rejected = sum(r["reason"] == "roundtrip" for r in rejected)

    by_type = {}
    for t in sorted({q["query_type"] for q in generated}):
        g = sum(q["query_type"] == t for q in generated)
        k = [q for q in kept if q["query_type"] == t]
        by_type[t] = {
            "generated": g,
            "kept": len(k),
            "kept_share": round(len(k) / g, 3) if g else 0,
            "words": describe([len(q["text"].split()) for q in k]),
        }

    return {
        "counts": {
            "documents_extracted": len(docs),
            "documents_after_cleaning": len(clean),
            "chunks": len(chunks),
            "queries_generated": len(generated),
            "empty_answers": len(raw) - len(generated),
            "queries_kept": len(kept),
            "pairs_by_split": dict(Counter(q["split"] for q in kept)),
            "documents_by_split": dict(Counter(splits.values())),
            "train_queries_with_negatives": len(negatives),
            "train_triplets": sum(len(n["negative_ids"]) for n in negatives),
            "dialect_flagged": sum(bool(q.get("is_dialect")) for q in kept),
        },
        "rejected_by_reason": dict(Counter(r["reason"] for r in rejected).most_common()),
        "query_types": by_type,
        "lengths": {
            "document_chars": describe([d["n_chars"] for d in clean]),
            "chunk_tokens": describe([c["n_tokens"] for c in chunks]),
            "chunk_tokens_histogram": histogram([c["n_tokens"] for c in chunks], [0, 100, 200, 300, 400]),
            "query_words": describe([len(q["text"].split()) for q in kept]),
            "query_words_histogram": histogram([len(q["text"].split()) for q in kept], [0, 3, 6, 10, 15, 20]),
        },
        "roundtrip": {
            "rank_1_share": round(sum(r == 1 for r in ranks) / len(ranks), 3) if ranks else None,
            "rank_le_3_share": round(sum(r <= 3 for r in ranks) / len(ranks), 3) if ranks else None,
            "rejected": roundtrip_rejected,
            "pass_rate": round(len(ranks) / (len(ranks) + roundtrip_rejected), 3) if ranks else None,
        },
    }


def to_markdown(s: dict) -> str:
    lines = ["# Dataset statistics", "", "## Counts", "", "| Item | Value |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in s["counts"].items()]
    lines += ["", "## Rejected queries by reason", "", "| Reason | Count |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in s["rejected_by_reason"].items()]
    lines += ["", "## Query types", "", "| Type | Generated | Kept | Kept share | Median words | p95 words |",
              "|---|---|---|---|---|---|"]
    for t, v in s["query_types"].items():
        w = v["words"]
        lines.append(f"| {t} | {v['generated']} | {v['kept']} | {v['kept_share']:.0%} | "
                     f"{w.get('median', '-')} | {w.get('p95', '-')} |")
    lines += ["", "## Lengths", "", "| Measure | Count | Mean | Min | p5 | Median | p95 | Max |",
              "|---|---|---|---|---|---|---|---|"]
    for name in ("document_chars", "chunk_tokens", "query_words"):
        d = s["lengths"][name]
        lines.append(f"| {name} | " + " | ".join(str(d.get(k, "-")) for k in
                                                ("count", "mean", "min", "p5", "median", "p95", "max")) + " |")
    for name in ("chunk_tokens_histogram", "query_words_histogram"):
        lines += ["", f"**{name}**", "", "| Bucket | Count |", "|---|---|"]
        lines += [f"| {k} | {v} |" for k, v in s["lengths"][name].items()]
    lines += ["", "## Round-trip filter", "", "| Measure | Value |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in s["roundtrip"].items()]
    return "\n".join(lines) + "\n"


def run(cfg: dict) -> None:
    """Compute statistics of the run in output_dir -> stats.json and stats.md."""
    out_dir = Path(cfg["output_dir"])
    s = compute(out_dir)
    (out_dir / "stats.json").write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "stats.md").write_text(to_markdown(s), encoding="utf-8")
    c = s["counts"]
    log.info("%d documents, %d chunks, %d of %d queries kept", c["documents_after_cleaning"],
             c["chunks"], c["queries_kept"], c["queries_generated"])
    log.info("Statistics written to %s and %s", out_dir / "stats.json", out_dir / "stats.md")


if __name__ == "__main__":
    from arsynth.cli import run_single

    run_single("stats")
