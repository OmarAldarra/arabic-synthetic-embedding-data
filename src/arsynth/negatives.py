"""Step 7: mine hard negatives for training queries.

A hard negative is a passage close to the query in meaning that does NOT answer it.
It teaches the model fine distinctions that random negatives never show.

The parameters follow sentence-transformers' mine_hard_negatives (range_min,
range_max, relative_margin, num_negatives, sampling_strategy). We implement it
here so we can also exclude the neighbouring chunks of the same document: with
overlapping chunks, a neighbour often contains the same sentence, so it is
likely a false negative.
"""
import logging
import random
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


def blocked_chunks(chunk_ids: list[str], source: str) -> set[str]:
    """The source chunk and its direct neighbours in the same document (overlap)."""
    doc_id, _, number = source.rpartition("-")
    n = int(number)
    neighbours = {f"{doc_id}-{n - 1}", f"{doc_id}-{n + 1}"}
    return {source} | (neighbours & set(chunk_ids))


def pick_negatives(
    scores: np.ndarray, positive: int, blocked: set[int], cfg: dict, rng: random.Random
) -> list[int]:
    """Choose negative indices for one query from its scores over the whole corpus."""
    positive_score = scores[positive]
    max_score = positive_score * (1 - cfg.get("relative_margin", 0.0))
    order = [i for i in np.argsort(-scores) if i not in blocked]
    window = order[cfg.get("range_min", 0) : cfg.get("range_max") or len(order)]
    # False-negative guard: drop candidates scored too close to (or above) the positive.
    candidates = [i for i in window if scores[i] <= max_score]
    n = cfg.get("num_negatives", 1)
    if cfg.get("sampling_strategy", "top") == "random":
        return sorted(rng.sample(candidates, min(n, len(candidates))), key=lambda i: -scores[i])
    return candidates[:n]


def mine(queries: list[dict], chunks: list[dict], query_vecs, passage_vecs, cfg: dict, seed: int = 42):
    """Yield one record per query that got at least one negative."""
    rng = random.Random(seed)
    chunk_ids = [c["chunk_id"] for c in chunks]
    index = {cid: i for i, cid in enumerate(chunk_ids)}
    for q, q_vec in zip(queries, query_vecs, strict=True):
        scores = passage_vecs @ q_vec
        positive = index[q["chunk_id"]]
        blocked = {index[cid] for cid in blocked_chunks(chunk_ids, q["chunk_id"])}
        chosen = pick_negatives(scores, positive, blocked, cfg, rng)
        if not chosen:
            continue
        yield {
            "query_id": q["query_id"],
            "positive_id": q["chunk_id"],
            "positive_score": round(float(scores[positive]), 4),
            "negative_ids": [chunk_ids[i] for i in chosen],
            "negative_scores": [round(float(scores[i]), 4) for i in chosen],
        }


def main() -> None:
    """Run this step alone: python -m arsynth.negatives [--config ...] [--set key=value]"""
    import argparse
    import json

    from arsynth.config import load_config, resolve_device
    from arsynth.embed import Encoder
    from arsynth.jsonl import read_jsonl, write_jsonl

    parser = argparse.ArgumentParser(description="Mine hard negatives for training queries.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(args.config, args.set)
    ncfg = cfg["negatives"]
    out_dir = Path(cfg["output_dir"])
    if not ncfg.get("enabled", True):
        log.info("Negative mining is disabled in the config.")
        return

    splits = json.loads((out_dir / "splits.json").read_text(encoding="utf-8"))
    wanted = set(ncfg.get("splits", ["train"]))
    # Negatives come only from documents of the same splits: never show eval passages in training.
    chunks = [c for c in read_jsonl(out_dir / "chunks.jsonl") if splits[c["doc_id"]] in wanted]
    queries = [q for q in read_jsonl(out_dir / "queries.jsonl") if q["split"] in wanted]
    log.info("Mining negatives for %d queries among %d passages", len(queries), len(chunks))

    encoder = Encoder(cfg["embedding"], resolve_device(cfg.get("device", "auto")))
    query_vecs = encoder.encode_queries([q["text"] for q in queries])
    passage_vecs = encoder.encode_passages([c["text"] for c in chunks])
    records = mine(queries, chunks, query_vecs, passage_vecs, ncfg, cfg.get("seed", 42))
    n = write_jsonl(out_dir / "negatives.jsonl", records)
    log.info("%d of %d queries got hard negatives -> %s", n, len(queries), out_dir / "negatives.jsonl")
    if n < len(queries):
        log.info("Queries without negatives keep their (query, positive) pair for training.")


if __name__ == "__main__":
    main()
