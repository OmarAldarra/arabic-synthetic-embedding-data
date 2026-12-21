"""Step 6: keep only good queries.

Order: cheap rules -> exact dedup -> semantic dedup -> round-trip -> optional LLM judge.
Cheap checks run first, so the expensive ones see fewer queries.
Every dropped query is kept in queries_rejected.jsonl with its reason.
"""
import asyncio
import json
import logging
from collections import Counter
from pathlib import Path

import numpy as np

from arsynth.clean import text_stats
from arsynth.textnorm import lexical_overlap, normalize_for_matching

log = logging.getLogger(__name__)

# Words common in Gulf / Levantine / Egyptian dialects and rare in MSA. Used only to *flag*.
# Not here: "اي" (it is MSA "أي" once hamza is removed) and "كذا" (MSA "كذا وكذا").
DIALECT_MARKERS = {
    normalize_for_matching(word)
    for word in (  # noqa: SIM905 - a word list is easier to read and edit as text
        "ايش وش شلون ليش وين فين شنو شو ابغى ابي ابغي يبغى بغيت ودي عشان علشان مو مب "
        "اللي هالحين الحين دحين ايوه لسه لسا بدي بدك هيك منو مين ازاي"
    ).split()
}


def is_dialect(text: str) -> bool:
    return bool(set(normalize_for_matching(text).split()) & DIALECT_MARKERS)


def rule_reason(query: dict, passage: str, cfg: dict) -> str | None:
    """The first rule the query breaks, or None if it passes them all."""
    text = query.get("text")
    if not text:
        return "empty"
    if len(text) < cfg.get("min_query_chars", 0):
        return "too_short"
    if len(text) > cfg.get("max_query_chars", 10_000):
        return "too_long"
    if text_stats(text)["arabic_ratio"] < cfg.get("min_arabic_ratio", 0):
        return "not_arabic"
    limits = cfg.get("max_lexical_overlap") or {}
    limit = limits.get(query["query_type"], 1.0) if isinstance(limits, dict) else limits
    if lexical_overlap(text, passage) > limit:
        return "copied_from_passage"
    return None


def semantic_duplicates(vectors: np.ndarray, threshold: float) -> list[int | None]:
    """For each query, the index of an earlier kept query it nearly repeats (or None)."""
    sims = vectors @ vectors.T
    kept: list[int] = []
    duplicate_of: list[int | None] = []
    for i in range(len(vectors)):
        earlier = [k for k in kept if sims[i, k] >= threshold]
        duplicate_of.append(earlier[0] if earlier else None)
        if not earlier:
            kept.append(i)
    return duplicate_of


def source_ranks(query_vecs: np.ndarray, passage_vecs: np.ndarray, sources: list[int]) -> list[int]:
    """Rank (1 = best) of each query's own passage among all passages."""
    ranks = []
    for start in range(0, len(query_vecs), 1024):  # in blocks, to keep memory small
        scores = query_vecs[start : start + 1024] @ passage_vecs.T
        for row, source in zip(scores, sources[start : start + 1024], strict=True):
            ranks.append(int((row > row[source]).sum()) + 1)
    return ranks


async def judge(records, passages, prompt, system, gen_cfg, client, cache_path=None) -> list[bool | None]:
    """Ask the LLM whether each query is answerable from its passage. None = no answer.

    Verdicts are appended to cache_path as they arrive, so a stopped run does not
    ask the same questions again (the cache is used only while the query text matches).
    """
    from arsynth.generate import render
    from arsynth.jsonl import read_jsonl
    from arsynth.llm import RateLimiter, chat_json

    cache = {}
    if cache_path is not None and Path(cache_path).exists():
        cache = {r["query_id"]: r for r in read_jsonl(cache_path)}
    verdicts: list[bool | None] = [None] * len(records)
    todo = []
    for i, record in enumerate(records):
        hit = cache.get(record["query_id"])
        if hit is not None and hit["text"] == record["text"]:
            verdicts[i] = hit["answerable"]
        else:
            todo.append(i)
    log.info("LLM judge: %d requests to send (%d already judged)", len(todo), len(records) - len(todo))

    semaphore = asyncio.Semaphore(gen_cfg.get("max_concurrency", 8))
    limiter = RateLimiter(gen_cfg.get("requests_per_minute"))
    extra = gen_cfg.get("prompt_values") or {}
    done = 0
    system = render(system, **extra)
    out = open(cache_path, "a", encoding="utf-8") if cache_path is not None else None  # noqa: ASYNC230, SIM115

    async def one(i):
        nonlocal done
        record = records[i]
        async with semaphore:
            try:
                answer, _ = await chat_json(
                    client, gen_cfg, system, render(prompt, **extra, query=record["text"], passage=passages[i]), limiter
                )
                verdicts[i] = bool(answer.get("answerable"))
            except Exception as error:  # noqa: BLE001 - keep the query when the judge fails
                log.warning("Judge failed for %s: %s", record["query_id"], error)
        if out is not None and verdicts[i] is not None:
            line = {"query_id": record["query_id"], "text": record["text"], "answerable": verdicts[i]}
            out.write(json.dumps(line, ensure_ascii=False) + "\n")
            out.flush()
        done += 1
        if done % 100 == 0:
            log.info("LLM judge: %d/%d done", done, len(todo))

    try:
        await asyncio.gather(*(one(i) for i in todo))
    finally:
        if out is not None:
            out.close()
    return verdicts


def filter_queries(queries, chunks, splits, cfg, encoder=None, judge_fn=None):
    """Return (kept, rejected). Each record gets "split"; rejected ones get "reason"."""
    chunk_index = {c["chunk_id"]: i for i, c in enumerate(chunks)}
    kept, rejected = [], []

    def reject(record, reason):
        rejected.append({**record, "reason": reason})

    # 1. Rules and exact duplicates (after Arabic normalization).
    seen = set()
    for q in sorted(queries, key=lambda r: r["query_id"]):  # fixed order: same result every run
        q = {**q, "split": splits[q["doc_id"]]}
        passage = chunks[chunk_index[q["chunk_id"]]]["text"]
        reason = rule_reason(q, passage, cfg)
        if reason:
            reject(q, reason)
            continue
        key = normalize_for_matching(q["text"])
        if key in seen:
            reject(q, "duplicate")
            continue
        seen.add(key)
        if cfg.get("dialect_flag", True):
            q["is_dialect"] = is_dialect(q["text"])
        kept.append(q)

    # 2. Semantic duplicates and round-trip need the embedding model.
    roundtrip = cfg.get("roundtrip", {})
    if encoder is not None and kept:
        query_vecs = encoder.encode_queries([q["text"] for q in kept])
        threshold = cfg.get("dedup_threshold")
        if threshold:
            dups = semantic_duplicates(query_vecs, threshold)
            keep_mask = [d is None for d in dups]
            for q, d in zip(kept, dups, strict=True):
                if d is not None:
                    reject(q, "near_duplicate")
            kept = [q for q, k in zip(kept, keep_mask, strict=True) if k]
            query_vecs = query_vecs[keep_mask]
        if roundtrip.get("enabled", True) and kept:
            passage_vecs = encoder.encode_passages([c["text"] for c in chunks])
            ranks = source_ranks(query_vecs, passage_vecs, [chunk_index[q["chunk_id"]] for q in kept])
            top_k = roundtrip.get("top_k", 3)
            survivors = []
            for q, rank in zip(kept, ranks, strict=True):
                q["roundtrip_rank"] = rank
                limit = top_k.get(q["split"], 3) if isinstance(top_k, dict) else top_k
                if rank <= limit:
                    survivors.append(q)
                else:
                    reject(q, "roundtrip")
            kept = survivors

    # 3. Optional LLM judge, last because it is the most expensive check.
    if judge_fn is not None and kept:
        verdicts = judge_fn(kept, [chunks[chunk_index[q["chunk_id"]]]["text"] for q in kept])
        log.info(
            "LLM judge: %d answerable, %d not answerable, %d no verdict",
            verdicts.count(True), verdicts.count(False), verdicts.count(None),
        )
        survivors = []
        for q, verdict in zip(kept, verdicts, strict=True):
            q["judge_answerable"] = verdict
            if verdict is False:
                reject(q, "judge_not_answerable")
            else:
                survivors.append(q)
        kept = survivors
    return kept, rejected


def summarize(kept, rejected) -> dict:
    return {
        "kept": len(kept),
        "rejected": len(rejected),
        "rejected_by_reason": dict(Counter(r["reason"] for r in rejected).most_common()),
        "kept_by_type": dict(Counter(q["query_type"] for q in kept).most_common()),
        "kept_by_split": dict(Counter(q["split"] for q in kept).most_common()),
        "kept_dialect": sum(bool(q.get("is_dialect")) for q in kept),
    }


def run(cfg: dict) -> None:
    """Filter queries_raw.jsonl -> queries.jsonl (+ rejected, stats, splits.json)."""
    from arsynth.config import resolve_device
    from arsynth.jsonl import read_jsonl, write_jsonl
    from arsynth.split import assign_splits

    out_dir = Path(cfg["output_dir"])
    fcfg = cfg["filtering"]

    chunks = list(read_jsonl(out_dir / "chunks.jsonl"))
    queries = list(read_jsonl(out_dir / "queries_raw.jsonl"))
    splits = assign_splits([c["doc_id"] for c in chunks], cfg["split"], cfg.get("seed", 42))
    (out_dir / "splits.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")

    encoder = None
    if fcfg.get("roundtrip", {}).get("enabled", True) or fcfg.get("dedup_threshold"):
        from arsynth.embed import load_encoder

        device = resolve_device(cfg.get("device", "auto"))
        log.info("Loading %s on %s", cfg["embedding"]["model"], device)
        encoder = load_encoder(cfg["embedding"], device)

    judge_fn = None
    judge_cfg = fcfg.get("llm_judge", {})
    if judge_cfg.get("enabled"):
        from arsynth.llm import make_client

        gen = cfg["generation"]
        prompts_dir = Path(gen["prompts_dir"])
        prompt = (prompts_dir / judge_cfg.get("prompt_file", "judge.txt")).read_text(encoding="utf-8")
        system = (prompts_dir / "system.txt").read_text(encoding="utf-8")
        client = make_client(gen)

        def judge_fn(records, passages):
            return asyncio.run(
                judge(records, passages, prompt, system, gen, client, out_dir / "judge_cache.jsonl")
            )

    kept, rejected = filter_queries(queries, chunks, splits, fcfg, encoder, judge_fn)
    write_jsonl(out_dir / "queries.jsonl", kept)
    write_jsonl(out_dir / "queries_rejected.jsonl", rejected)
    stats = summarize(kept, rejected)
    (out_dir / "filter_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    log.info("Kept %d of %d queries", stats["kept"], stats["kept"] + stats["rejected"])
    log.info("Rejected by reason: %s", stats["rejected_by_reason"])


if __name__ == "__main__":
    from arsynth.cli import run_single

    run_single("filter")
