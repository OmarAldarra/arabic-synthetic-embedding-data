"""Step 5: generate search queries for every chunk with an LLM.

One request per (chunk, query type). Prompts are text files in prompts/.
Results are appended to queries_raw.jsonl as they arrive, so a run that stops
(network error, Ctrl+C) continues where it stopped and never pays twice.
"""
import asyncio
import json
import logging
from collections.abc import Iterable
from pathlib import Path

from arsynth.jsonl import read_jsonl
from arsynth.llm import chat_json

log = logging.getLogger(__name__)

FATAL_STATUS = {401, 403, 404}


def load_prompts(prompts_dir: str | Path, query_types: Iterable[str]) -> dict[str, str]:
    prompts_dir = Path(prompts_dir)
    prompts = {"system": (prompts_dir / "system.txt").read_text(encoding="utf-8")}
    for name in query_types:
        prompts[name] = (prompts_dir / f"{name}.txt").read_text(encoding="utf-8")
    return prompts


def render(template: str, **values) -> str:
    """Fill {name} placeholders. Plain replace, so JSON braces in the prompt stay as they are."""
    for key, value in values.items():
        template = template.replace("{" + key + "}", str(value))
    return template


def clean_queries(raw, n: int) -> list[str]:
    """Keep up to n distinct, non-empty strings from the model's "queries" list."""
    queries, seen = [], set()
    for q in raw if isinstance(raw, list) else []:
        if isinstance(q, str) and q.strip() and q.strip() not in seen:
            seen.add(q.strip())
            queries.append(q.strip())
    return queries[:n]


def done_tasks(path: Path) -> set[tuple[str, str]]:
    """(chunk_id, query_type) pairs already answered in an earlier run."""
    if not path.exists():
        return set()
    return {(r["chunk_id"], r["query_type"]) for r in read_jsonl(path)}


async def generate(chunks: list[dict], cfg: dict, prompts: dict, client, out_path: Path) -> dict:
    """Generate queries for all chunks; append one record per query to out_path."""
    per_type = {t: n for t, n in cfg["queries_per_chunk"].items() if n > 0}
    done = done_tasks(out_path)
    tasks = [(c, t) for c in chunks for t in per_type if (c["chunk_id"], t) not in done]
    log.info("%d requests to send (%d already done)", len(tasks), len(done))

    semaphore = asyncio.Semaphore(cfg.get("max_concurrency", 8))
    stats = {"requests": 0, "queries": 0, "empty": 0, "failed": 0, "tokens": 0}
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Small appends to a local file are fast enough to do inside the event loop.
    with open(out_path, "a", encoding="utf-8") as out:  # noqa: ASYNC230

        async def one(chunk: dict, query_type: str) -> None:
            n = per_type[query_type]
            user = render(prompts[query_type], n=n, title=chunk.get("title", ""), passage=chunk["text"])
            async with semaphore:  # at most max_concurrency requests at the same time
                try:
                    answer, tokens = await chat_json(client, cfg, prompts["system"], user)
                except Exception as error:
                    # Wrong key (401), no access (403) or unknown model (404): every other
                    # request will fail the same way, so stop now instead of trying them all.
                    if getattr(error, "status_code", None) in FATAL_STATUS:
                        raise
                    stats["failed"] += 1
                    log.warning("Failed %s/%s: %s", chunk["chunk_id"], query_type, error)
                    return
            stats["requests"] += 1
            stats["tokens"] += tokens
            queries = clean_queries(answer.get("queries"), n)
            if not queries:
                stats["empty"] += 1
                # Record the empty answer too, so it is not asked again on the next run.
                queries = [None]
            for i, text in enumerate(queries):
                record = {
                    "query_id": f"{chunk['chunk_id']}-{query_type}-{i}",
                    "chunk_id": chunk["chunk_id"],
                    "doc_id": chunk["doc_id"],
                    "query_type": query_type,
                    "text": text,
                    "model": cfg["model"],
                }
                out.write(json_line(record))
                stats["queries"] += text is not None
            out.flush()
            if stats["requests"] % 50 == 0:
                log.info("%d/%d requests done", stats["requests"], len(tasks))

        await asyncio.gather(*(one(c, t) for c, t in tasks))
    return stats


def json_line(record: dict) -> str:
    return json.dumps(record, ensure_ascii=False) + "\n"


def main() -> None:
    """Run this step alone: python -m arsynth.generate [--config ...] [--set key=value]"""
    import argparse

    from arsynth.config import load_config
    from arsynth.llm import make_client

    parser = argparse.ArgumentParser(description="Generate queries for chunks with an LLM.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(args.config, args.set)
    gen = cfg["generation"]
    out_dir = Path(cfg["output_dir"])

    chunks = list(read_jsonl(out_dir / "chunks.jsonl"))
    if gen.get("max_chunks"):
        chunks = chunks[: gen["max_chunks"]]  # try a few chunks before paying for all
    prompts = load_prompts(gen["prompts_dir"], [t for t, n in gen["queries_per_chunk"].items() if n > 0])
    client = make_client(gen)
    # Hide the one-line log per request. The HTTP library logs under "httpx" or,
    # in newer openai versions, "httpx2".
    for name in ("httpx", "httpx2", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)
    log.info("Model %s at %s", gen["model"], client.base_url)
    try:
        stats = asyncio.run(generate(chunks, gen, prompts, client, out_dir / "queries_raw.jsonl"))
    except Exception as error:
        if getattr(error, "status_code", None) not in FATAL_STATUS:
            raise
        hints = {
            401: "the API key was refused: check OPENAI_API_KEY, and OPENAI_BASE_URL for a non-OpenAI server",
            403: "this key has no access to the model or server",
            404: "unknown model or wrong server address: check generation.model and OPENAI_BASE_URL",
        }
        raise SystemExit(f"Stopped: {hints[error.status_code]}.\nServer said: {error}") from None
    log.info("Done: %s", stats)


if __name__ == "__main__":
    main()
