"""Optional step before extract: keep only the documents written in the wanted dialect.

Web text labelled "Najdi" also holds MSA, other dialects, ads and poetry. An LLM reads
every candidate .txt file once and answers with its dialect, the share of dialect
(not MSA) text, and the kind of content. The answers are cached, so two configs
(Najdi and Hijazi) can share one pool of candidates and pay for it once.

Documents that pass are copied to input_dir, where the extract step reads them.
Every verdict is in dialect_labels.tsv next to them.
"""
import asyncio
import csv
import hashlib
import json
import logging
import shutil
from pathlib import Path

from arsynth.extract import read_txt

log = logging.getLogger(__name__)

DIALECTS = {"najdi", "hijazi", "other_gulf", "other_dialect", "msa", "mixed", "not_arabic"}
CONTENTS = {"ok", "poetry", "spam", "list", "offensive", "broken"}


def text_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def parse_label(answer: dict) -> dict | None:
    """Check the model's answer; None if it is not usable."""
    dialect = str(answer.get("dialect", "")).strip().lower()
    content = str(answer.get("content", "")).strip().lower()
    try:
        share = float(answer.get("dialect_share"))
    except (TypeError, ValueError):
        return None
    if dialect not in DIALECTS or content not in CONTENTS or not 0 <= share <= 100:
        return None
    return {"dialect": dialect, "dialect_share": share, "content": content}


def passes(label: dict, cfg: dict) -> bool:
    return (
        label["dialect"] == cfg["keep"]
        and label["dialect_share"] >= cfg.get("min_dialect_share", 50)
        and label["content"] in cfg.get("contents", ["ok"])
    )


def load_cache(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return {r["hash"]: r for r in map(json.loads, f) if r.get("label")}


async def classify(docs, prompt, system, gen_cfg, client, cache_path: Path, max_chars: int) -> dict[str, dict]:
    """Label every (name, text) pair: {name: label}. Labels already in the cache are reused."""
    from arsynth.generate import render
    from arsynth.llm import RateLimiter, chat_json

    cache = load_cache(cache_path)
    labels = {name: cache[text_hash(text)]["label"] for name, text in docs if text_hash(text) in cache}
    todo = [(name, text) for name, text in docs if name not in labels]
    log.info("Dialect check: %d requests to send (%d already labelled)", len(todo), len(labels))

    semaphore = asyncio.Semaphore(gen_cfg.get("max_concurrency", 8))
    limiter = RateLimiter(gen_cfg.get("requests_per_minute"))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    done = 0

    with open(cache_path, "a", encoding="utf-8") as out:  # noqa: ASYNC230

        async def one(name: str, text: str) -> None:
            nonlocal done
            async with semaphore:
                try:
                    # The start of a long page is enough to tell its dialect.
                    answer, _ = await chat_json(
                        client, gen_cfg, system, render(prompt, passage=text[:max_chars]), limiter
                    )
                except Exception as error:  # noqa: BLE001 - one failed request must not stop the run
                    log.warning("Dialect check failed for %s: %s", name, error)
                    return
            label = parse_label(answer)
            if label is None:
                log.warning("Unusable answer for %s: %s", name, answer)
                return
            labels[name] = label
            out.write(json.dumps({"hash": text_hash(text), "file": name, "label": label}, ensure_ascii=False) + "\n")
            out.flush()
            done += 1
            if done % 100 == 0:
                log.info("Dialect check: %d/%d done", done, len(todo))

        await asyncio.gather(*(one(name, text) for name, text in todo))
    return labels


def run(cfg: dict) -> None:
    """Candidates in dialect_filter.candidates_dir -> the files that pass, in input_dir."""
    dcfg = cfg.get("dialect_filter") or {}
    if not dcfg.get("enabled"):
        log.info("dialect_filter.enabled is false: nothing to do")
        return
    from arsynth.llm import make_client

    gen = cfg["generation"]
    source = Path(dcfg["candidates_dir"])
    files = sorted(source.glob("*.txt"))
    if not files:
        raise SystemExit(f"No .txt files in {source}: run the download script first")
    docs = [(p.name, read_txt(p)) for p in files]

    prompts_dir = Path(gen["prompts_dir"])
    prompt = (prompts_dir / dcfg.get("prompt_file", "classify.txt")).read_text(encoding="utf-8")
    system = "أنت خبير في اللهجات العربية، وخاصة لهجات السعودية. أجب بكائن JSON فقط."
    labels = asyncio.run(
        classify(docs, prompt, system, gen, make_client(gen), Path(dcfg["cache"]), dcfg.get("max_chars", 3000))
    )
    missing = len(files) - len(labels)
    if missing:
        # Do not go on with part of the pages: the dataset would depend on which requests failed.
        raise SystemExit(
            f"{missing} of {len(files)} pages have no dialect label (server errors, see the warnings above).\n"
            "Run the same command again: only those pages are sent. "
            "If every request fails, check the server first."
        )

    target = Path(cfg["input_dir"])
    if target.exists():
        shutil.rmtree(target)  # only files that pass now, not those of an earlier run
    target.mkdir(parents=True)
    kept = 0
    with open(target / "dialect_labels.tsv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["file", "dialect", "dialect_share", "content", "kept"])
        for path in files:
            label = labels.get(path.name)
            ok = label is not None and passes(label, dcfg)
            if label is not None:
                writer.writerow([path.name, label["dialect"], label["dialect_share"], label["content"], ok])
            if ok:
                shutil.copy2(path, target / path.name)
                kept += 1
    sources = source / "SOURCES.tsv"
    if sources.exists():
        shutil.copy2(sources, target / "SOURCES.tsv")
    log.info("Kept %d of %d documents as %s (labels in %s)", kept, len(files), dcfg["keep"], target)


if __name__ == "__main__":
    from arsynth.cli import run_single

    run_single("dialect")
