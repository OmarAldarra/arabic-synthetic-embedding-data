"""Step 4: split clean documents into passages (chunks) of a bounded number of tokens.

The strategy is pluggable: add a function to CHUNKERS and select it with
chunking.strategy in the config (for example, the strategy from Rahaf's report).
"""
import logging
import re
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

log = logging.getLogger(__name__)

TokenCounter = Callable[[str], int]

# A sentence ends with . ! ? ؟ or ؛ followed by a space. Kept with the sentence.
SENTENCE_SPLIT = re.compile(r"(?<=[.!?؟؛])\s+")
SENTENCE_END = (".", "!", "?", "؟", "؛", ":")


def make_token_counter(tokenizer: str | None) -> TokenCounter:
    """"words" counts words; any other value is a Hugging Face tokenizer name.

    Use the tokenizer of the embedding model, so chunks fit its input limit.
    """
    if not tokenizer or tokenizer == "words":
        return lambda text: len(text.split())
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer)
    return lambda text: len(tok.encode(text, add_special_tokens=False))


def split_sentences(paragraph: str) -> list[str]:
    return [s for s in SENTENCE_SPLIT.split(paragraph) if s]


def split_long_sentence(sentence: str, max_tokens: int, count: TokenCounter) -> list[str]:
    """Last resort for a sentence longer than max_tokens: cut it between words."""
    pieces, current = [], []
    for word in sentence.split():
        if current and count(" ".join([*current, word])) > max_tokens:
            pieces.append(" ".join(current))
            current = []
        current.append(word)
    if current:
        pieces.append(" ".join(current))
    return pieces


def is_heading(paragraph: str, heading_max_chars: int) -> bool:
    return len(paragraph) <= heading_max_chars and not paragraph.endswith(SENTENCE_END)


def sentence_chunker(
    text: str, max_tokens: int, overlap_tokens: int, count: TokenCounter, heading_max_chars: int = 50
) -> list[str]:
    """Pack whole sentences into chunks of at most max_tokens.

    - Never cuts inside a sentence unless the sentence alone is too long.
    - A new chunk starts with the last sentences of the previous one (overlap_tokens),
      so a fact split across the border is complete in at least one chunk.
    - A heading is never left alone at the end of a chunk; it moves to the next one.
    - Paragraph breaks are kept inside chunks.
    """
    # Build a flat list of units: (sentence, starts_new_paragraph, is_heading)
    units: list[tuple[str, bool, bool]] = []
    for paragraph in text.split("\n\n"):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        heading = is_heading(paragraph, heading_max_chars)
        first = True
        for sentence in split_sentences(paragraph):
            for piece in split_long_sentence(sentence, max_tokens, count):
                units.append((piece, first, heading))
                first = False

    def join(chunk_units):
        out = ""
        for i, (sentence, new_paragraph, _) in enumerate(chunk_units):
            sep = "" if i == 0 else ("\n\n" if new_paragraph else " ")
            out += sep + sentence
        return out

    chunks: list[str] = []
    current: list[tuple[str, bool, bool]] = []
    for unit in units:
        if current and count(join([*current, unit])) > max_tokens:
            # Move trailing headings to the next chunk.
            carried = []
            while current and current[-1][2]:
                carried.insert(0, current.pop())
            if current:
                chunks.append(join(current))
            # Overlap: repeat the last non-heading sentences that fit in overlap_tokens.
            overlap = []
            for previous in reversed(current):
                if count(join([previous, *overlap])) > overlap_tokens:
                    break
                overlap.insert(0, previous)
            current = overlap + carried
            # If it still does not fit, drop the overlap, then the headings too:
            # the limit matters more than keeping a heading.
            if count(join([*current, unit])) > max_tokens:
                current = carried
            if count(join([*current, unit])) > max_tokens:
                current = []
        current.append(unit)
    if current and not all(u[2] for u in current):
        chunks.append(join(current))
    return chunks


CHUNKERS = {"sentence": sentence_chunker}


def chunk_documents(docs: Iterable[dict], cfg: dict, count: TokenCounter) -> Iterator[dict]:
    chunker = CHUNKERS[cfg.get("strategy", "sentence")]
    for doc in docs:
        texts = chunker(
            doc["text"],
            max_tokens=cfg["max_tokens"],
            overlap_tokens=cfg.get("overlap_tokens", 0),
            count=count,
            heading_max_chars=cfg.get("heading_max_chars", 50),
        )
        texts = [t for t in texts if len(t) >= cfg.get("min_chars", 0)]
        for i, text in enumerate(texts):
            yield {
                "chunk_id": f"{doc['doc_id']}-{i}",
                "doc_id": doc["doc_id"],
                "title": doc.get("title", ""),
                "text": text,
                "n_tokens": count(text),
            }


def main() -> None:
    """Run this step alone: python -m arsynth.chunk [--config ...] [--set key=value]"""
    import argparse

    from arsynth.config import load_config
    from arsynth.jsonl import read_jsonl, write_jsonl

    parser = argparse.ArgumentParser(description="Split clean documents into chunks.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(args.config, args.set)
    out_dir = Path(cfg["output_dir"])
    count = make_token_counter(cfg["chunking"].get("tokenizer"))
    docs = read_jsonl(out_dir / "documents_clean.jsonl")
    n = write_jsonl(out_dir / "chunks.jsonl", chunk_documents(docs, cfg["chunking"], count))
    log.info("Wrote %d chunks to %s", n, out_dir / "chunks.jsonl")


if __name__ == "__main__":
    main()
