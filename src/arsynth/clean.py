"""Step 3: clean extracted Arabic text and drop documents that are not usable."""
import logging
import re
import unicodedata
from collections import Counter
from pathlib import Path

log = logging.getLogger(__name__)

DIACRITICS = re.compile("[\u064B-\u065F\u0670\u06D6-\u06ED]")  # tashkeel and Quranic marks
TATWEEL = "\u0640"  # ـ the stretching character: كـتـاب -> كتاب
# Invisible characters: zero-width space/joiners, direction marks, BOM, soft hyphen.
INVISIBLE = re.compile("[\u200B-\u200F\u202A-\u202E\u2066-\u2069\u061C\uFEFF\u00AD]")
SPACE_BEFORE_PUNCT = re.compile(r"[ \t]+([،؛؟.:!,;?)\]])")
SPACE_AFTER_OPEN = re.compile(r"([(\[])[ \t]+")
MULTI_SPACE = re.compile(r"[ \t]+")
SENTENCE_END = (".", "؟", "?", "!", ":", "؛")
PAGE_NUMBER = re.compile(r"^[\s\-–—]*(?:\d+|[٠-٩]+)[\s\-–—]*$")


def is_arabic_letter(ch: str) -> bool:
    return ch.isalpha() and ("\u0600" <= ch <= "\u06FF" or "\u0750" <= ch <= "\u077F")


def text_stats(text: str) -> dict:
    """Share of Arabic letters, and share of 'odd' letters (neither Arabic nor A-Z).

    Odd letters such as DŽ or ǁ usually come from a broken PDF font.
    """
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return {"arabic_ratio": 0.0, "odd_ratio": 0.0}
    arabic = sum(is_arabic_letter(ch) for ch in letters)
    odd = sum(not is_arabic_letter(ch) and not ch.isascii() for ch in letters)
    return {
        "arabic_ratio": round(arabic / len(letters), 4),
        "odd_ratio": round(odd / len(letters), 4),
    }


def normalize_characters(text: str, remove_diacritics: bool, remove_tatweel: bool) -> str:
    text = unicodedata.normalize("NFKC", text)  # presentation forms -> normal letters
    text = INVISIBLE.sub("", text)
    if remove_tatweel:
        text = text.replace(TATWEEL, "")
    if remove_diacritics:
        text = DIACRITICS.sub("", text)
    return text


def remove_repeated_lines(pages: list[list[str]], min_pages: int = 3) -> list[list[str]]:
    """Drop page headers/footers: short lines found on at least half of the pages."""
    if len(pages) < min_pages:
        return pages
    counts = Counter(line for page in pages for line in set(page) if 0 < len(line) < 80)
    repeated = {line for line, n in counts.items() if n >= len(pages) / 2}
    return [[line for line in page if line not in repeated] for page in pages]


def join_wrapped_lines(lines: list[str], heading_max_chars: int) -> list[str]:
    """Rebuild paragraphs from lines that a PDF wrapped in the middle of a sentence.

    A line is joined to the next one unless it ends a sentence or is short
    (short lines are usually headings). Empty strings in the result mark paragraph breaks.
    """
    paragraphs: list[str] = []
    current = ""
    for line in lines:
        if not line:
            continue
        current = f"{current} {line}" if current else line
        if line.endswith(SENTENCE_END) or len(line) <= heading_max_chars:
            paragraphs.append(current)
            current = ""
    if current:
        paragraphs.append(current)
    return paragraphs


def clean_text(text: str, cfg: dict) -> str:
    text = normalize_characters(
        text,
        remove_diacritics=cfg.get("remove_diacritics", True),
        remove_tatweel=cfg.get("remove_tatweel", True),
    )
    pages = []
    for page in text.split("\f"):
        lines = [MULTI_SPACE.sub(" ", line).strip() for line in page.splitlines()]
        pages.append([line for line in lines if not PAGE_NUMBER.match(line)])
    if cfg.get("remove_repeated_lines", True):
        pages = remove_repeated_lines(pages)

    paragraphs: list[str] = []
    for lines in pages:
        if cfg.get("join_wrapped_lines", True):
            paragraphs.extend(join_wrapped_lines(lines, cfg.get("heading_max_chars", 50)))
        else:
            paragraphs.extend(line for line in lines if line)

    text = "\n\n".join(paragraphs)
    text = SPACE_BEFORE_PUNCT.sub(r"\1", text)  # "العربية ،" -> "العربية،"
    text = SPACE_AFTER_OPEN.sub(r"\1", text)    # "( سهول" -> "(سهول"
    return text.strip()


def clean_documents(docs, cfg: dict):
    """Yield cleaned documents; documents that fail the quality checks are logged and dropped."""
    min_arabic = cfg.get("min_arabic_ratio", 0.5)
    max_odd = cfg.get("max_odd_ratio", 0.02)
    min_chars = cfg.get("min_chars", 200)
    for doc in docs:
        text = clean_text(doc["text"], cfg)
        stats = text_stats(text)
        reason = None
        if len(text) < min_chars:
            reason = f"too short ({len(text)} chars)"
        elif stats["arabic_ratio"] < min_arabic:
            reason = f"too little Arabic ({stats['arabic_ratio']:.0%})"
        elif stats["odd_ratio"] > max_odd:
            reason = f"broken characters ({stats['odd_ratio']:.1%}), probably a bad PDF font"
        if reason:
            log.warning("Dropping %s: %s", doc["source"], reason)
            continue
        yield {**doc, "text": text, "n_chars": len(text), **stats}


def main() -> None:
    """Run this step alone: python -m arsynth.clean [--config ...] [--set key=value]"""
    import argparse

    from arsynth.config import load_config
    from arsynth.jsonl import read_jsonl, write_jsonl

    parser = argparse.ArgumentParser(description="Clean extracted documents.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--set", action="append", default=[])
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(args.config, args.set)
    out_dir = Path(cfg["output_dir"])
    docs = read_jsonl(out_dir / "documents.jsonl")
    count = write_jsonl(out_dir / "documents_clean.jsonl", clean_documents(docs, cfg["cleaning"]))
    log.info("Wrote %d clean documents to %s", count, out_dir / "documents_clean.jsonl")


if __name__ == "__main__":
    main()
