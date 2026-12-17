"""Step 2: extract plain text from a folder of PDF, DOCX and TXT files."""
import hashlib
import logging
import re
import unicodedata
from collections.abc import Iterator
from pathlib import Path

log = logging.getLogger(__name__)

SUPPORTED = {".pdf", ".docx", ".txt", ".md"}

# Arabic text files made on Windows are often in cp1256, not UTF-8.
TEXT_ENCODINGS = ("utf-8-sig", "utf-8", "cp1256")


def read_txt(path: Path) -> str:
    raw = path.read_bytes()
    for encoding in TEXT_ENCODINGS:
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    log.warning("Unknown encoding, replacing bad bytes: %s", path)
    return raw.decode("utf-8", errors="replace")


def read_docx(path: Path) -> str:
    import docx  # python-docx

    document = docx.Document(str(path))
    parts = [p.text for p in document.paragraphs]
    # Text inside tables is not part of document.paragraphs.
    for table in document.tables:
        for row in table.rows:
            parts.append(" | ".join(cell.text for cell in row.cells))
    return "\n".join(parts)


# Arabic "presentation forms": one code point per letter *shape* (start, middle, end).
# Normal Arabic text never uses them. PDFs made this way usually store each line in
# *visual* order: the order the glyphs are drawn on the page, left to right.
PRESENTATION_FORMS = re.compile("[\uFB50-\uFDFF\uFE70-\uFEFF]")

# Reversing a visual line mirrors brackets: "(" must become ")" again.
MIRROR_BRACKETS = str.maketrans("()[]{}«»", ")(][}{»«")

# Numbers and Latin words are written left to right even inside an Arabic line.
LTR_RUN = re.compile(r"[0-9A-Za-z]+(?:[.,:/\-][0-9A-Za-z]+)*")


def visual_to_logical(visual: str) -> str:
    """Turn a right-to-left line from visual (left-to-right drawn) order into reading order."""
    # Reverse first, then NFKC: a lam-alef ligature (one glyph) must be expanded to
    # "لا" only after reversing, or it would come out as "ال".
    text = unicodedata.normalize("NFKC", visual[::-1])
    # Numbers were reversed with everything else: "0002" -> "2000".
    text = LTR_RUN.sub(lambda m: m.group(0)[::-1], text)
    return text.translate(MIRROR_BRACKETS)


def line_from_chars(chars: list[dict]) -> str:
    """Rebuild one line from its glyphs, ordered by their position on the page.

    Some PDFs store glyphs in a different order than they are drawn, and use gaps
    instead of space characters. So we sort by x and add a space at every visible gap.
    """
    chars = sorted(chars, key=lambda c: c["bbox"][0])
    out, previous = "", None
    for char in chars:
        if previous is not None and char["c"] != " " and not out.endswith(" "):
            height = char["bbox"][3] - char["bbox"][1]
            if char["bbox"][0] - previous["bbox"][2] > 0.15 * height:
                out += " "
        out += char["c"]
        previous = char
    return re.sub(" +", " ", out).strip()


def read_pdf(path: Path, rtl_fix: str = "auto") -> str:
    """rtl_fix: "auto" repairs lines with presentation forms, "on" every line, "off" none."""
    import pymupdf

    pages = []
    with pymupdf.open(str(path)) as pdf:
        for page in pdf:
            lines = []
            # "rawdict" gives every glyph with its position; sort=True orders blocks top to bottom.
            for block in page.get_text("rawdict", sort=True)["blocks"]:
                for line in block.get("lines", []):
                    chars = [c for span in line["spans"] for c in span["chars"]]
                    stored = "".join(c["c"] for c in chars)
                    visual = rtl_fix == "on" or (
                        rtl_fix == "auto" and PRESENTATION_FORMS.search(stored)
                    )
                    lines.append(visual_to_logical(line_from_chars(chars)) if visual else stored)
            pages.append("\n".join(lines))
    # A form feed marks page breaks, so later steps can still see them.
    return "\f".join(pages)


READERS = {".pdf": read_pdf, ".docx": read_docx, ".txt": read_txt, ".md": read_txt}


def make_doc_id(relative_path: str) -> str:
    """A short id that stays the same for the same file on every run and every machine."""
    return "d" + hashlib.sha1(relative_path.encode("utf-8")).hexdigest()[:12]


def extract_file(path: Path, pdf_rtl_fix: str = "auto") -> str:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return read_pdf(path, pdf_rtl_fix)
    reader = READERS.get(suffix)
    if reader is None:
        raise ValueError(f"Unsupported file type: {path.suffix}")
    return reader(path)


def iter_documents(
    input_dir: str | Path, min_chars: int = 50, pdf_rtl_fix: str = "auto"
) -> Iterator[dict]:
    """Yield one record per readable document in input_dir (searched recursively)."""
    input_dir = Path(input_dir)
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input folder not found: {input_dir}")

    files = sorted(p for p in input_dir.rglob("*") if p.is_file())
    for path in files:
        if path.suffix.lower() not in SUPPORTED:
            log.info("Skipping unsupported file: %s", path)
            continue
        try:
            text = extract_file(path, pdf_rtl_fix)
        except Exception as error:  # noqa: BLE001 - one broken file must not stop the run
            log.warning("Could not read %s: %s", path, error)
            continue
        if len(text.strip()) < min_chars:
            # Usually a scanned PDF (images, no text layer). OCR is out of scope.
            log.warning("Too little text (scanned PDF?), skipping: %s", path)
            continue
        relative = path.relative_to(input_dir).as_posix()
        yield {
            "doc_id": make_doc_id(relative),
            "source": relative,
            "title": path.stem,
            "text": text,
        }


def main() -> None:
    """Run this step alone: python -m arsynth.extract [--config ...] [--set key=value]"""
    import argparse

    from arsynth.config import load_config
    from arsynth.jsonl import write_jsonl

    parser = argparse.ArgumentParser(description="Extract text from a document folder.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--set", action="append", default=[], help="override, e.g. input_dir=docs")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config(args.config, args.set)
    options = cfg.get("extraction", {})
    docs = iter_documents(
        cfg["input_dir"],
        min_chars=options.get("min_chars", 50),
        pdf_rtl_fix=options.get("pdf_rtl_fix", "auto"),
    )
    out_path = Path(cfg["output_dir"]) / "documents.jsonl"
    count = write_jsonl(out_path, docs)
    log.info("Wrote %d documents to %s", count, out_path)


if __name__ == "__main__":
    main()
