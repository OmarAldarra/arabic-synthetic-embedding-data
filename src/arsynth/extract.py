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
# Normal Arabic text never uses them; PDFs often do, together with reversed word order.
PRESENTATION_FORMS = re.compile("[\uFB50-\uFDFF\uFE70-\uFEFF]")

# In visual order, brackets are stored mirrored: "(" appears as ")".
MIRROR_BRACKETS = str.maketrans("()[]{}«»", ")(][}{»«")

# In visual order, punctuation that ends a word is stored before it: "،الشرق".
LEADING_PUNCT = re.compile(r"^([،؛؟.:!,;?]+)(.+)$")


def _fix_visual_token(token: str) -> str:
    token = token.translate(MIRROR_BRACKETS)
    match = LEADING_PUNCT.match(token)
    if match:
        token = match.group(2) + match.group(1)
    return token


def fix_visual_arabic_line(line: str, mode: str = "auto") -> str:
    """Repair one PDF line stored in visual (right-to-left drawn) order.

    mode "auto": fix only lines that contain presentation forms, the usual sign
    of visual order. "on": fix every line. "off": leave the line as it is.
    """
    if mode == "off" or (mode == "auto" and not PRESENTATION_FORMS.search(line)):
        return line
    # NFKC maps each letter shape back to the normal letter (e.g. U+FEE3 -> U+0645).
    line = unicodedata.normalize("NFKC", line)
    # Letters inside each word are already in order; only the word order is reversed.
    # Then each word gets its brackets un-mirrored and its punctuation moved back to the end.
    return " ".join(_fix_visual_token(token) for token in reversed(line.split()))


def read_pdf(path: Path, rtl_fix: str = "auto") -> str:
    import pymupdf

    pages = []
    with pymupdf.open(str(path)) as pdf:
        for page in pdf:
            # sort=True reads blocks top-to-bottom, which helps multi-column layouts.
            text = page.get_text("text", sort=True)
            lines = [fix_visual_arabic_line(line, rtl_fix) for line in text.splitlines()]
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
