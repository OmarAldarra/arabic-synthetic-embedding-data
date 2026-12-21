"""Download candidate dialect documents from a Hugging Face text dataset as .txt files.

    pip install -e ".[sample]"
    python scripts/download_dialect.py --n 4000

The default source is the ars_Arab ("Najdi Arabic") subset of FineWeb2: web pages written
by people (Common Crawl, 2013-2024), licensed ODC-By 1.0. FineWeb2 has no Hijazi subset;
its "Najdi" label comes from a language classifier (GlotLID) that also puts other Saudi
dialects, Hijazi included, and much MSA there. The dialect step (arsynth run) checks
every page with an LLM and sorts it into Najdi, Hijazi or neither.

Streaming reads only what it needs. A cheap first filter keeps pages that use at least
--min-markers different Saudi dialect words, so the LLM does not read thousands of MSA pages.
"""
import argparse
import csv
import hashlib
import random
import re
from pathlib import Path

from arsynth.clean import text_stats
from arsynth.textnorm import normalize_for_matching

# Common in Najdi and Hijazi speech, rare in MSA. Only for the cheap first filter.
SAUDI_MARKERS = {
    normalize_for_matching(w)
    for w in (  # noqa: SIM905 - a word list is easier to read and edit as text
        "وش وشلون وشو ليه ليش ابي ابغى ابغي يبي يبغى تبي تبغى نبي نبغى الحين هالحين دحين دحين "
        "فين ايش ايوه زين مره عشان علشان اللي ذولا هذولا هذولي مير يوم كذا كدا حق حقي حقك "
        "وين مو مب بعد شي شوي واجد مافي ماني ترا ترى يعني اشوف ابد"
    ).split()
}
# Words that are also everyday MSA: they count only together with a word above.
WEAK = {
    normalize_for_matching(w)
    for w in "يوم كذا حق بعد شي يعني ابد وين ليش مره زين ترا ترى".split()  # noqa: SIM905
}


ARABIC_WORD = re.compile(r"[\u0621-\u064A]{2,}")
# Forum page furniture: "رد: ...", "رقم المشاركة", "اقتباس", dates, member titles.
FORUM_LINE = re.compile(r"^(رد|اقتباس|المشاركة الأصلية كتبت بواسطة)\s*:|رقم المشاركة|\d{1,2}-\d{1,2}-\d{4}")


def clean_page(text: str) -> str:
    """Drop lines with fewer than 3 Arabic words (menus, dates, user names) and forum furniture."""
    lines = [
        line.strip() for line in text.splitlines()
        if len(ARABIC_WORD.findall(line)) >= 3 and not FORUM_LINE.search(line.strip())
    ]
    return "\n".join(lines)


def marker_count(text: str) -> int:
    words = set(normalize_for_matching(text).split()) & SAUDI_MARKERS
    return len(words) if words - WEAK else 0


def keep_page(text: str, args) -> bool:
    if not args.min_chars <= len(text) <= args.max_chars:
        return False
    if text_stats(text)["arabic_ratio"] < 0.7:
        return False
    return marker_count(text) >= args.min_markers


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="HuggingFaceFW/fineweb-2")
    parser.add_argument("--config", default="ars_Arab", help="dataset config (subset); none = \"\"")
    parser.add_argument("--split", default="train")
    parser.add_argument("--text-field", default="text")
    parser.add_argument("--url-field", default="url")
    parser.add_argument("--license", default="ODC-By 1.0 (FineWeb2); Common Crawl terms of use")
    parser.add_argument("--out", default="data/dialect/candidates")
    parser.add_argument("--prefix", default="fw2ars", help="file names: <prefix>_00001.txt")
    parser.add_argument("--n", type=int, default=4000, help="number of pages to save")
    parser.add_argument("--min-chars", type=int, default=400)
    parser.add_argument("--max-chars", type=int, default=5000)
    parser.add_argument("--min-markers", type=int, default=2, help="0 = keep pages without dialect words too")
    parser.add_argument("--sample-rate", type=float, default=0.01,
                        help="keep each good page with this chance, so the sample spans the whole dataset")
    parser.add_argument("--max-read", type=int, default=5_000_000, help="stop after reading this many pages")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from datasets import load_dataset

    stream = load_dataset(args.dataset, args.config or None, split=args.split, streaming=True)
    rng = random.Random(args.seed)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sources_path = out / "SOURCES.tsv"
    # Several sources can share one folder: add to SOURCES.tsv, do not overwrite it.
    rows, seen_text = [], set()
    if sources_path.exists():
        with open(sources_path, encoding="utf-8") as f:
            rows = list(csv.reader(f, delimiter="\t"))[1:]
        for row in rows:
            path = out / row[0]
            if path.exists():
                seen_text.add(hashlib.sha1(path.read_bytes()).hexdigest())
    rows = [r for r in rows if not r[0].startswith(args.prefix + "_")]

    saved = read = 0
    for page in stream:
        read += 1
        if read > args.max_read:
            break
        if rng.random() >= args.sample_rate:  # decide first: cleaning every page is slow
            continue
        text = clean_page(page.get(args.text_field) or "")
        if not keep_page(text, args):
            continue
        digest = hashlib.sha1(text.encode("utf-8")).hexdigest()
        if digest in seen_text:  # the same page crawled twice
            continue
        seen_text.add(digest)
        saved += 1
        name = f"{args.prefix}_{saved:05d}.txt"
        (out / name).write_text(text, encoding="utf-8")
        source = args.dataset + (f"/{args.config}" if args.config else "")
        rows.append([name, source, page.get(args.url_field, ""), args.license])
        if saved % 200 == 0:
            print(f"{saved} pages saved ({read} read)")
        if saved >= args.n:
            break

    with open(sources_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["file", "dataset", "url", "license"])
        writer.writerows(rows)
    print(f"Saved {saved} pages to {out} (read {read}). Sources: {sources_path}")


if __name__ == "__main__":
    main()
