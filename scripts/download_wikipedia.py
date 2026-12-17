"""Download a random sample of Arabic Wikipedia articles as .txt files.

    pip install -e ".[sample]"
    python scripts/download_wikipedia.py --n 200

Source: the Hugging Face dataset wikimedia/wikipedia (a cleaned Wikipedia dump).
Streaming reads only what it needs, so the full Arabic dump (GBs) is never downloaded.
Wikipedia text is licensed CC BY-SA 4.0: keep SOURCES.tsv with the files.
"""
import argparse
import csv
import re
from pathlib import Path

# Arabic Wikipedia has many short stubs written by bots (villages, species...), list and
# disambiguation pages, and date pages ("10 مارس", "1989") that are lists of unrelated
# events: a query about one line has many correct answers. We skip all of them.
MONTHS = (
    "يناير|فبراير|مارس|أبريل|ابريل|مايو|يونيو|يوليو|أغسطس|اغسطس|سبتمبر|أكتوبر|اكتوبر|نوفمبر|ديسمبر|"
    "كانون الثاني|شباط|آذار|نيسان|أيار|حزيران|تموز|آب|أيلول|تشرين الأول|تشرين الثاني|كانون الأول"
)
SKIP_TITLE = re.compile(
    rf"^(قائمة|قوائم)|توضيح|^\d{{1,2}} ({MONTHS})$|^\d{{1,4}}( قبل الميلاد| ق م)?$|^عقد \d|^القرن "
)


def keep_article(title: str, text: str, min_chars: int, max_chars: int) -> bool:
    return min_chars <= len(text) <= max_chars and not SKIP_TITLE.search(title)


def safe_filename(title: str) -> str:
    """Keep Arabic letters; replace characters that are not allowed in file names."""
    return re.sub(r'[\\/:*?"<>|\s]+', "_", title).strip("_")[:80] or "article"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="data/wikipedia")
    parser.add_argument("--n", type=int, default=200, help="number of articles")
    parser.add_argument("--min-chars", type=int, default=1500)
    parser.add_argument("--max-chars", type=int, default=8000)
    parser.add_argument("--dump", default="20231101.ar", help="dataset config: <date>.<language>")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from datasets import load_dataset

    stream = load_dataset("wikimedia/wikipedia", args.dump, split="train", streaming=True)
    # The dump is ordered by page id; shuffling inside a buffer gives a mix of topics.
    stream = stream.shuffle(seed=args.seed, buffer_size=10_000)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    saved, seen, names = [], 0, set()
    for article in stream:
        seen += 1
        if not keep_article(article["title"], article["text"], args.min_chars, args.max_chars):
            continue
        # The file name becomes the document title, so use the article title alone
        # (add the page id only if two articles share a name). Only names from this run
        # count, so running again with a larger --n rewrites the same files and adds new ones.
        name = f"{safe_filename(article['title'])}.txt"
        if name in names:
            name = f"{safe_filename(article['title'])}_{article['id']}.txt"
        names.add(name)
        (out / name).write_text(article["text"], encoding="utf-8")
        saved.append((name, article["id"], article["title"], article["url"]))
        if len(saved) % 50 == 0:
            print(f"{len(saved)} articles saved ({seen} read)")
        if len(saved) >= args.n:
            break

    with open(out / "SOURCES.tsv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["file", "page_id", "title", "url"])
        writer.writerows(saved)
    print(f"Saved {len(saved)} articles to {out} (read {seen}). License: CC BY-SA 4.0, see SOURCES.tsv")


if __name__ == "__main__":
    main()
