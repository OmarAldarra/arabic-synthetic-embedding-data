"""Human review of a sample: write a spreadsheet to fill in, then score it.

    arsynth review                      # -> review_sample.csv (open it in Excel / Google Sheets)
    arsynth review --score FILE.csv     # pass rates of a filled-in sheet

Config (review: in the YAML, or --set review.key=value):
  sample_size   number of queries, about equal per group; null = every query
  stratify_by   the group, e.g. query_type
  splits        only queries of these splits, e.g. [dev, test]; null = all splits
  file          name of the sheet in output_dir (default review_sample.csv)

Full human review of the evaluation queries:
    arsynth review --set review.splits=[dev,test] --set review.sample_size=null --set review.file=human_review_eval.csv

Rubric: write 1 (yes) or 0 (no) in each column.
  answerable  the passage alone answers the query correctly
  natural     a real user could write it; it makes sense without seeing the passage
  type_ok     it matches its type (keywords are keywords; a paraphrase uses other words)
A query passes when all three are 1.
"""
import csv
import logging
import random
from collections import defaultdict
from pathlib import Path

from arsynth.jsonl import read_jsonl

log = logging.getLogger(__name__)
CRITERIA = ("answerable", "natural", "type_ok")
COLUMNS = ("query_id", "split", "query_type", "query", "passage", *CRITERIA, "notes", "reviewer")


def stratified_sample(queries: list[dict], size: int, key: str, seed: int) -> list[dict]:
    """About the same number of queries from each group (e.g. each query type)."""
    groups = defaultdict(list)
    for q in queries:
        groups[q.get(key)].append(q)
    rng = random.Random(seed)
    per_group = max(1, size // max(1, len(groups)))
    sample = []
    for name in sorted(groups, key=str):
        members = sorted(groups[name], key=lambda q: q["query_id"])
        sample += rng.sample(members, min(per_group, len(members)))
    return sample


def write_sheet(path: Path, rows: list[dict], passages: dict[str, str]) -> None:
    # utf-8-sig adds a BOM, so Excel opens Arabic text correctly.
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for q in rows:
            writer.writerow({"query_id": q["query_id"], "split": q["split"], "query_type": q["query_type"],
                             "query": q["text"], "passage": passages[q["chunk_id"]]})


def score_sheet(path: Path) -> dict:
    """Pass rate per criterion and per query type, counting only fully filled rows."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if all((r.get(c) or "").strip() in ("0", "1") for c in CRITERIA)]
    if not rows:
        return {"reviewed": 0}

    def rate(subset, test):
        return round(sum(test(r) for r in subset) / len(subset), 3)

    def passes(r):
        return all(r[c].strip() == "1" for c in CRITERIA)

    result = {"reviewed": len(rows), "pass_rate": rate(rows, passes)}
    for c in CRITERIA:
        result[c] = rate(rows, lambda r, c=c: r[c].strip() == "1")
    for key, name in (("query_type", "pass_rate_by_type"), ("split", "pass_rate_by_split")):
        groups = sorted({r.get(key) or "" for r in rows})
        result[name] = {g: rate([r for r in rows if (r.get(key) or "") == g], passes) for g in groups}
    reviewers = sorted({(r.get("reviewer") or "").strip() for r in rows} - {""})
    result["reviewers"] = reviewers
    return result


def score_markdown(result: dict) -> str:
    """The score as a short Markdown report (quality.md)."""
    lines = ["# Quality check of a reviewed sample", "", f"Reviewed queries: {result['reviewed']}", ""]
    if not result["reviewed"]:
        return "\n".join(lines) + "No filled-in rows yet.\n"
    lines += ["| Criterion | Pass rate |", "|---|---|"]
    lines += [f"| {c} | {result[c]:.1%} |" for c in CRITERIA]
    lines += [f"| all three | {result['pass_rate']:.1%} |", "", "| Query type | Pass rate (all three) |", "|---|---|"]
    lines += [f"| {t} | {r:.1%} |" for t, r in result["pass_rate_by_type"].items()]
    lines += ["", "| Split | Pass rate (all three) |", "|---|---|"]
    lines += [f"| {t} | {r:.1%} |" for t, r in result["pass_rate_by_split"].items()]
    who = ", ".join(result["reviewers"]) if result["reviewers"] else "not recorded"
    lines += ["", f"Reviewers: {who}."]
    return "\n".join(lines) + "\n"


def select(queries: list[dict], rcfg: dict, seed: int) -> list[dict]:
    """The queries to review: the chosen splits, then a stratified sample or all, in a shuffled order."""
    splits = rcfg.get("splits")
    if splits:
        queries = [q for q in queries if q.get("split") in splits]
    size = rcfg.get("sample_size", 100)
    if size is None:
        chosen = sorted(queries, key=lambda q: q["query_id"])
    else:
        chosen = stratified_sample(queries, size, rcfg.get("stratify_by", "query_type"), seed)
    # Shuffle, so the reviewer does not see all queries of one type or one passage together.
    random.Random(seed).shuffle(chosen)
    return chosen


def run(cfg: dict) -> None:
    """Write the review sheet: the selected kept queries with their passages."""
    out_dir = Path(cfg["output_dir"])
    rcfg = cfg.get("review", {})
    path = out_dir / rcfg.get("file", "review_sample.csv")
    if path.exists():
        raise SystemExit(f"{path} exists (it may hold your answers). Rename or delete it to make a new one.")
    queries = list(read_jsonl(out_dir / "queries.jsonl"))
    passages = {c["chunk_id"]: c["text"] for c in read_jsonl(out_dir / "chunks.jsonl")}
    sample = select(queries, rcfg, cfg.get("seed", 42))
    if not sample:
        raise SystemExit("No query matches review.splits; check the split names (train, dev, test)")
    write_sheet(path, sample, passages)
    log.info("Wrote %d queries to %s. Fill in %s with 1 or 0, then: arsynth review --score %s",
             len(sample), path, ", ".join(CRITERIA), path)


if __name__ == "__main__":
    from arsynth.cli import main

    main(["review"])
