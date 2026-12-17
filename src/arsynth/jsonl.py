"""Read and write JSON Lines files: one JSON object per line."""
import json
from collections.abc import Iterable, Iterator
from pathlib import Path


def write_jsonl(path: str | Path, records: Iterable[dict]) -> int:
    """Write records to path (creating folders as needed). Returns how many were written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            # ensure_ascii=False keeps Arabic readable in the file instead of \u0627...
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def read_jsonl(path: str | Path) -> Iterator[dict]:
    """Yield one record per non-empty line."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)
