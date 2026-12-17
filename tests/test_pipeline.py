"""End to end: a folder of text files -> export/, with a fake LLM and no embedding model."""
import itertools
import json
from pathlib import Path

import arsynth.llm
from arsynth.cli import main
from tests.test_generate import FakeClient

ROOT = Path(__file__).parent.parent
TOPICS = ["الرياض", "جدة", "الدمام", "أبها", "تبوك", "حائل"]


def test_full_pipeline(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    raw.mkdir()
    for topic in TOPICS:
        sentences = [f"تقع مدينة {topic} في المملكة العربية السعودية وهي مدينة مهمة رقم {i}." for i in range(30)]
        (raw / f"{topic}.txt").write_text(" ".join(sentences), encoding="utf-8")

    counter = itertools.count()

    def answer(prompt):
        return json.dumps({"queries": [f"ما المعلومة رقم {next(counter)} عن هذه المدينة السعودية؟"]})

    monkeypatch.setattr(arsynth.llm, "make_client", lambda cfg: FakeClient(answer))
    monkeypatch.chdir(ROOT)  # configs/ and prompts/ are found relative to the repository
    out = tmp_path / "out"
    main([
        "run",
        "--set", f"input_dir={raw}",
        "--set", f"output_dir={out}",
        "--set", "chunking.tokenizer=words",
        "--set", "chunking.max_tokens=60",
        "--set", "chunking.min_chars=50",
        "--set", "cleaning.min_chars=50",
        "--set", "filtering.roundtrip.enabled=false",
        "--set", "filtering.dedup_threshold=null",
        "--set", "negatives.enabled=false",
    ])

    stats = json.loads((out / "export" / "export_stats.json").read_text(encoding="utf-8"))
    assert stats["documents_by_split"] == {"train": 4, "dev": 1, "test": 1}
    assert stats["train/pairs.jsonl"] > 0 and stats["beir/queries.jsonl"] > 0
    assert (out / "config_used.yaml").exists()
    qrels = (out / "export" / "beir" / "qrels" / "test.tsv").read_text(encoding="utf-8").splitlines()
    assert qrels[0] == "query-id\tcorpus-id\tscore" and len(qrels) > 1
