import asyncio
import json
from pathlib import Path

from arsynth.dialect import classify, parse_label, passes
from scripts.download_dialect import marker_count
from tests.test_generate import FakeClient

PROMPT = (Path(__file__).parent.parent / "prompts" / "dialect" / "classify.txt").read_text(encoding="utf-8")
GEN = {"model": "fake", "temperature": None, "max_concurrency": 2}


def test_parse_label():
    assert parse_label({"dialect": "Najdi", "dialect_share": "80", "content": "ok"}) == {
        "dialect": "najdi", "dialect_share": 80.0, "content": "ok",
    }
    assert parse_label({"dialect": "najdi", "dialect_share": 180, "content": "ok"}) is None
    assert parse_label({"dialect": "kuwaiti", "dialect_share": 80, "content": "ok"}) is None
    assert parse_label({"dialect": "najdi", "content": "ok"}) is None


def test_passes():
    cfg = {"keep": "hijazi", "min_dialect_share": 50, "contents": ["ok"]}
    assert passes({"dialect": "hijazi", "dialect_share": 70, "content": "ok"}, cfg)
    assert not passes({"dialect": "najdi", "dialect_share": 70, "content": "ok"}, cfg)
    assert not passes({"dialect": "hijazi", "dialect_share": 30, "content": "ok"}, cfg)
    assert not passes({"dialect": "hijazi", "dialect_share": 90, "content": "poetry"}, cfg)


def answer(prompt: str) -> str:
    passage = prompt.split('"""')[1]  # the prompt itself lists dialect words
    if "دحين" in passage:
        return '{"dialect": "hijazi", "dialect_share": 90, "content": "ok"}'
    if "وشلون" in passage:
        return '{"dialect": "najdi", "dialect_share": 85, "content": "ok"}'
    return '{"dialect": "msa", "dialect_share": 0, "content": "ok"}'


def test_classify_uses_cache(tmp_path):
    docs = [("a.txt", "دحين رحت السوق"), ("b.txt", "وشلون الحال"), ("c.txt", "ذهبت إلى السوق")]
    cache = tmp_path / "cache.jsonl"
    client = FakeClient(answer)
    labels = asyncio.run(classify(docs, PROMPT, "system", GEN, client, cache, 3000))
    assert [labels[n]["dialect"] for n, _ in docs] == ["hijazi", "najdi", "msa"]
    assert len(client.calls) == 3

    # Same texts under other names: answered from the cache, no new request.
    again = asyncio.run(classify([("x.txt", "وشلون الحال")], PROMPT, "system", GEN, client, cache, 3000))
    assert again["x.txt"]["dialect"] == "najdi"
    assert len(client.calls) == 3
    assert len(cache.read_text(encoding="utf-8").splitlines()) == 3
    assert json.loads(cache.read_text(encoding="utf-8").splitlines()[0])["label"]


def test_marker_count():
    assert marker_count("وشلون الحال؟ ابي اروح الحين") == 3
    assert marker_count("كذا يوم بعد") == 0  # MSA words alone do not count
    assert marker_count("ذهب الطالب إلى المدرسة") == 0


def test_clean_page_drops_forum_furniture():
    from scripts.download_dialect import clean_page

    page = "|21-02-2011, 08:27 PM||\nإدارة الشلة\nرد: روايه سعوديه حلوه مره\nاغلب الاوقات احس بالضياع والشرود الذهني"
    assert clean_page(page) == "اغلب الاوقات احس بالضياع والشرود الذهني"


def test_run_stops_when_pages_have_no_label(tmp_path, monkeypatch):
    import pytest

    from arsynth import dialect, llm

    candidates = tmp_path / "candidates"
    candidates.mkdir()
    (candidates / "a.txt").write_text("وشلون الحال", encoding="utf-8")
    (candidates / "b.txt").write_text("دحين رحت السوق", encoding="utf-8")

    def failing(prompt):
        raise RuntimeError("502")

    monkeypatch.setattr(llm, "make_client", lambda cfg: FakeClient(failing))
    cfg = {
        "input_dir": str(tmp_path / "najdi"),
        "generation": {**GEN, "prompts_dir": str(Path(__file__).parent.parent / "prompts" / "dialect")},
        "dialect_filter": {"enabled": True, "candidates_dir": str(candidates),
                           "cache": str(tmp_path / "cache.jsonl"), "keep": "najdi"},
    }
    with pytest.raises(SystemExit, match="2 of 2 pages have no dialect label"):
        dialect.run(cfg)
    assert not (tmp_path / "najdi").exists()
