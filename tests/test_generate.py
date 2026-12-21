import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from arsynth.generate import clean_queries, generate, load_prompts, render
from arsynth.jsonl import read_jsonl
from arsynth.llm import parse_json

PROMPTS_DIR = Path(__file__).parent.parent / "prompts"
CFG = {"model": "fake", "temperature": 0.7, "queries_per_chunk": {"factual_question": 2, "keyword_query": 1}}
CHUNKS = [
    {"chunk_id": "d1-0", "doc_id": "d1", "title": "الرياض", "text": "الرياض عاصمة السعودية."},
    {"chunk_id": "d1-1", "doc_id": "d1", "title": "الرياض", "text": "فهرس المحتويات"},
]


class FakeClient:
    """Stands in for AsyncOpenAI: answers from a fixed function, counts the calls."""

    def __init__(self, answer):
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))
        self.answer = answer
        self.base_url = "fake://server"

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        content = self.answer(kwargs["messages"][1]["content"])
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=SimpleNamespace(total_tokens=100),
        )


def fake_answer(prompt: str) -> str:
    if "فهرس المحتويات" in prompt:
        return '{"queries": []}'
    return json.dumps({"queries": ["ما عاصمة السعودية؟", "ما عاصمة السعودية؟", "عاصمة المملكة"]})


def test_all_prompt_files_exist_and_have_placeholders():
    types = ["factual_question", "keyword_query", "paraphrase", "dialect_question"]
    prompts = load_prompts(PROMPTS_DIR, types)
    for name in types:
        assert all(p in prompts[name] for p in ("{n}", "{title}", "{passage}"))


def test_render_keeps_json_braces():
    out = render('عدد {n}: {passage} ثم {"queries": []}', n=2, passage="نص")
    assert out == 'عدد 2: نص ثم {"queries": []}'


def test_parse_json_tolerates_extra_text():
    assert parse_json('Sure! {"queries": ["س"]} done') == {"queries": ["س"]}


def test_parse_json_ignores_thinking():
    answer = '<think>The format is {"queries": [...]}. Let me write one.</think>\n{"queries": ["س"]}'
    assert parse_json(answer) == {"queries": ["س"]}


def test_clean_queries_dedups_and_limits():
    assert clean_queries(["أ", "أ", " ", "ب", "ج"], 2) == ["أ", "ب"]
    assert clean_queries("not a list", 2) == []


def test_generate_writes_records_and_resumes(tmp_path):
    prompts = load_prompts(PROMPTS_DIR, CFG["queries_per_chunk"])
    out = tmp_path / "queries_raw.jsonl"

    client = FakeClient(fake_answer)
    stats = asyncio.run(generate(CHUNKS, CFG, prompts, client, out))
    assert len(client.calls) == 4  # 2 chunks x 2 query types
    assert stats["empty"] == 2  # the table-of-contents chunk
    records = list(read_jsonl(out))
    real = [r for r in records if r["text"]]
    assert {r["query_id"] for r in real} == {
        "d1-0-factual_question-0",  # duplicate answer removed, so only 2 factual
        "d1-0-factual_question-1",
        "d1-0-keyword_query-0",
    }
    assert {r["query_type"] for r in real} == {"factual_question", "keyword_query"}

    # A second run finds every task done and sends nothing.
    client2 = FakeClient(fake_answer)
    asyncio.run(generate(CHUNKS, CFG, prompts, client2, out))
    assert client2.calls == []


class AuthError(Exception):
    status_code = 401


def test_generate_stops_on_wrong_api_key(tmp_path):
    def refuse(prompt):
        raise AuthError("Incorrect API key provided")

    prompts = load_prompts(PROMPTS_DIR, CFG["queries_per_chunk"])
    with pytest.raises(AuthError):
        asyncio.run(generate(CHUNKS, CFG, prompts, FakeClient(refuse), tmp_path / "q.jsonl"))


def test_rate_limiter_spaces_requests():
    from arsynth.llm import RateLimiter

    async def three_requests():
        limiter = RateLimiter(per_minute=600)  # one request every 0.1 s
        loop = asyncio.get_running_loop()
        start = loop.time()
        await asyncio.gather(*(limiter.wait() for _ in range(3)))
        return loop.time() - start

    assert asyncio.run(three_requests()) >= 0.19
    asyncio.run(RateLimiter(None).wait())  # no limit: returns at once


def test_prompt_values_fill_placeholders(tmp_path):
    prompts = load_prompts(PROMPTS_DIR / "dialect", ["factual_question"])
    cfg = {**CFG, "queries_per_chunk": {"factual_question": 1},
           "prompt_values": {"dialect": "النجدية", "dialect_words": "وش، ليه"}}
    client = FakeClient(lambda prompt: '{"queries": ["وش عاصمة السعودية؟"]}')
    asyncio.run(generate(CHUNKS[:1], cfg, prompts, client, tmp_path / "q.jsonl"))
    system, user = (m["content"] for m in client.calls[0]["messages"])
    assert "النجدية" in system and "{dialect}" not in system
    assert "النجدية" in user and "وش، ليه" in user and "{" + "dialect_words}" not in user
