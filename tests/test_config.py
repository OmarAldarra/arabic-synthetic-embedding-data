from pathlib import Path

from arsynth.config import deep_merge, load_config, parse_override

CONFIG = Path(__file__).parent.parent / "configs" / "default.yaml"


def test_deep_merge_keeps_other_keys():
    base = {"a": {"x": 1, "y": 2}, "b": 3}
    assert deep_merge(base, {"a": {"y": 5}}) == {"a": {"x": 1, "y": 5}, "b": 3}


def test_deep_merge_does_not_change_input():
    base = {"a": {"x": 1}}
    deep_merge(base, {"a": {"x": 2}})
    assert base == {"a": {"x": 1}}


def test_parse_override_types():
    assert parse_override("generation.model=gpt-4o") == {"generation": {"model": "gpt-4o"}}
    assert parse_override("negatives.num_negatives=5") == {"negatives": {"num_negatives": 5}}
    assert parse_override("negatives.enabled=false") == {"negatives": {"enabled": False}}


def test_load_default_config_with_override():
    cfg = load_config(CONFIG, overrides=["generation.temperature=0.2"])
    assert cfg["generation"]["temperature"] == 0.2
    assert cfg["generation"]["provider"] == "openai"
    split = cfg["split"]
    assert abs(split["train"] + split["dev"] + split["test"] - 1.0) < 1e-9


def test_extends_changes_only_listed_values(tmp_path):
    (tmp_path / "base.yaml").write_text("a: 1\nb: {x: 1, y: 2}\n", encoding="utf-8")
    (tmp_path / "child.yaml").write_text("extends: base.yaml\nb: {y: 3}\n", encoding="utf-8")
    assert load_config(tmp_path / "child.yaml") == {"a": 1, "b": {"x": 1, "y": 3}}


def test_wikipedia_config_extends_default():
    cfg = load_config(CONFIG.parent / "wikipedia.yaml")
    assert cfg["input_dir"] == "data/wikipedia"
    assert cfg["generation"]["queries_per_chunk"]["paraphrase"] == 1  # inherited
