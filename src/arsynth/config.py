"""Load the pipeline settings from a YAML file."""
from pathlib import Path

import yaml
from dotenv import load_dotenv


def deep_merge(base: dict, override: dict) -> dict:
    """Return a copy of base with override applied on top, key by key, at every level."""
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def parse_override(text: str) -> dict:
    """Turn "generation.model=gpt-4o" into {"generation": {"model": "gpt-4o"}}."""
    if "=" not in text:
        raise ValueError(f"Override must look like key.sub=value, got: {text!r}")
    dotted_key, raw_value = text.split("=", 1)
    value = yaml.safe_load(raw_value)  # "3" -> 3, "true" -> True, "abc" -> "abc"
    keys = dotted_key.strip().split(".")
    nested: dict = {keys[-1]: value}
    for key in reversed(keys[:-1]):
        nested = {key: nested}
    return nested


def read_yaml(path: str | Path) -> dict:
    """Read a YAML file. "extends: other.yaml" starts from that file and changes only what is listed."""
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    parent = cfg.pop("extends", None)
    if parent:
        cfg = deep_merge(read_yaml(path.parent / parent), cfg)
    return cfg


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    """Read the YAML file, apply command-line overrides, and load secrets from .env."""
    load_dotenv()  # puts OPENAI_API_KEY from .env into the environment
    cfg = read_yaml(path)
    for text in overrides or []:
        cfg = deep_merge(cfg, parse_override(text))
    return cfg


def resolve_device(name: str = "auto") -> str:
    """Turn "auto" into the best device on this machine: cuda, then mps, then cpu."""
    if name != "auto":
        return name
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
