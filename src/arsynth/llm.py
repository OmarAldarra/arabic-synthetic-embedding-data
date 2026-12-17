"""A thin wrapper around any OpenAI-compatible chat API (OpenAI, vLLM, Ollama...)."""
import json
import re

JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)
# Reasoning models (Qwen3, DeepSeek-R1...) may write their thinking before the answer.
THINKING = re.compile(r"<think>.*?</think>", re.DOTALL)


def make_client(cfg: dict):
    """Create an async client.

    The key is read from OPENAI_API_KEY and, when base_url is null in the config,
    the server address from OPENAI_BASE_URL (both in .env).
    """
    from openai import AsyncOpenAI

    return AsyncOpenAI(
        base_url=cfg.get("base_url"),
        max_retries=cfg.get("max_retries", 5),  # retries rate limits and server errors
        timeout=cfg.get("timeout", 60),
    )


def parse_json(text: str) -> dict:
    """Parse the model's answer; tolerate thinking and extra text around the JSON object."""
    text = THINKING.sub("", text or "").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = JSON_OBJECT.search(text)
        if match:
            return json.loads(match.group(0))
        raise


async def chat_json(client, cfg: dict, system: str, user: str) -> tuple[dict, int]:
    """Send one request and return (parsed JSON, total tokens used)."""
    kwargs = {
        "model": cfg["model"],
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    }
    if cfg.get("temperature") is not None:  # some models do not accept a temperature
        kwargs["temperature"] = cfg["temperature"]
    if cfg.get("json_mode", True):
        kwargs["response_format"] = {"type": "json_object"}
    if cfg.get("extra_body"):  # server-specific options, e.g. turning off Qwen3 thinking
        kwargs["extra_body"] = cfg["extra_body"]
    response = await client.chat.completions.create(**kwargs)
    tokens = response.usage.total_tokens if response.usage else 0
    return parse_json(response.choices[0].message.content), tokens
