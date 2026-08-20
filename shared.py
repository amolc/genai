"""
shared.py — OpenRouter API client shared across modules

Loads OPENAPI_KEY from .env and provides:
- chat(...)  — single-turn or streaming chat completion
- embed(...) — generate text embeddings
- configure_model(...) — select model per module
"""

import os
import json
import time
from typing import Any

_api_key: str | None = None
_client: Any = None


def load_api_key() -> str:
    global _api_key
    if _api_key:
        return _api_key
    # Try from environment
    env_path = os.path.join(os.path.dirname(__file__), ".env")
    if os.path.exists(env_path):
        with open(env_path) as f:
            for line in f:
                line = line.strip()
                if line.startswith("OPENAPI_KEY="):
                    _api_key = line.split("=", 1)[1].strip().strip('"').strip("'")
                    break
    if not _api_key:
        _api_key = os.environ.get("OPENAPI_KEY", "")
    return _api_key or ""


def get_client():
    global _client
    if _client:
        return _client
    api_key = load_api_key()
    if not api_key:
        raise ValueError(
            "OPENAPI_KEY not found in .env or environment. "
            "See https://openrouter.ai/keys to get one."
        )
    try:
        from openai import OpenAI
        _client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=api_key,
            default_headers={"HTTP-Referer": "https://github.com/genai-course"},
        )
    except ImportError:
        raise ImportError(
            "Install openai: pip install openai\n"
            "Then restart the kernel and re-run this cell."
        )
    return _client


def chat(
    messages: list[dict],
    model: str = "openai/gpt-4o-mini",
    temperature: float = 0.7,
    max_tokens: int = 500,
    stream: bool = False,
) -> str:
    client = get_client()
    kwargs = dict(model=model, messages=messages, temperature=temperature, max_tokens=max_tokens)

    if stream:
        chunks: list[str] = []
        response = client.chat.completions.create(**kwargs, stream=True)
        for chunk in response:
            if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                chunks.append(chunk.choices[0].delta.content)
        return "".join(chunks)
    else:
        response = client.chat.completions.create(**kwargs, stream=False)
        return response.choices[0].message.content or ""


def embed(texts: list[str], model: str = "text-embedding-3-small") -> list[list[float]]:
    client = get_client()
    response = client.embeddings.create(model=model, input=texts)
    embeddings = [r.embedding for r in response.data]
    return embeddings


def list_models() -> list[dict]:
    """List available models (for discovery)."""
    client = get_client()
    response = client.models.list()
    return [{"id": m.id, "owned_by": m.owned_by} for m in response.data]


def requires_api(fn):
    """Decorator that marks a function as requiring a real API key."""
    fn._requires_api = True
    return fn