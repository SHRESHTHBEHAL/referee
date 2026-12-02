"""LLM interface: a deterministic mock for tests and a Gemini client for live runs."""
from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Protocol

from referee.types import Usage

RETRYABLE_CODES = {408, 429, 500, 502, 503, 504}


@dataclass
class LLMResponse:
    text: str
    usage: Usage


class LLM(Protocol):
    name: str

    def complete(self, system: str, messages: list[dict], *, json_mode: bool = False) -> LLMResponse: ...


class MockLLM:
    """Replays canned responses in order, or calls `responses(system, messages)` each turn."""

    name = "mock"

    def __init__(self, responses: list[str] | Callable[[str, list[dict]], str]):
        self._responses = responses if callable(responses) else list(responses)
        self._i = 0
        self.calls: list[dict] = []

    def complete(self, system: str, messages: list[dict], *, json_mode: bool = False) -> LLMResponse:
        self.calls.append({"system": system, "messages": [dict(m) for m in messages], "json_mode": json_mode})
        if callable(self._responses):
            text = self._responses(system, messages)
        else:
            if self._i >= len(self._responses):
                raise RuntimeError("MockLLM ran out of responses")
            text = self._responses[self._i]
            self._i += 1
        n_in = (len(system) + sum(len(m["content"]) for m in messages)) // 4
        return LLMResponse(text=text, usage=Usage(input_tokens=n_in, output_tokens=len(text) // 4, calls=1))


def _error_code(exc: BaseException) -> int | None:
    for attr in ("code", "status_code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    return None


class GeminiLLM:
    """Gemini via the google-genai SDK. Prices are USD per 1M tokens."""

    def __init__(
        self,
        model: str,
        *,
        max_retries: int = 5,
        price_in: float,
        price_out: float,
        api_key: str | None = None,
        client: Any = None,
        sleep: Callable[[float], None] = time.sleep,
        base_delay_s: float = 2.0,
        max_delay_s: float = 60.0,
    ):
        self.model = model
        self.name = f"gemini:{model}"
        self.max_retries = max_retries
        self.price_in = price_in
        self.price_out = price_out
        self._sleep = sleep
        self._base_delay_s = base_delay_s
        self._max_delay_s = max_delay_s
        if client is None:
            from google import genai

            client = genai.Client(api_key=api_key)
        self._client = client

    def complete(self, system: str, messages: list[dict], *, json_mode: bool = False) -> LLMResponse:
        from google.genai import types as gtypes

        contents = [
            {"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
            for m in messages
        ]
        config = gtypes.GenerateContentConfig(
            system_instruction=system or None,
            response_mime_type="application/json" if json_mode else None,
        )
        start = time.monotonic()
        attempt = 0
        while True:
            try:
                resp = self._client.models.generate_content(model=self.model, contents=contents, config=config)
                break
            except Exception as exc:  # noqa: BLE001 - classify by status code
                if _error_code(exc) not in RETRYABLE_CODES or attempt >= self.max_retries:
                    raise
                self._sleep(min(self._max_delay_s, self._base_delay_s * (2**attempt)))
                attempt += 1
        latency = time.monotonic() - start

        meta = getattr(resp, "usage_metadata", None)
        n_in = (getattr(meta, "prompt_token_count", None) or 0) if meta else 0
        n_out = 0
        if meta:
            n_out = (getattr(meta, "candidates_token_count", None) or 0) + (
                getattr(meta, "thoughts_token_count", None) or 0
            )
        cost = n_in / 1e6 * self.price_in + n_out / 1e6 * self.price_out
        text = getattr(resp, "text", None) or ""
        return LLMResponse(
            text=text,
            usage=Usage(input_tokens=n_in, output_tokens=n_out, cost_usd=cost, latency_s=latency, calls=1),
        )


def load_llm(spec: str, *, price_in: float = 0.0, price_out: float = 0.0) -> LLM:
    """`"mock"` or `"gemini:<model-id>"`. Reads GEMINI_API_KEY from the environment or `.env`."""
    if spec == "mock":
        return MockLLM(lambda system, messages: '{"action": "finish", "findings": []}')
    if spec.startswith("gemini:"):
        model = spec.split(":", 1)[1]
        if not model:
            raise ValueError("gemini spec needs a model id: gemini:<model-id>")
        from dotenv import load_dotenv

        load_dotenv()
        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set (environment or .env)")
        return GeminiLLM(model, price_in=price_in, price_out=price_out, api_key=key)
    raise ValueError(f"unknown LLM spec: {spec!r}")


_FENCE = re.compile(r"```[a-zA-Z0-9_-]*\s*(.*?)\s*```", re.DOTALL)


def parse_json(text: str) -> dict | list:
    """Strip code fences and return the outermost JSON object or array in `text`."""
    m = _FENCE.search(text or "")
    body = m.group(1) if m else (text or "")
    body = body.strip()
    try:
        val = json.loads(body)
        if isinstance(val, (dict, list)):
            return val
    except ValueError:
        pass
    decoder = json.JSONDecoder()
    for i, ch in enumerate(body):
        if ch in "{[":
            try:
                val, _ = decoder.raw_decode(body, i)
            except ValueError:
                continue
            if isinstance(val, (dict, list)):
                return val
    raise ValueError("no JSON object or array found in model output")
