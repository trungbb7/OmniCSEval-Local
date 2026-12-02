"""Shared async Local LLM client (OpenAI-compatible: Ollama, vLLM, llama-server, LM Studio)."""

from __future__ import annotations

import asyncio
import json
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Type

from openai import AsyncOpenAI
from pydantic import BaseModel, ValidationError

_FENCE_RE = re.compile(r"^\s*```[a-zA-Z0-9_-]*\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL)


def load_dotenv(env_path: Path | None = None) -> None:
    """Load simple KEY=VALUE pairs from .env if present (without extra dependencies)."""
    if env_path is None:
        env_path = Path(__file__).resolve().parents[1] / ".env"
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        os.environ.setdefault(key, val)


@dataclass
class LLMConfig:
    base_url: str
    api_key: str
    model: str
    concurrency: int = 4
    max_tokens: int = 4096
    temperature: float = 0.0
    timeout: float = 300.0
    retries: int = 2
    use_json_mode: bool = True

    @classmethod
    def from_env(
        cls,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        concurrency: int | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> "LLMConfig":
        load_dotenv()
        return cls(
            base_url=base_url or os.getenv("LLM_BASE_URL", "http://localhost:8080/v1"),
            api_key=api_key or os.getenv("LLM_API_KEY", "local-no-key-needed"),
            model=model or os.getenv("LLM_MODEL", "local-model"),
            concurrency=concurrency or int(os.getenv("LLM_CONCURRENCY", "4")),
            max_tokens=max_tokens or int(os.getenv("LLM_MAX_TOKENS", "4096")),
            temperature=(
                temperature
                if temperature is not None
                else float(os.getenv("LLM_TEMPERATURE", "0.0"))
            ),
            timeout=float(os.getenv("LLM_TIMEOUT", "300")),
            retries=int(os.getenv("LLM_RETRIES", "2")),
        )


def _extract_json_values(text: str) -> list[Any]:
    """Decode every top-level JSON value ({...} or [...]) found in text, in order."""
    decoder = json.JSONDecoder()
    values: list[Any] = []
    pos = 0
    while True:
        starts = [p for p in (text.find("{", pos), text.find("[", pos)) if p != -1]
        if not starts:
            break
        start = min(starts)
        try:
            value, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            pos = start + 1
            continue
        values.append(value)
        pos = end
    return values


def parse_json_output(
    text: str,
    output_model: Type[BaseModel],
    list_wrapper_key: str | None = None,
) -> BaseModel:
    """Validate model output as JSON, tolerating markdown fences, surrounding prose,
    a bare list, or concatenated objects."""
    cleaned = text.strip()
    m = _FENCE_RE.match(cleaned)
    if m:
        cleaned = m.group(1).strip()

    try:
        return output_model.model_validate_json(cleaned)
    except ValidationError:
        pass

    values = _extract_json_values(cleaned)
    if not values:
        raise ValueError(f"No JSON found in model output: {cleaned[:200]!r}")

    first = values[0]
    if isinstance(first, dict):
        if list_wrapper_key is None or list_wrapper_key in first:
            return output_model.model_validate(first)

    if list_wrapper_key:
        items: list[Any] = []
        for v in values:
            if isinstance(v, list):
                items.extend(v)
            elif isinstance(v, dict):
                items.append(v)
        return output_model.model_validate({list_wrapper_key: items})

    raise ValueError(f"Could not parse {output_model.__name__} from output: {cleaned[:200]!r}")


class LocalLLMClient:
    """Async OpenAI-compatible client for local LLM servers."""

    def __init__(self, config: LLMConfig):
        self.config = config
        self.client = AsyncOpenAI(
            base_url=config.base_url,
            api_key=config.api_key,
            timeout=config.timeout,
        )

    async def chat(
        self,
        messages: list[dict[str, str]],
        output_model: Type[BaseModel] | None = None,
        list_wrapper_key: str | None = None,
    ) -> tuple[Any, str]:
        """Send a chat completion request with retries. Returns (parsed_or_text, raw_text)."""
        last_err: Exception | None = None
        use_json_mode = self.config.use_json_mode and output_model is not None

        for attempt in range(self.config.retries + 1):
            try:
                kwargs: dict[str, Any] = {
                    "model": self.config.model,
                    "messages": messages,
                    "max_tokens": self.config.max_tokens,
                    "temperature": self.config.temperature,
                }
                if use_json_mode:
                    kwargs["response_format"] = {"type": "json_object"}

                try:
                    resp = await self.client.chat.completions.create(**kwargs)
                except Exception as exc:
                    # Some local servers reject response_format; fall back cleanly.
                    if use_json_mode and "response_format" in str(exc).lower():
                        use_json_mode = False
                        kwargs.pop("response_format", None)
                        resp = await self.client.chat.completions.create(**kwargs)
                    else:
                        raise

                raw_text = resp.choices[0].message.content or ""
                if output_model is not None:
                    parsed = parse_json_output(
                        raw_text, output_model, list_wrapper_key=list_wrapper_key
                    )
                    return parsed, raw_text
                return raw_text, raw_text
            except Exception as exc:
                last_err = exc
                if attempt < self.config.retries:
                    await asyncio.sleep(1.5 * (attempt + 1))

        assert last_err is not None
        raise last_err

    async def ask(
        self,
        prompt: str,
        system: str = "You are a helpful assistant.",
        output_model: Type[BaseModel] | None = None,
        list_wrapper_key: str | None = None,
    ) -> Any:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]
        parsed, _ = await self.chat(
            messages, output_model=output_model, list_wrapper_key=list_wrapper_key
        )
        return parsed

    async def ask_many(
        self,
        prompts: list[str],
        system: str = "You are a helpful assistant.",
        output_model: Type[BaseModel] | None = None,
        list_wrapper_key: str | None = None,
    ) -> list[Any]:
        sem = asyncio.Semaphore(self.config.concurrency)

        async def one(p: str) -> Any:
            async with sem:
                return await self.ask(
                    p,
                    system=system,
                    output_model=output_model,
                    list_wrapper_key=list_wrapper_key,
                )

        return await asyncio.gather(*(one(p) for p in prompts), return_exceptions=True)


def log_error(path: Path, lock: threading.Lock, sample_id: str | int, reason: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with lock:
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"sample": sample_id, "error": reason}, ensure_ascii=False) + "\n")
