"""Text-generation backends: local MLX, hosted Gemini, OpenAI-compatible servers (llama.cpp)
and (lazily) transformers."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, Protocol

DEFAULT_MLX_MODEL = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_SERVER_MODEL = "receipt-extractor"
DEFAULT_LLM_BASE_URL = "http://localhost:8080/v1"


@dataclass
class GenerationResult:
    text: str
    input_tokens: int
    output_tokens: int
    latency_s: float


class Backend(Protocol):
    name: str

    def generate(
        self, messages: list[dict[str, str]], max_tokens: int = 1024
    ) -> GenerationResult: ...


class MLXBackend:
    def __init__(self, model: str = DEFAULT_MLX_MODEL, adapter_path: str | None = None) -> None:
        self.model_id = model
        self.adapter_path = adapter_path
        self.name = f"mlx:{model}" + (f"+{adapter_path}" if adapter_path else "")
        self._model: Any = None
        self._tokenizer: Any = None

    def _load(self) -> None:
        if self._model is None:
            from mlx_lm import load

            self._model, self._tokenizer = load(self.model_id, adapter_path=self.adapter_path)

    def generate(self, messages: list[dict[str, str]], max_tokens: int = 1024) -> GenerationResult:
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler

        self._load()
        prompt = self._tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        prompt_ids = self._tokenizer.encode(prompt, add_special_tokens=False)
        sampler = make_sampler(temp=0.0)
        start = time.perf_counter()
        parts: list[str] = []
        output_tokens = 0
        for resp in stream_generate(
            self._model, self._tokenizer, prompt_ids, max_tokens=max_tokens, sampler=sampler
        ):
            parts.append(resp.text)
            output_tokens = resp.generation_tokens
        return GenerationResult(
            text="".join(parts),
            input_tokens=len(prompt_ids),
            output_tokens=output_tokens,
            latency_s=time.perf_counter() - start,
        )


class GeminiBackend:
    retry_codes = (429, 500, 503)

    def __init__(
        self,
        model: str | None = None,
        max_retries: int = 6,
        min_interval_s: float | None = None,
        client: Any = None,
    ) -> None:
        from dotenv import load_dotenv

        load_dotenv()
        self.model_id = model or os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)
        self.name = f"gemini:{self.model_id}"
        self.max_retries = max_retries
        self.min_interval_s = (
            float(os.environ.get("GEMINI_MIN_INTERVAL_S", "6"))
            if min_interval_s is None
            else min_interval_s
        )
        self._client = client
        self._last_call = 0.0

    @property
    def client(self) -> Any:
        if self._client is None:
            from google import genai
            from google.genai import types

            api_key = os.environ.get("GEMINI_API_KEY")
            if not api_key:
                raise RuntimeError("GEMINI_API_KEY is not set (env or .env)")
            self._client = genai.Client(
                api_key=api_key, http_options=types.HttpOptions(timeout=60_000)
            )
        return self._client

    def _throttle(self) -> None:
        wait = self.min_interval_s - (time.monotonic() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.monotonic()

    def generate(self, messages: list[dict[str, str]], max_tokens: int = 1024) -> GenerationResult:
        from google.genai import errors, types

        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        contents = [
            types.Content(
                role="model" if m["role"] == "assistant" else "user",
                parts=[types.Part(text=m["content"])],
            )
            for m in messages
            if m["role"] != "system"
        ]
        config = types.GenerateContentConfig(
            system_instruction=system or None,
            temperature=0.0,
            response_mime_type="application/json",
            max_output_tokens=max_tokens,
        )
        delay = 10.0
        for attempt in range(self.max_retries + 1):
            self._throttle()
            start = time.perf_counter()
            try:
                resp = self.client.models.generate_content(
                    model=self.model_id, contents=contents, config=config
                )
            except errors.APIError as e:
                if e.code not in self.retry_codes or attempt == self.max_retries:
                    raise
                time.sleep(delay)
                delay = min(delay * 2, 120.0)
                continue
            latency = time.perf_counter() - start
            usage = resp.usage_metadata
            # Thinking tokens are billed as output tokens.
            out_tokens = (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)
            return GenerationResult(
                text=resp.text or "",
                input_tokens=usage.prompt_token_count or 0,
                output_tokens=out_tokens,
                latency_s=latency,
            )
        raise RuntimeError("unreachable")


class OpenAICompatBackend:
    """Any OpenAI-compatible chat endpoint, e.g. llama.cpp's `llama-server` serving the GGUF."""

    def __init__(
        self,
        model: str = DEFAULT_SERVER_MODEL,
        base_url: str | None = None,
        timeout_s: float = 300.0,
    ) -> None:
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL", DEFAULT_LLM_BASE_URL)).rstrip(
            "/"
        )
        self.model_id = model
        self.timeout_s = timeout_s
        self.name = f"openai:{model}@{self.base_url}"

    def generate(self, messages: list[dict[str, str]], max_tokens: int = 1024) -> GenerationResult:
        import httpx

        payload = {
            "model": self.model_id,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        }
        start = time.perf_counter()
        resp = httpx.post(f"{self.base_url}/chat/completions", json=payload, timeout=self.timeout_s)
        resp.raise_for_status()
        data = resp.json()
        usage = data.get("usage") or {}
        return GenerationResult(
            text=data["choices"][0]["message"].get("content") or "",
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
            latency_s=time.perf_counter() - start,
        )


def get_backend(kind: str, **kwargs: Any) -> Backend:
    kwargs = {k: v for k, v in kwargs.items() if v is not None}
    if kind == "mlx":
        return MLXBackend(**kwargs)
    if kind == "gemini":
        return GeminiBackend(**kwargs)
    if kind == "openai":
        return OpenAICompatBackend(**kwargs)
    if kind == "transformers":
        from receipt_extractor.backends_transformers import TransformersBackend

        return TransformersBackend(**kwargs)
    raise ValueError(f"unknown backend kind: {kind!r}")
