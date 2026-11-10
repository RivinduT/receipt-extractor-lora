"""Turn receipt OCR text into a validated Receipt using any Backend."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from receipt_extractor.backends import Backend
from receipt_extractor.prompts import build_messages
from receipt_extractor.schema import Receipt

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


@dataclass
class ExtractionResult:
    receipt: Receipt | None
    raw_output: str
    valid_json: bool
    first_try_valid: bool
    attempts: int
    latency_s: float
    input_tokens: int
    output_tokens: int


def _clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [_clean(v) for v in value if v is not None]
    if isinstance(value, bool):
        return value
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, int | float):
        return str(value)
    return value


def parse_receipt(text: str) -> Receipt:
    fenced = _FENCE_RE.search(text)
    if fenced:
        text = fenced.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object found in output")
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError as e:
        raise ValueError(f"invalid JSON: {e}") from e
    if not isinstance(data, dict):
        raise ValueError("top-level JSON value must be an object")  # noqa: TRY004
    try:
        return Receipt.model_validate(_clean(data))
    except ValidationError as e:
        raise ValueError(f"schema validation failed: {e}") from e


def extract(ocr_text: str, backend: Backend, max_retries: int = 1) -> ExtractionResult:
    messages = build_messages(ocr_text)
    latency = 0.0
    in_tokens = out_tokens = 0
    first_try_valid = False
    raw = ""
    for attempt in range(1, max_retries + 2):
        gen = backend.generate(messages)
        raw = gen.text
        latency += gen.latency_s
        in_tokens += gen.input_tokens
        out_tokens += gen.output_tokens
        try:
            receipt = parse_receipt(raw)
        except ValueError as e:
            messages = [
                *messages,
                {"role": "assistant", "content": raw},
                {
                    "role": "user",
                    "content": f"That output was not valid: {str(e)[:500]}\n"
                    "Return only the corrected JSON object, no markdown or explanation.",
                },
            ]
            continue
        first_try_valid = attempt == 1
        return ExtractionResult(
            receipt, raw, True, first_try_valid, attempt, latency, in_tokens, out_tokens
        )
    return ExtractionResult(
        None, raw, False, first_try_valid, max_retries + 1, latency, in_tokens, out_tokens
    )
