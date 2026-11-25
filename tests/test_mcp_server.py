from __future__ import annotations

import asyncio
import json

import pytest

from receipt_extractor import mcp_server
from receipt_extractor.backends import GenerationResult

RECEIPT = {"items": [{"name": "NASI GORENG", "price": "45,500"}], "total": "45,500"}


class FakeBackend:
    name = "fake"

    def __init__(self, text: str) -> None:
        self.text = text

    def generate(self, messages: list[dict[str, str]], max_tokens: int = 1024) -> GenerationResult:
        return GenerationResult(self.text, input_tokens=10, output_tokens=5, latency_s=0.1)


def test_extract_receipt_valid(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mcp_server, "_backend", lambda: FakeBackend(json.dumps(RECEIPT)))
    out = mcp_server.extract_receipt("NASI GORENG 45,500\nTOTAL 45,500")
    assert out == {"receipt": RECEIPT, "valid_json": True, "latency_ms": 100}


def test_extract_receipt_invalid(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mcp_server, "_backend", lambda: FakeBackend("not json"))
    out = mcp_server.extract_receipt("TOTAL 45,500")
    assert out["receipt"] is None
    assert out["valid_json"] is False
    assert out["raw_output"] == "not json"


def test_extract_receipt_rejects_empty() -> None:
    with pytest.raises(ValueError):
        mcp_server.extract_receipt("  ")


def test_tool_registered(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mcp_server, "_backend", lambda: FakeBackend(json.dumps(RECEIPT)))
    tools = asyncio.run(mcp_server.mcp.list_tools())
    tool = next(t for t in tools if t.name == "extract_receipt")
    assert "ocr_text" in tool.input_schema["properties"]
    result = asyncio.run(mcp_server.mcp.call_tool("extract_receipt", {"ocr_text": "TOTAL 45,500"}))
    assert result.structured_content["receipt"] == RECEIPT
