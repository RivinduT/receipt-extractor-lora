from __future__ import annotations

import json
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from receipt_extractor.api import app, get_backend_dep
from receipt_extractor.backends import GenerationResult
from receipt_extractor.config import Settings, get_settings

RECEIPT_JSON = json.dumps(
    {"items": [{"name": "ICED LATTE", "quantity": "1", "price": "32,000"}], "total": "32,000"}
)


class FakeBackend:
    name = "fake-model"

    def __init__(self, text: str) -> None:
        self.text = text
        self.calls = 0

    def generate(self, messages: list[dict[str, str]], max_tokens: int = 1024) -> GenerationResult:
        self.calls += 1
        return GenerationResult(self.text, input_tokens=50, output_tokens=20, latency_s=0.25)


@pytest.fixture
def client() -> Iterator[TestClient]:
    app.dependency_overrides[get_settings] = lambda: Settings("fake", "fake-model", None, 1)
    yield TestClient(app)
    app.dependency_overrides.clear()


def use_backend(backend: FakeBackend) -> FakeBackend:
    app.dependency_overrides[get_backend_dep] = lambda: backend
    return backend


def test_health(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "backend": "fake", "model": "fake-model"}


def test_extract_success(client: TestClient) -> None:
    use_backend(FakeBackend(RECEIPT_JSON))
    resp = client.post("/extract", json={"text": "ICED LATTE 1 32,000\nTOTAL 32,000"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["receipt"] == json.loads(RECEIPT_JSON)
    assert body["valid_json"] is True
    assert body["attempts"] == 1
    assert body["latency_ms"] == 250
    assert body["model"] == "fake-model"


@pytest.mark.parametrize(
    "payload",
    [{}, {"text": ""}, {"text": "   \n"}, {"text": 123}, {"text": "x" * 20_001}],
)
def test_extract_invalid_input(client: TestClient, payload: dict) -> None:
    backend = use_backend(FakeBackend(RECEIPT_JSON))
    resp = client.post("/extract", json=payload)
    assert resp.status_code == 422
    assert backend.calls == 0


def test_extract_invalid_model_output(client: TestClient) -> None:
    backend = use_backend(FakeBackend("sorry, I cannot help with that"))
    resp = client.post("/extract", json={"text": "TOTAL 32,000"})
    assert resp.status_code == 502
    detail = resp.json()["detail"]
    assert detail["raw_output"] == "sorry, I cannot help with that"
    assert detail["attempts"] == 2
    assert backend.calls == 2
