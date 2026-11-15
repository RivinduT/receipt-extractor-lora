import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fake_backend import FakeBackend
from google.genai import errors

from receipt_extractor import backends, evaluate

FIXTURE = Path(__file__).parent / "fixtures" / "test_raw.jsonl"
ROWS = [json.loads(line) for line in FIXTURE.read_text().splitlines()]


def _oracle(messages: list[dict[str, str]]) -> str:
    """Perfect answers, except fx-2 is broken JSON on the first try."""
    user = messages[1]["content"]
    row = next(r for r in ROWS if r["ocr_text"] in user)
    if row["id"] == "fx-2" and len(messages) == 2:
        return '{"total": '
    return json.dumps(row["target"])


@pytest.fixture
def patched(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    created: list[dict] = []

    def fake_get_backend(kind: str, **kwargs) -> FakeBackend:
        created.append({"kind": kind, **kwargs})
        return FakeBackend(_oracle)

    monkeypatch.setattr(evaluate, "get_backend", fake_get_backend)
    return created


def test_end_to_end_and_resume(tmp_path: Path, patched: list[dict]) -> None:
    common = ["--backend", "mlx", "--data", str(FIXTURE), "--results-dir", str(tmp_path)]
    evaluate.main([*common, "--name", "run", "--limit", "2", "--model", "m"])
    preds_path = tmp_path / "run" / "predictions.jsonl"
    assert len(preds_path.read_text().splitlines()) == 2
    assert patched == [{"kind": "mlx", "model": "m", "adapter_path": None}]

    evaluate.main([*common, "--name", "run"])
    preds = [json.loads(line) for line in preds_path.read_text().splitlines()]
    assert [p["id"] for p in preds] == ["fx-0", "fx-1", "fx-2"]
    assert len(patched) == 2

    s = json.loads((tmp_path / "run" / "summary.json").read_text())
    assert s["n"] == 3
    assert s["f1"] == 1.0 and s["doc_exact_match"] == 1.0
    assert s["first_try_valid_json_rate"] == pytest.approx(2 / 3)
    assert s["valid_json_rate"] == 1.0
    assert s["latency_p50_s"] == 0.5 and s["latency_p95_s"] == pytest.approx(0.95)
    assert s["mean_input_tokens"] == pytest.approx(400 / 3)
    assert s["cost_per_1k_docs_usd"] == 0.0
    assert s["per_field"]["item.name"]["f1"] == 1.0

    evaluate.main([*common, "--name", "run"])
    assert len(patched) == 2


def test_gemini_cost(tmp_path: Path, patched: list[dict], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_PRICE_IN_PER_M", "1.0")
    monkeypatch.setenv("GEMINI_PRICE_OUT_PER_M", "10.0")
    s = evaluate.run("gemini", FIXTURE, "g", limit=1, results_dir=tmp_path)
    assert s["cost_per_1k_docs_usd"] == pytest.approx(1000 * (100 * 1.0 + 20 * 10.0) / 1e6)


def test_default_run_name() -> None:
    assert (
        evaluate.default_run_name("mlx", "org/Qwen2.5-1.5B", "adapters") == "mlx-Qwen2.5-1.5B-lora"
    )
    assert evaluate.default_run_name("gemini", None, None) == "gemini"


def test_make_report(tmp_path: Path, patched: list[dict]) -> None:
    evaluate.run("mlx", FIXTURE, "base", model="m", results_dir=tmp_path)
    evaluate.run("mlx", FIXTURE, "tuned", model="m", adapter_path="a", results_dir=tmp_path)
    path = Path(__file__).parents[1] / "scripts" / "make_report.py"
    spec = importlib.util.spec_from_file_location("make_report", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main(["--results-dir", str(tmp_path)])
    md = (tmp_path / "RESULTS.md").read_text()
    assert "tuned (m + LoRA)" in md and "| item.name | 100.0 | 100.0 |" in md
    assert (tmp_path / "comparison.png").stat().st_size > 0


class _FakeModels:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        if len(self.calls) == 1:
            raise errors.ClientError(429, {"error": {"message": "quota"}})
        usage = SimpleNamespace(
            prompt_token_count=50, candidates_token_count=10, thoughts_token_count=5
        )
        return SimpleNamespace(text='{"total": "1"}', usage_metadata=usage)


def test_gemini_backend_retries_and_maps_messages(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backends.time, "sleep", lambda s: None)
    models = _FakeModels()
    be = backends.GeminiBackend(
        model="gemini-x", min_interval_s=0, client=SimpleNamespace(models=models)
    )
    msgs = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "U1"},
        {"role": "assistant", "content": "A1"},
        {"role": "user", "content": "U2"},
    ]
    res = be.generate(msgs)
    assert (res.text, res.input_tokens, res.output_tokens) == ('{"total": "1"}', 50, 15)
    assert len(models.calls) == 2
    call = models.calls[-1]
    assert call["model"] == "gemini-x"
    assert [c.role for c in call["contents"]] == ["user", "model", "user"]
    cfg = call["config"]
    assert cfg.system_instruction == "SYS"
    assert cfg.temperature == 0.0 and cfg.response_mime_type == "application/json"


def test_gemini_backend_raises_on_non_retryable(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(**kwargs):
        raise errors.ClientError(400, {"error": {"message": "bad"}})

    be = backends.GeminiBackend(
        min_interval_s=0, client=SimpleNamespace(models=SimpleNamespace(generate_content=boom))
    )
    with pytest.raises(errors.ClientError):
        be.generate([{"role": "user", "content": "x"}])


def test_get_backend_unknown() -> None:
    with pytest.raises(ValueError):
        backends.get_backend("nope")
