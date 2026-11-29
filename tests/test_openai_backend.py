import httpx

from receipt_extractor.backends import OpenAICompatBackend, get_backend


def test_openai_backend_posts_chat_completion(monkeypatch):
    captured = {}

    def fake_post(url, json, timeout):
        captured["url"] = url
        captured["payload"] = json
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"total": "10"}'}}],
                "usage": {"prompt_tokens": 42, "completion_tokens": 7},
            },
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    backend = OpenAICompatBackend(base_url="http://llm:8080/v1/")
    result = backend.generate([{"role": "user", "content": "hi"}], max_tokens=64)

    assert captured["url"] == "http://llm:8080/v1/chat/completions"
    assert captured["payload"]["temperature"] == 0.0
    assert captured["payload"]["max_tokens"] == 64
    assert captured["payload"]["response_format"] == {"type": "json_object"}
    assert result.text == '{"total": "10"}'
    assert (result.input_tokens, result.output_tokens) == (42, 7)


def test_get_backend_openai_uses_env_base_url(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "http://example:9000/v1")
    backend = get_backend("openai", model="receipt-extractor")
    assert isinstance(backend, OpenAICompatBackend)
    assert backend.base_url == "http://example:9000/v1"
