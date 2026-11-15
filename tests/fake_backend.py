from __future__ import annotations

from collections.abc import Callable

from receipt_extractor.backends import GenerationResult


class FakeBackend:
    """Returns canned outputs in order (the last one repeats); records the messages it saw."""

    name = "fake"

    def __init__(self, outputs: list[str] | Callable[[list[dict[str, str]]], str]) -> None:
        self.outputs = outputs
        self.calls: list[list[dict[str, str]]] = []

    def generate(self, messages: list[dict[str, str]], max_tokens: int = 1024) -> GenerationResult:
        self.calls.append(messages)
        if callable(self.outputs):
            text = self.outputs(messages)
        else:
            text = self.outputs[min(len(self.calls) - 1, len(self.outputs) - 1)]
        return GenerationResult(text=text, input_tokens=100, output_tokens=20, latency_s=0.5)
