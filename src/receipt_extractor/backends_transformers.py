"""Hugging Face transformers backend (CPU-friendly; used in Docker)."""

from __future__ import annotations

import os
import time
from typing import Any

from receipt_extractor.backends import GenerationResult


class TransformersBackend:
    def __init__(self, model: str | None = None, device: str = "cpu") -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model or os.getenv("MODEL_ID", "models/fused-hf")
        self.name = f"transformers:{self.model_id}"
        self.device = device
        self._torch = torch
        self.tokenizer: Any = AutoTokenizer.from_pretrained(self.model_id)
        self.model: Any = AutoModelForCausalLM.from_pretrained(
            self.model_id, torch_dtype=self._pick_dtype(torch, device)
        ).to(device)
        self.model.eval()

    @staticmethod
    def _pick_dtype(torch: Any, device: str) -> Any:
        if device != "cpu":
            return torch.float16
        try:
            torch.zeros(1, dtype=torch.bfloat16) @ torch.zeros(1, dtype=torch.bfloat16)
            return torch.bfloat16
        except (RuntimeError, TypeError):
            return torch.float32

    def generate(self, messages: list[dict[str, str]], max_tokens: int = 1024) -> GenerationResult:
        start = time.perf_counter()
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        input_len = int(inputs["input_ids"].shape[-1])
        with self._torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
            )
        new_tokens = output[0][input_len:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return GenerationResult(
            text=text.strip(),
            input_tokens=input_len,
            output_tokens=int(new_tokens.shape[-1]),
            latency_s=time.perf_counter() - start,
        )
