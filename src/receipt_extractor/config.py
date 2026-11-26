"""Runtime settings from environment variables (and an optional .env file)."""

from __future__ import annotations

import os
import platform
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from dotenv import load_dotenv

if TYPE_CHECKING:
    from receipt_extractor.backends import Backend

load_dotenv()

DEFAULT_MLX_MODEL = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"
DEFAULT_TRANSFORMERS_MODEL = "models/fused-hf"
DEFAULT_ADAPTER_PATH = "adapters"
DEFAULT_SERVER_MODEL = "receipt-extractor"


def _default_backend_kind() -> str:
    return "mlx" if sys.platform == "darwin" and platform.machine() == "arm64" else "transformers"


@dataclass(frozen=True)
class Settings:
    backend: str
    model_id: str
    adapter_path: str | None
    max_retries: int

    def backend_kwargs(self) -> dict[str, str | None]:
        if self.backend == "mlx":
            return {"model": self.model_id, "adapter_path": self.adapter_path}
        if self.backend == "openai":
            return {"model": self.model_id, "base_url": os.getenv("LLM_BASE_URL")}
        return {"model": self.model_id}


DEFAULT_MODELS = {
    "mlx": DEFAULT_MLX_MODEL,
    "transformers": DEFAULT_TRANSFORMERS_MODEL,
    "openai": DEFAULT_SERVER_MODEL,
}


def load_settings() -> Settings:
    backend = os.getenv("EXTRACTOR_BACKEND") or _default_backend_kind()
    default_model = DEFAULT_MODELS.get(backend, DEFAULT_TRANSFORMERS_MODEL)
    adapter_path = os.getenv("ADAPTER_PATH")
    if adapter_path is None and backend == "mlx" and Path(DEFAULT_ADAPTER_PATH).exists():
        adapter_path = DEFAULT_ADAPTER_PATH
    return Settings(
        backend=backend,
        model_id=os.getenv("MODEL_ID") or default_model,
        adapter_path=(adapter_path or None) if backend == "mlx" else None,
        max_retries=int(os.getenv("MAX_RETRIES", "1")),
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()


@lru_cache(maxsize=1)
def get_default_backend() -> Backend:
    from receipt_extractor.backends import get_backend

    settings = get_settings()
    return get_backend(settings.backend, **settings.backend_kwargs())
