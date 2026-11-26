"""HTTP API: `uv run uvicorn receipt_extractor.api:app`."""

from __future__ import annotations

import os
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from receipt_extractor import __version__
from receipt_extractor.backends import Backend
from receipt_extractor.config import Settings, get_default_backend, get_settings
from receipt_extractor.extractor import extract

MAX_TEXT_CHARS = 20_000


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    if os.getenv("PRELOAD_MODEL", "").lower() in {"1", "true", "yes"}:
        get_default_backend()
    yield


app = FastAPI(title="Receipt Extractor", version=__version__, lifespan=lifespan)
# Local model backends are not safe to call concurrently (MLX/torch share one model).
_generate_lock = threading.Lock()


class ExtractRequest(BaseModel):
    text: str = Field(max_length=MAX_TEXT_CHARS)

    @field_validator("text")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text must not be empty")
        return v


class ExtractResponse(BaseModel):
    receipt: dict[str, Any] | None
    valid_json: bool
    attempts: int
    latency_ms: int
    model: str


def get_backend_dep() -> Backend:
    return get_default_backend()


@app.get("/health")
def health(settings: Annotated[Settings, Depends(get_settings)]) -> dict[str, str]:
    return {"status": "ok", "backend": settings.backend, "model": settings.model_id}


@app.post("/extract")
def extract_endpoint(
    req: ExtractRequest,
    backend: Annotated[Backend, Depends(get_backend_dep)],
    settings: Annotated[Settings, Depends(get_settings)],
) -> ExtractResponse:
    with _generate_lock:
        result = extract(req.text, backend, max_retries=settings.max_retries)
    latency_ms = round(result.latency_s * 1000)
    if not result.valid_json or result.receipt is None:
        raise HTTPException(
            status_code=502,
            detail={
                "message": "Model output did not validate against the Receipt schema",
                "raw_output": result.raw_output,
                "attempts": result.attempts,
                "latency_ms": latency_ms,
            },
        )
    return ExtractResponse(
        receipt=result.receipt.to_compact_dict(),
        valid_json=True,
        attempts=result.attempts,
        latency_ms=latency_ms,
        model=backend.name,
    )
