"""Gradio demo: fine-tuned local model vs hosted Gemini. Run: `uv run python app/demo.py`."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterator
from functools import lru_cache
from pathlib import Path

import gradio as gr

from receipt_extractor.backends import Backend, get_backend
from receipt_extractor.config import get_default_backend, get_settings
from receipt_extractor.extractor import ExtractionResult, extract

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"
FT_LABEL = "Fine-tuned Qwen2.5-1.5B (LoRA)"
GEMINI_LABEL = "Gemini (hosted)"


def list_examples() -> list[str]:
    return sorted(p.stem for p in EXAMPLES_DIR.glob("receipt_*.txt"))


def load_example(name: str | None) -> tuple[str, str | None]:
    if not name:
        return "", None
    txt = EXAMPLES_DIR / f"{name}.txt"
    img = EXAMPLES_DIR / f"{name}.jpg"
    text = txt.read_text(encoding="utf-8") if txt.exists() else ""
    return text, str(img) if img.exists() else None


@lru_cache(maxsize=1)
def gemini_backend() -> Backend:
    return get_backend("gemini", model=os.getenv("GEMINI_MODEL"))


def _render(result: ExtractionResult) -> tuple[str, str]:
    output = (
        json.dumps(result.receipt.to_compact_dict(), indent=2, ensure_ascii=False)
        if result.receipt
        else result.raw_output
    )
    badge = "✅ valid JSON" if result.valid_json else "❌ invalid output"
    retry = "" if result.first_try_valid or not result.valid_json else " (after retry)"
    return output, f"**{badge}{retry}** · {result.latency_s * 1000:.0f} ms"


def _run(backend_fn: Callable[[], Backend], text: str) -> tuple[str, str]:
    try:
        backend = backend_fn()
        return _render(extract(text, backend, max_retries=get_settings().max_retries))
    except Exception as e:  # noqa: BLE001 - surface any backend failure in the UI
        return "", f"**⚠️ error:** {type(e).__name__}: {e}"


def compare(text: str) -> Iterator[tuple[str, str, str, str]]:
    if not text.strip():
        yield "", "Enter receipt OCR text first.", "", ""
        return
    has_gemini = bool(os.getenv("GEMINI_API_KEY"))
    gemini_pending = "_running…_" if has_gemini else "_Set GEMINI_API_KEY to compare with Gemini._"
    yield "", "_running…_", "", gemini_pending
    ft_out, ft_status = _run(get_default_backend, text)
    yield ft_out, ft_status, "", gemini_pending
    if has_gemini:
        g_out, g_status = _run(gemini_backend, text)
        yield ft_out, ft_status, g_out, g_status


def build_ui() -> gr.Blocks:
    examples = list_examples()
    first_text, first_img = load_example(examples[0] if examples else None)
    settings = get_settings()
    with gr.Blocks(title="Receipt Extractor") as demo:
        gr.Markdown(
            "# Receipt OCR → JSON\n"
            f"Local backend: `{settings.backend}` · model: `{settings.model_id}`"
            + (f" · adapter: `{settings.adapter_path}`" if settings.adapter_path else "")
        )
        with gr.Row():
            with gr.Column(scale=1):
                example = gr.Dropdown(
                    choices=examples,
                    value=examples[0] if examples else None,
                    label="Example receipt",
                    info=None if examples else "No examples found in examples/",
                )
                image = gr.Image(value=first_img, label="Receipt image", height=320)
                text = gr.Textbox(value=first_text, label="OCR text", lines=16, max_lines=30)
                run = gr.Button("Extract", variant="primary")
            with gr.Column(scale=1):
                gr.Markdown(f"### {FT_LABEL}")
                ft_status = gr.Markdown()
                ft_json = gr.Code(language="json", label="Output", lines=18)
            with gr.Column(scale=1):
                gr.Markdown(f"### {GEMINI_LABEL}")
                g_status = gr.Markdown()
                g_json = gr.Code(language="json", label="Output", lines=18)
        example.change(load_example, inputs=example, outputs=[text, image])
        run.click(compare, inputs=text, outputs=[ft_json, ft_status, g_json, g_status])
    return demo


if __name__ == "__main__":
    build_ui().launch()
