"""Publish the LoRA adapter and fused models to the Hugging Face Hub.

Usage: uv run python scripts/publish_hf.py [--user RivinduT] [--cards-only]
Needs HF_TOKEN (write) in the environment or .env.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
GITHUB_URL = "https://github.com/RivinduT/receipt-extractor-lora"


def results_table() -> str:
    rows = []
    for summary_path in sorted((ROOT / "results").glob("*/summary.json")):
        s = json.loads(summary_path.read_text())
        rows.append(
            f"| {summary_path.parent.name} | {s['f1']:.3f} | {s['doc_exact_match']:.2f} "
            f"| {s['first_try_valid_json_rate']:.2f} | {s['latency_p50_s']:.2f}s |"
        )
    if not rows:
        return ""
    header = (
        "| Run | Field F1 | Doc exact match | Valid JSON (first try) | p50 latency |\n"
        "|---|---:|---:|---:|---:|\n"
    )
    return "## Results on the CORD v2 test split (100 receipts)\n\n" + header + "\n".join(rows)


def card(title: str, body: str, tags: list[str], extra_meta: str = "") -> str:
    tag_lines = "\n".join(f"- {t}" for t in tags)
    return f"""---
license: apache-2.0
base_model: {BASE_MODEL}
datasets:
- naver-clova-ix/cord-v2
language:
- en
pipeline_tag: text-generation
tags:
{tag_lines}
{extra_meta}---

# {title}

{body}

Receipt OCR text in, JSON out (items with name / quantity / unit_price / price, plus
subtotal, tax, service_charge, discount, total, cash, change, credit_card, item_count).
Values are copied verbatim from the receipt.

{results_table()}

Training, evaluation, API, MCP server and demo code: {GITHUB_URL}
"""


def main() -> None:
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", default="RivinduT")
    parser.add_argument("--cards-only", action="store_true")
    args = parser.parse_args()

    api = HfApi(token=os.environ["HF_TOKEN"])
    targets = [
        (
            f"{args.user}/qwen2.5-1.5b-receipt-extractor-lora",
            ROOT / "adapters",
            ["adapters.safetensors", "adapter_config.json"],
            card(
                "Qwen2.5-1.5B receipt extractor (LoRA adapter, MLX)",
                "LoRA adapter for `mlx-community/Qwen2.5-1.5B-Instruct-4bit`, trained with "
                "`mlx_lm.lora` on CORD v2.\n\n```python\nfrom mlx_lm import load\n"
                f"model, tok = load('mlx-community/Qwen2.5-1.5B-Instruct-4bit', "
                f"adapter_path='{args.user}/qwen2.5-1.5b-receipt-extractor-lora')\n```",
                ["mlx", "lora", "receipts", "information-extraction"],
            ),
        ),
        (
            f"{args.user}/qwen2.5-1.5b-receipt-extractor",
            ROOT / "models" / "fused-hf",
            None,
            card(
                "Qwen2.5-1.5B receipt extractor (merged, transformers)",
                "The LoRA adapter merged into the base weights, in standard Hugging Face format "
                "for `transformers` (used by the CPU Docker image).",
                ["transformers", "receipts", "information-extraction"],
            ),
        ),
        (
            f"{args.user}/qwen2.5-1.5b-receipt-extractor-mlx-4bit",
            ROOT / "models" / "fused-mlx",
            None,
            card(
                "Qwen2.5-1.5B receipt extractor (merged, MLX 4-bit)",
                "Merged 4-bit MLX model for Apple Silicon.\n\n```python\nfrom mlx_lm import load\n"
                f"model, tok = load('{args.user}/qwen2.5-1.5b-receipt-extractor-mlx-4bit')\n```",
                ["mlx", "receipts", "information-extraction"],
            ),
        ),
        (
            f"{args.user}/qwen2.5-1.5b-receipt-extractor-GGUF",
            ROOT / "models",
            ["receipt-extractor-Q4_K_M.gguf"],
            card(
                "Qwen2.5-1.5B receipt extractor (GGUF Q4_K_M)",
                "Merged model quantised to Q4_K_M for llama.cpp. Used by the CPU Docker setup.\n\n"
                "```bash\nllama-server -hf "
                f"{args.user}/qwen2.5-1.5b-receipt-extractor-GGUF:Q4_K_M --alias receipt-extractor\n```",
                ["gguf", "llama.cpp", "receipts", "information-extraction"],
            ),
        ),
    ]

    for repo_id, folder, allow, readme in targets:
        api.create_repo(repo_id, exist_ok=True)
        if not args.cards_only:
            api.upload_folder(
                repo_id=repo_id,
                folder_path=folder,
                allow_patterns=allow,
                ignore_patterns=["README.md"],
                commit_message="Upload model files",
            )
        api.upload_file(
            path_or_fileobj=readme.encode(),
            path_in_repo="README.md",
            repo_id=repo_id,
            commit_message="Update model card",
        )
        print(f"published https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
