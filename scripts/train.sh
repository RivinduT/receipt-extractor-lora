#!/usr/bin/env bash
# Prepare CORD v2 data, QLoRA fine-tune with MLX, then fuse the adapter.
# Usage: scripts/train.sh   (from anywhere; runs in the project root)
set -euo pipefail
cd "$(dirname "$0")/.."

BASE_MODEL="mlx-community/Qwen2.5-1.5B-Instruct-4bit"

if [[ ! -f data/processed/train.jsonl || ! -f data/processed/test_raw.jsonl ]]; then
  uv run python -m receipt_extractor.data
fi

# /usr/bin/time -l reports the process peak memory footprint (includes Metal buffers).
uv run /usr/bin/time -l mlx_lm.lora --config configs/lora.yaml

uv run mlx_lm.fuse --model "$BASE_MODEL" --adapter-path adapters --save-path models/fused-mlx
uv run mlx_lm.fuse --model "$BASE_MODEL" --adapter-path adapters --save-path models/fused-hf \
  --dequantize
