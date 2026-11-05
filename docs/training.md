# Training

QLoRA fine-tune of `mlx-community/Qwen2.5-1.5B-Instruct-4bit` with `mlx_lm.lora` on an
Apple M1 (8 GB). Reproduce everything with `scripts/train.sh`.

## Data pipeline

`uv run python -m receipt_extractor.data`

1. Downloads the CORD v2 parquet shards (`naver-clova-ix/cord-v2`) into `data/raw/`.
2. Builds the OCR text from `ground_truth.valid_line`: words are grouped by `row_id`, sorted by
   `x1` within a row, rows sorted by mean `y`, joined with spaces / newlines.
3. Maps `gt_parse` to `Receipt` (`menu` -> `items`, `sub_total` and `total` fields -> summary
   fields), validates it and serialises `to_compact_dict()` as the assistant answer.
4. Writes mlx_lm chat JSONL (`system`, `user` from `prompts.build_messages`, `assistant`) to
   `data/processed/{train,valid,test}.jsonl`, plus `test_raw.jsonl` for evaluation and six demo
   receipts in `examples/`.

| split | examples | tokens mean | p50 | p90 | p95 | p99 | max |
|-------|---------:|------------:|----:|----:|----:|----:|----:|
| train | 800 | 358 | 314 | 498 | 621 | 896 | 1257 |
| valid | 100 | 329 | 315 | 432 | 470 | 600 | 771 |
| test  | 100 | 347 | 320 | 481 | 595 | 701 | 765 |

Token counts are full chat-templated sequences (Qwen tokenizer). Answers average 129 tokens
on train. 6 of 800 training examples exceed `max_seq_length` (1024) and are truncated.

## Hyperparameters (`configs/lora.yaml`)

| setting | value |
|---------|-------|
| fine-tune type | LoRA on 4-bit base (QLoRA), last 16 layers |
| LoRA rank / scale / dropout | 16 / 20.0 / 0.05 |
| trainable params | 10.551M (0.684%) |
| loss | assistant answer only (`mask_prompt: true`) |
| optimizer | AdamW, lr 1e-4, 50 warmup steps from 1e-6, cosine decay to 1e-6 |
| batch size / iters | 2 / 700 (~1.75 epochs) |
| max_seq_length | 1024 |
| grad checkpointing | on |
| eval | every 100 iters on 25 val batches; adapters saved every 100 iters |
| seed | 42 |

## Results

- Wall time: 3417 s (57 min) for 700 iters, ~60 tokens/s, 183.7k trained tokens.
- Peak memory footprint (`/usr/bin/time -l`): 4.91 GB.
- Train loss: 0.191 at iter 10 -> 0.009 at iter 700.
- Val loss: 0.503 before training -> 0.027 at iter 700 (lowest 0.024 at iter 600).

| iter | val loss |
|-----:|---------:|
| 1 | 0.503 |
| 100 | 0.109 |
| 200 | 0.065 |
| 300 | 0.040 |
| 400 | 0.031 |
| 500 | 0.033 |
| 600 | 0.024 |
| 700 | 0.027 |

Val loss flattens after ~400 iters while train loss keeps falling, so more epochs would mostly
overfit. The final adapter (`adapters/adapters.safetensors`, iter 700) is the one fused into
`models/fused-mlx` (4-bit MLX) and `models/fused-hf` (dequantized fp16 Hugging Face format).
