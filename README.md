# receipt-extractor-lora

A 1.5B-parameter open model, fine-tuned with LoRA on a laptop, that turns receipt OCR text into
validated JSON. Compared against the base model and a hosted Gemini model on accuracy,
latency and cost.

- **Model:** Qwen2.5-1.5B-Instruct, QLoRA with [`mlx-lm`](https://github.com/ml-explore/mlx-lm) on
  an Apple M1 with 8 GB RAM (57 min, 4.9 GB peak memory)
- **Data:** [CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2), 800 train / 100
  validation / 100 test receipts
- **Output:** a Pydantic-validated `Receipt` (line items, subtotal, tax, service charge, discount,
  total, cash, change, card, item count); invalid output gets one corrective retry
- **Serving:** FastAPI, an MCP server (`extract_receipt` tool for Cursor / Claude), a Gradio demo
  and a CPU Docker image
- **Weights:** [LoRA adapter](https://huggingface.co/RivinduT/qwen2.5-1.5b-receipt-extractor-lora) ·
  [merged model](https://huggingface.co/RivinduT/qwen2.5-1.5b-receipt-extractor) ·
  [merged MLX 4-bit](https://huggingface.co/RivinduT/qwen2.5-1.5b-receipt-extractor-mlx-4bit) ·
  [GGUF Q4_K_M](https://huggingface.co/RivinduT/qwen2.5-1.5b-receipt-extractor-GGUF)

## Results

CORD v2 test split, 100 receipts, greedy decoding, one corrective retry on invalid JSON.

| Model | Field F1 | Doc exact match | Valid JSON (first try) | p50 latency | API cost / 1k receipts |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-1.5B base (MLX 4-bit) | 0.300 | 0% | 97% | 3.76 s | $0 |
| Gemini 3.5 Flash-Lite (hosted) | 0.900 | 43% | 99% | 0.94 s | $0.51 |
| **Qwen2.5-1.5B + LoRA (MLX 4-bit)** | **0.928** | **57%** | 99% | 2.86 s | $0 |
| Qwen2.5-1.5B + LoRA, GGUF Q4_K_M (llama.cpp, Docker CPU) | 0.925 | 56% | 99% | 3.88 s | $0 |

- Fine-tuning lifts field F1 from 0.30 to 0.93; the base model mostly copies the wrong numbers
  (unit price F1 0.10, total 0.18).
- The 1.5B fine-tuned model beats the hosted model on F1 and on fully correct receipts. Gemini
  is faster per call and still better on a few rare fields (`credit_card`, `cash`).
- Quantising the merged model to a 1 GB Q4_K_M GGUF costs 0.003 F1.

![F1 and valid JSON rate per model](results/comparison.png)

Field F1 counts each extracted value (every item field and every summary field) as correct only
if it matches the label exactly after whitespace and case normalisation. Doc exact match is the
share of receipts with every field right. Full per-field scores are in
[`results/RESULTS.md`](results/RESULTS.md). Local latency is measured on an 8 GB M1 Mac.

## How it works

```
receipt OCR text ──▶ prompt (system + text) ──▶ Qwen2.5-1.5B + LoRA ──▶ JSON
                                                                         │
                                         Pydantic Receipt schema ◀───────┘
                                         invalid? retry once with the error
```

1. **Data** (`src/receipt_extractor/data.py`): rebuilds each receipt's OCR lines from CORD's word
   boxes (group by row, sort by x and y) and maps the CORD labels to a flat `Receipt` schema.
   Values stay verbatim (`"45,500"`), because normalising currency formats is lossy.
2. **Training** (`configs/lora.yaml`, `scripts/train.sh`): QLoRA on the 4-bit base, rank 16 on 16
   layers (10.6M trainable parameters, 0.68%), loss on the answer only, 700 iterations at batch
   size 2. Validation loss went from 0.503 to 0.024. Details in [`docs/training.md`](docs/training.md).
3. **Evaluation** (`src/receipt_extractor/evaluate.py`): runs any backend over the test split,
   writes per-receipt predictions (resumable) and a summary with F1, valid-JSON rate, latency and
   API cost per 1,000 receipts.
4. **Serving**: the adapter is fused into the base model for MLX (Apple Silicon), exported as a
   standard Hugging Face model, and quantised to a 1 GB Q4_K_M GGUF that llama.cpp serves on CPU
   in Docker.

## Quick start

```bash
uv sync
cp .env.example .env            # GEMINI_API_KEY only needed for the Gemini baseline / demo column

# reproduce: data, training, fusing
./scripts/train.sh

# evaluate
uv run python -m receipt_extractor.evaluate --backend mlx --name base-qwen2.5-1.5b
uv run python -m receipt_extractor.evaluate --backend mlx --adapter-path adapters --name lora-qwen2.5-1.5b
uv run python -m receipt_extractor.evaluate --backend gemini --name gemini-3.5-flash-lite
LLM_BASE_URL=http://localhost:8080/v1 uv run python -m receipt_extractor.evaluate \
  --backend openai --name lora-gguf-q4km-docker-cpu   # with the llm container's port 8080 published
uv run python scripts/make_report.py
```

### API

```bash
uv run uvicorn receipt_extractor.api:app --port 8000

curl -s localhost:8000/extract -H 'content-type: application/json' \
  -d '{"text": "ICED LATTE 1 32,000\nTOTAL 32,000\nCASH 50,000\nCHANGE 18,000"}'
```

### MCP server

`uv run receipt-mcp` starts a stdio MCP server with one tool, `extract_receipt(ocr_text)`.
Config snippets for Cursor and Claude Desktop are in [`docs/mcp.md`](docs/mcp.md).

### Demo

`uv run python app/demo.py` opens a Gradio app that shows a sample receipt image, its OCR text,
and the fine-tuned model's JSON next to Gemini's.

### Docker (CPU)

Two services: `llm` runs llama.cpp's server with the Q4_K_M GGUF of the merged model
(downloaded from the Hub on first start), and `api` is the FastAPI app talking to it through the
OpenAI-compatible endpoint with JSON-constrained decoding.

```bash
docker compose up --build
curl localhost:8000/health
curl -s localhost:8000/extract -H 'content-type: application/json' \
  -d '{"text": "ICED LATTE 1 32,000\nTOTAL 32,000"}'
```

## Configuration

| Variable | Default | |
|---|---|---|
| `EXTRACTOR_BACKEND` | `mlx` on Apple Silicon, else `transformers` | `mlx`, `openai` (llama.cpp or any OpenAI-compatible server), `transformers` or `gemini` |
| `MODEL_ID` | base MLX model / `models/fused-hf` | model repo, local path or served model name |
| `LLM_BASE_URL` | `http://localhost:8080/v1` | server URL for the `openai` backend |
| `ADAPTER_PATH` | `adapters` if present | LoRA adapter (MLX only) |
| `MAX_RETRIES` | `1` | corrective retries on invalid JSON |
| `GEMINI_API_KEY`, `GEMINI_MODEL` | – / `gemini-3.5-flash-lite` | hosted baseline |

## Tests

```bash
uv run pytest -q
uv run ruff check .
```

## Limitations

- The input is CORD's OCR text, not raw images; an OCR step would add its own errors.
- CORD receipts are mostly Indonesian; other layouts and currencies need more training data.
- Some CORD labels miss values printed on the receipt, which slightly understates every model's
  precision.
