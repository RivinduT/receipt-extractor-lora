"""Evaluate a backend on a JSONL split; resumable, writes predictions and a summary.

uv run python -m receipt_extractor.evaluate --backend mlx --adapter-path adapters --name finetuned
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from statistics import mean

from dotenv import load_dotenv
from tqdm import tqdm

from receipt_extractor.backends import get_backend
from receipt_extractor.extractor import extract
from receipt_extractor.metrics import aggregate, score_document
from receipt_extractor.schema import Receipt

# Paid-tier list price of gemini-3.5-flash-lite (text input / output incl. thinking), USD per 1M
# tokens, from https://ai.google.dev/gemini-api/docs/pricing (Dec 2026)
GEMINI_PRICE_IN_PER_M = 0.30
GEMINI_PRICE_OUT_PER_M = 2.50


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    pos = (len(s) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def prices_per_m(backend: str) -> tuple[float, float]:
    if backend != "gemini":
        return 0.0, 0.0
    return (
        float(os.environ.get("GEMINI_PRICE_IN_PER_M", GEMINI_PRICE_IN_PER_M)),
        float(os.environ.get("GEMINI_PRICE_OUT_PER_M", GEMINI_PRICE_OUT_PER_M)),
    )


def default_run_name(backend: str, model: str | None, adapter_path: str | None) -> str:
    name = backend + (f"-{model.rsplit('/', 1)[-1]}" if model else "")
    if adapter_path:
        name += "-lora"
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name)


def summarize(preds: list[dict], gold: dict[str, Receipt], backend: str) -> dict:
    scores = [
        score_document(
            Receipt.model_validate(p["prediction"]) if p["prediction"] else None, gold[p["id"]]
        )
        for p in preds
    ]
    summary = aggregate(scores)
    n = len(preds)
    lat = [p["latency_s"] for p in preds]
    mean_in = mean(p["input_tokens"] for p in preds) if preds else 0.0
    mean_out = mean(p["output_tokens"] for p in preds) if preds else 0.0
    price_in, price_out = prices_per_m(backend)
    summary.update(
        first_try_valid_json_rate=sum(p["first_try_valid"] for p in preds) / n if n else 0.0,
        valid_json_rate=sum(p["valid_json"] for p in preds) / n if n else 0.0,
        mean_attempts=mean(p["attempts"] for p in preds) if preds else 0.0,
        latency_mean_s=mean(lat) if lat else 0.0,
        latency_p50_s=percentile(lat, 0.5),
        latency_p95_s=percentile(lat, 0.95),
        mean_input_tokens=mean_in,
        mean_output_tokens=mean_out,
        price_in_per_m_usd=price_in,
        price_out_per_m_usd=price_out,
        cost_per_1k_docs_usd=1000 * (mean_in * price_in + mean_out * price_out) / 1e6,
    )
    return summary


def run(
    backend: str,
    data: Path,
    name: str,
    model: str | None = None,
    adapter_path: str | None = None,
    limit: int | None = None,
    max_retries: int = 1,
    results_dir: Path = Path("results"),
) -> dict:
    rows = load_jsonl(data)[:limit]
    gold = {r["id"]: Receipt.model_validate(r["target"]) for r in rows}
    out_dir = results_dir / name
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = out_dir / "predictions.jsonl"
    done = {p["id"] for p in load_jsonl(pred_path)}
    todo = [r for r in rows if r["id"] not in done]
    print(f"[{name}] {len(rows)} docs, {len(done & gold.keys())} already done, {len(todo)} to run")

    if todo:
        be = get_backend(backend, model=model, adapter_path=adapter_path)
        with pred_path.open("a") as f:
            for row in tqdm(todo, desc=name, unit="doc"):
                res = extract(row["ocr_text"], be, max_retries=max_retries)
                record = {
                    "id": row["id"],
                    "prediction": res.receipt.to_compact_dict() if res.receipt else None,
                    "raw_output": res.raw_output,
                    "valid_json": res.valid_json,
                    "first_try_valid": res.first_try_valid,
                    "attempts": res.attempts,
                    "latency_s": res.latency_s,
                    "input_tokens": res.input_tokens,
                    "output_tokens": res.output_tokens,
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()

    preds = [p for p in load_jsonl(pred_path) if p["id"] in gold]
    summary = {
        "name": name,
        "backend": backend,
        "model": model,
        "adapter_path": adapter_path,
        "data": str(data),
        "max_retries": max_retries,
        **summarize(preds, gold, backend),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend", required=True, choices=["mlx", "gemini", "openai", "transformers"])
    ap.add_argument("--model")
    ap.add_argument("--adapter-path")
    ap.add_argument("--name")
    ap.add_argument("--data", type=Path, default=Path("data/processed/test_raw.jsonl"))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--max-retries", type=int, default=1)
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    args = ap.parse_args(argv)
    load_dotenv()
    name = args.name or default_run_name(args.backend, args.model, args.adapter_path)
    s = run(
        args.backend,
        args.data,
        name,
        model=args.model,
        adapter_path=args.adapter_path,
        limit=args.limit,
        max_retries=args.max_retries,
        results_dir=args.results_dir,
    )
    print(
        f"[{name}] n={s['n']} F1={s['f1']:.3f} P={s['precision']:.3f} R={s['recall']:.3f} "
        f"exact={s['doc_exact_match']:.3f} valid_json={s['first_try_valid_json_rate']:.3f}/"
        f"{s['valid_json_rate']:.3f} p50={s['latency_p50_s']:.2f}s "
        f"cost/1k=${s['cost_per_1k_docs_usd']:.4f}"
    )
    print(f"wrote {args.results_dir / name / 'summary.json'}")


if __name__ == "__main__":
    main()
