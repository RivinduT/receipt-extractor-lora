"""Build results/RESULTS.md and results/comparison.png from results/*/summary.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

from receipt_extractor.metrics import FIELD_KEYS


def _pct(x: float | None) -> str:
    return "–" if x is None else f"{100 * x:.1f}"


def _label(s: dict) -> str:
    model = s.get("model") or s.get("backend", "")
    return f"{s['name']} ({model}{' + LoRA' if s.get('adapter_path') else ''})"


def load_summaries(results_dir: Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(results_dir.glob("*/summary.json"))]


def markdown(summaries: list[dict]) -> str:
    lines = [
        "# Results",
        "",
        (
            "Field-level micro scores (%), valid-JSON rates (%), median latency per document "
            "and API cost per 1,000 receipts (local runs = $0)."
        ),
        "",
        (
            "| Run | n | F1 | Precision | Recall | Doc exact match | Valid JSON first try "
            "| Valid JSON final | p50 latency (s) | Cost / 1k (USD) |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        lines.append(
            f"| {_label(s)} | {s['n']} | {_pct(s['f1'])} | {_pct(s['precision'])} "
            f"| {_pct(s['recall'])} | {_pct(s['doc_exact_match'])} "
            f"| {_pct(s['first_try_valid_json_rate'])} | {_pct(s['valid_json_rate'])} "
            f"| {s['latency_p50_s']:.2f} | {s['cost_per_1k_docs_usd']:.4f} |"
        )
    lines += [
        "",
        "## Per-field F1 (%)",
        "",
        "| Field | " + " | ".join(s["name"] for s in summaries) + " |",
        "|---|" + "---:|" * len(summaries),
    ]
    for key in FIELD_KEYS:
        cells = [_pct(s["per_field"].get(key, {}).get("f1")) for s in summaries]
        lines.append(f"| {key} | " + " | ".join(cells) + " |")
    lines += ["", "![comparison](comparison.png)", ""]
    return "\n".join(lines)


def plot(summaries: list[dict], path: Path) -> None:
    plt.switch_backend("Agg")
    names = [s["name"] for s in summaries]
    metrics = {
        "F1": [s["f1"] for s in summaries],
        "Valid JSON (first try)": [s["first_try_valid_json_rate"] for s in summaries],
        "Valid JSON (final)": [s["valid_json_rate"] for s in summaries],
    }
    width = 0.8 / len(metrics)
    fig, ax = plt.subplots(figsize=(max(6, 2 * len(names)), 4))
    for k, (label, vals) in enumerate(metrics.items()):
        xs = [i + (k - (len(metrics) - 1) / 2) * width for i in range(len(names))]
        bars = ax.bar(xs, vals, width, label=label)
        ax.bar_label(bars, labels=[f"{v:.2f}" for v in vals], fontsize=7)
    ax.set_xticks(range(len(names)), names, rotation=15, ha="right")
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("score")
    ax.set_title("Receipt extraction: field F1 and valid-JSON rate")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    args = ap.parse_args(argv)
    summaries = load_summaries(args.results_dir)
    if not summaries:
        raise SystemExit(f"no summary.json files under {args.results_dir}")
    (args.results_dir / "RESULTS.md").write_text(markdown(summaries))
    plot(summaries, args.results_dir / "comparison.png")
    print(f"wrote {args.results_dir / 'RESULTS.md'} and {args.results_dir / 'comparison.png'}")


if __name__ == "__main__":
    main()
