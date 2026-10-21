"""Download CORD v2 and build mlx_lm chat-format JSONL files.

Run with `uv run python -m receipt_extractor.data`.
"""

from __future__ import annotations

import io
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, list_repo_files
from PIL import Image

from receipt_extractor.prompts import build_messages
from receipt_extractor.schema import Receipt

REPO_ID = "naver-clova-ix/cord-v2"
BASE_MODEL = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"
RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")
EXAMPLES_DIR = Path("examples")
SPLITS = {"train": "train", "validation": "valid", "test": "test"}
N_EXAMPLES = 6
MAX_IMAGE_SIDE = 1000

ITEM_MAP = {"nm": "name", "cnt": "quantity", "unitprice": "unit_price", "price": "price"}
SUB_TOTAL_MAP = {
    "subtotal_price": "subtotal",
    "tax_price": "tax",
    "service_price": "service_charge",
    "discount_price": "discount",
}
TOTAL_MAP = {
    "total_price": "total",
    "cashprice": "cash",
    "changeprice": "change",
    "creditcardprice": "credit_card",
    "menuqty_cnt": "item_count",
}


def download() -> dict[str, list[Path]]:
    files = [f for f in list_repo_files(REPO_ID, repo_type="dataset") if f.endswith(".parquet")]
    paths: dict[str, list[Path]] = defaultdict(list)
    for name in sorted(files):
        split = Path(name).name.split("-")[0]
        local = hf_hub_download(REPO_ID, name, repo_type="dataset", local_dir=RAW_DIR)
        paths[split].append(Path(local))
    return paths


def ocr_text(valid_line: list[dict[str, Any]]) -> str:
    rows: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for line in valid_line:
        for word in line["words"]:
            rows[word["row_id"]].append(word)

    def mean_y(words: list[dict[str, Any]]) -> float:
        return float(np.mean([(w["quad"]["y1"] + w["quad"]["y3"]) / 2 for w in words]))

    lines = []
    for words in sorted(rows.values(), key=mean_y):
        words.sort(key=lambda w: w["quad"]["x1"])
        lines.append(" ".join(w["text"].strip() for w in words if w["text"].strip()))
    return "\n".join(line for line in lines if line)


def _clean(value: Any) -> str | None:
    if isinstance(value, list):
        value = " ".join(str(v).strip() for v in value if isinstance(v, str))
    if not isinstance(value, str):
        return None
    return value.strip() or None


def _as_dict(section: Any) -> dict[str, Any]:
    """Sections are usually dicts; a few CORD receipts repeat them as a list of dicts."""
    if isinstance(section, dict):
        return section
    if isinstance(section, list):
        merged: dict[str, Any] = {}
        for part in section:
            if isinstance(part, dict):
                for k, v in part.items():
                    merged.setdefault(k, v)
        return merged
    return {}


def _remap(section: Any, mapping: dict[str, str]) -> dict[str, str]:
    out = {}
    for src, dst in mapping.items():
        if (value := _clean(_as_dict(section).get(src))) is not None:
            out[dst] = value
    return out


def to_receipt(gt_parse: dict[str, Any]) -> Receipt:
    menu = gt_parse.get("menu", [])
    menu = [menu] if isinstance(menu, dict) else menu
    items = [r for m in menu if isinstance(m, dict) and (r := _remap(m, ITEM_MAP))]
    return Receipt(
        items=items,
        **_remap(gt_parse.get("sub_total"), SUB_TOTAL_MAP),
        **_remap(gt_parse.get("total"), TOTAL_MAP),
    )


def load_split(paths: list[Path]) -> list[dict[str, Any]]:
    rows = []
    for path in paths:
        table = pq.read_table(path)
        for gt_raw, image in zip(
            table.column("ground_truth").to_pylist(), table.column("image").to_pylist()
        ):
            gt = json.loads(gt_raw)
            receipt = to_receipt(gt["gt_parse"])
            rows.append(
                {
                    "ocr_text": ocr_text(gt["valid_line"]),
                    "target": receipt.to_compact_dict(),
                    "image": image["bytes"],
                }
            )
    return rows


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def chat_record(row: dict[str, Any]) -> dict[str, Any]:
    answer = json.dumps(row["target"], ensure_ascii=False)
    return {
        "messages": [*build_messages(row["ocr_text"]), {"role": "assistant", "content": answer}]
    }


def pick_examples(rows: list[dict[str, Any]], n: int) -> list[int]:
    """Spread picks over item count while preferring unseen field combinations."""
    order = sorted(range(len(rows)), key=lambda i: (len(rows[i]["target"]["items"]), i))
    seen: set[frozenset[str]] = set()
    picks: list[int] = []
    for q in np.linspace(0.0, 1.0, n):
        start = int(q * (len(order) - 1))
        window = order[start : start + 15]
        choice = next(
            (i for i in window if frozenset(rows[i]["target"]) not in seen and i not in picks),
            next(i for i in order[start:] if i not in picks),
        )
        seen.add(frozenset(rows[choice]["target"]))
        picks.append(choice)
    return picks


def save_examples(rows: list[dict[str, Any]]) -> None:
    EXAMPLES_DIR.mkdir(exist_ok=True)
    for n, idx in enumerate(pick_examples(rows, N_EXAMPLES), start=1):
        image = Image.open(io.BytesIO(rows[idx]["image"])).convert("RGB")
        image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
        image.save(EXAMPLES_DIR / f"receipt_{n}.jpg", quality=90)
        (EXAMPLES_DIR / f"receipt_{n}.txt").write_text(rows[idx]["ocr_text"] + "\n")
        print(f"example receipt_{n}: test-{idx}, {len(rows[idx]['target']['items'])} items")


def print_token_stats(name: str, records: list[dict[str, Any]], tokenizer: Any) -> None:
    lengths = np.array(
        [
            len(tokenizer.encode(tokenizer.apply_chat_template(r["messages"], tokenize=False)))
            for r in records
        ]
    )
    pct = {p: int(np.percentile(lengths, p)) for p in (50, 90, 95, 99)}
    print(
        f"{name}: n={len(records)} tokens mean={lengths.mean():.0f} "
        + " ".join(f"p{p}={v}" for p, v in pct.items())
        + f" max={lengths.max()}"
    )


def main() -> None:
    from transformers import AutoTokenizer

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = download()
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    for split, out_name in SPLITS.items():
        rows = load_split(paths[split])
        records = [chat_record(r) for r in rows]
        write_jsonl(OUT_DIR / f"{out_name}.jsonl", records)
        print_token_stats(out_name, records, tokenizer)
        if split == "test":
            write_jsonl(
                OUT_DIR / "test_raw.jsonl",
                [
                    {"id": f"test-{i}", "ocr_text": r["ocr_text"], "target": r["target"]}
                    for i, r in enumerate(rows)
                ],
            )
            save_examples(rows)


if __name__ == "__main__":
    main()
