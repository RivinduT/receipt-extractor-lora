"""Field-level precision/recall/F1 between predicted and gold receipts."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from receipt_extractor.schema import ITEM_FIELDS, SUMMARY_FIELDS, LineItem, Receipt

FIELD_KEYS: tuple[str, ...] = tuple(f"item.{f}" for f in ITEM_FIELDS) + SUMMARY_FIELDS


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    def add(self, other: Counts) -> None:
        self.tp += other.tp
        self.fp += other.fp
        self.fn += other.fn

    def prf(self) -> tuple[float, float, float]:
        p = self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0
        r = self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        return p, r, f


@dataclass
class DocScore:
    per_field: dict[str, Counts] = field(default_factory=lambda: {k: Counts() for k in FIELD_KEYS})

    @property
    def total(self) -> Counts:
        c = Counts()
        for v in self.per_field.values():
            c.add(v)
        return c

    @property
    def exact_match(self) -> bool:
        t = self.total
        return t.fp == 0 and t.fn == 0


def normalize(value: str) -> str:
    return " ".join(value.split()).upper()


def _units(obj: LineItem | Receipt, names: Iterable[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for name in names:
        v = getattr(obj, name)
        if v is not None and normalize(v):
            out[name] = normalize(v)
    return out


def _compare(pred: dict[str, str], gold: dict[str, str], prefix: str, score: DocScore) -> None:
    for name in pred.keys() | gold.keys():
        c = score.per_field[prefix + name]
        p, g = pred.get(name), gold.get(name)
        if p is not None and p == g:
            c.tp += 1
            continue
        if p is not None:
            c.fp += 1
        if g is not None:
            c.fn += 1


def _align(pred: list[dict[str, str]], gold: list[dict[str, str]]) -> list[tuple[int, int]]:
    candidates = sorted(
        (
            (sum(1 for k, v in p.items() if g.get(k) == v), i, j)
            for i, p in enumerate(pred)
            for j, g in enumerate(gold)
        ),
        key=lambda t: (-t[0], t[1], t[2]),
    )
    used_p: set[int] = set()
    used_g: set[int] = set()
    pairs: list[tuple[int, int]] = []
    for s, i, j in candidates:
        if s == 0:
            break
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
            pairs.append((i, j))
    return pairs


def score_document(pred: Receipt | None, gold: Receipt) -> DocScore:
    score = DocScore()
    pred = pred or Receipt()
    _compare(_units(pred, SUMMARY_FIELDS), _units(gold, SUMMARY_FIELDS), "", score)

    p_items = [_units(it, ITEM_FIELDS) for it in pred.items]
    g_items = [_units(it, ITEM_FIELDS) for it in gold.items]
    pairs = _align(p_items, g_items)
    for i, j in pairs:
        _compare(p_items[i], g_items[j], "item.", score)
    matched_p = {i for i, _ in pairs}
    matched_g = {j for _, j in pairs}
    for i, p in enumerate(p_items):
        if i not in matched_p:
            _compare(p, {}, "item.", score)
    for j, g in enumerate(g_items):
        if j not in matched_g:
            _compare({}, g, "item.", score)
    return score


def aggregate(scores: Iterable[DocScore]) -> dict:
    """Micro P/R/F1 overall and per field; per-field f1 is None when a field never occurs."""
    scores = list(scores)
    total = Counts()
    per_field = {k: Counts() for k in FIELD_KEYS}
    for s in scores:
        for k, c in s.per_field.items():
            per_field[k].add(c)
            total.add(c)
    p, r, f = total.prf()
    field_stats = {}
    for k, c in per_field.items():
        fp, fr, ff = c.prf()
        empty = c.tp + c.fp + c.fn == 0
        field_stats[k] = {
            "precision": None if empty else fp,
            "recall": None if empty else fr,
            "f1": None if empty else ff,
            "support": c.tp + c.fn,
        }
    return {
        "n": len(scores),
        "precision": p,
        "recall": r,
        "f1": f,
        "doc_exact_match": sum(s.exact_match for s in scores) / len(scores) if scores else 0.0,
        "tp": total.tp,
        "fp": total.fp,
        "fn": total.fn,
        "per_field": field_stats,
    }
