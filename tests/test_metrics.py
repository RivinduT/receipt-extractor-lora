import pytest

from receipt_extractor.metrics import FIELD_KEYS, aggregate, normalize, score_document
from receipt_extractor.schema import Receipt

GOLD = Receipt.model_validate(
    {
        "items": [
            {"name": "NASI GORENG", "quantity": "1", "price": "25,000"},
            {"name": "ES TEH", "quantity": "2", "price": "10,000"},
        ],
        "total": "35,000",
        "cash": "50,000",
    }
)


def test_normalize() -> None:
    assert normalize("  nasi   goreng\n") == "NASI GORENG"


def test_perfect_match_ignores_case_whitespace_and_item_order() -> None:
    pred = Receipt.model_validate(
        {
            "items": [
                {"name": "es  teh", "quantity": "2", "price": "10,000"},
                {"name": "Nasi Goreng ", "quantity": "1", "price": "25,000"},
            ],
            "total": "35,000",
            "cash": "50,000",
        }
    )
    s = score_document(pred, GOLD)
    assert s.exact_match
    assert (s.total.tp, s.total.fp, s.total.fn) == (8, 0, 0)
    assert aggregate([s])["f1"] == 1.0


def test_none_prediction_misses_everything() -> None:
    s = score_document(None, GOLD)
    assert (s.total.tp, s.total.fp, s.total.fn) == (0, 0, 8)
    assert not s.exact_match
    agg = aggregate([s])
    assert agg["f1"] == 0.0 and agg["recall"] == 0.0


def test_partial_and_wrong_values() -> None:
    pred = Receipt.model_validate(
        {
            "items": [
                {"name": "NASI GORENG", "quantity": "1", "price": "26,000"},
                {"name": "KERUPUK", "price": "5,000"},
            ],
            "total": "35,000",
            "tax": "1,000",
        }
    )
    s = score_document(pred, GOLD)
    f = s.per_field
    # wrong price on the matched item counts as both FP and FN
    assert (f["item.price"].tp, f["item.price"].fp, f["item.price"].fn) == (0, 2, 2)
    assert (f["item.name"].tp, f["item.name"].fp, f["item.name"].fn) == (1, 1, 1)
    assert (f["item.quantity"].tp, f["item.quantity"].fn) == (1, 1)
    assert (f["total"].tp, f["tax"].fp, f["cash"].fn) == (1, 1, 1)
    t = s.total
    assert (t.tp, t.fp, t.fn) == (3, 4, 5)
    agg = aggregate([s])
    assert agg["precision"] == pytest.approx(3 / 7)
    assert agg["recall"] == pytest.approx(3 / 8)


def test_aggregate_per_field_and_exact_match() -> None:
    perfect = score_document(GOLD, GOLD)
    missed = score_document(None, GOLD)
    agg = aggregate([perfect, missed])
    assert agg["n"] == 2
    assert agg["doc_exact_match"] == 0.5
    assert set(agg["per_field"]) == set(FIELD_KEYS)
    assert agg["per_field"]["total"]["f1"] == pytest.approx(2 / 3)
    assert agg["per_field"]["discount"]["f1"] is None
    assert agg["per_field"]["item.name"]["support"] == 4


def test_empty_aggregate() -> None:
    assert aggregate([])["f1"] == 0.0
