import pytest
from fake_backend import FakeBackend

from receipt_extractor.extractor import extract, parse_receipt

VALID = '{"items": [{"name": "ES TEH", "price": "10,000"}], "total": "10,000"}'


def test_parse_plain_and_fenced() -> None:
    assert parse_receipt(VALID).total == "10,000"
    fenced = f"Here you go:\n```json\n{VALID}\n```\nThanks"
    r = parse_receipt(fenced)
    assert r.items[0].name == "ES TEH"


def test_parse_coerces_numbers_and_drops_nulls() -> None:
    r = parse_receipt(
        '{"items": [{"name": "A", "quantity": 2, "price": null}], "total": 41800, '
        '"tax": 3.5, "cash": null}'
    )
    assert r.items[0].quantity == "2"
    assert r.items[0].price is None
    assert (r.total, r.tax, r.cash) == ("41800", "3.5", None)


@pytest.mark.parametrize(
    "bad",
    ["not json at all", '{"total": "1",}', '{"total": "1", "store_name": "X"}', "[1, 2]"],
)
def test_parse_errors(bad: str) -> None:
    with pytest.raises(ValueError):
        parse_receipt(bad)


def test_extract_first_try() -> None:
    be = FakeBackend([f"```json\n{VALID}\n```"])
    res = extract("ES TEH 10,000", be)
    assert res.valid_json and res.first_try_valid and res.attempts == 1
    assert res.receipt is not None and res.receipt.total == "10,000"
    assert (res.input_tokens, res.output_tokens, res.latency_s) == (100, 20, 0.5)
    assert be.calls[0][0]["role"] == "system"


def test_extract_retries_after_invalid_json() -> None:
    be = FakeBackend(['{"total": "10,000"', VALID])
    res = extract("ES TEH 10,000", be, max_retries=1)
    assert res.valid_json and not res.first_try_valid
    assert res.attempts == 2
    assert (res.input_tokens, res.output_tokens, res.latency_s) == (200, 40, 1.0)
    retry_msgs = be.calls[1]
    assert [m["role"] for m in retry_msgs] == ["system", "user", "assistant", "user"]
    assert retry_msgs[2]["content"] == '{"total": "10,000"'
    assert "corrected JSON" in retry_msgs[3]["content"]


def test_extract_extra_keys_fail_after_retries() -> None:
    bad = '{"total": "10,000", "store_name": "WARUNG"}'
    be = FakeBackend([bad])
    res = extract("x", be, max_retries=2)
    assert not res.valid_json and not res.first_try_valid
    assert res.receipt is None and res.raw_output == bad
    assert res.attempts == 3 and len(be.calls) == 3
    assert "store_name" in be.calls[1][-1]["content"]


def test_extract_no_retries() -> None:
    res = extract("x", FakeBackend(["nope", VALID]), max_retries=0)
    assert not res.valid_json and res.attempts == 1
