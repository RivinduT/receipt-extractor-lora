"""Output schema for extracted receipts.

Values are kept as strings exactly as printed on the receipt (e.g. "45,500"),
because CORD labels are verbatim text spans and normalising currency formats
across vendors is lossy.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class LineItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = None
    quantity: str | None = None
    unit_price: str | None = None
    price: str | None = None


class Receipt(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: list[LineItem] = []
    subtotal: str | None = None
    tax: str | None = None
    service_charge: str | None = None
    discount: str | None = None
    total: str | None = None
    cash: str | None = None
    change: str | None = None
    credit_card: str | None = None
    item_count: str | None = None

    def to_compact_dict(self) -> dict:
        """Dict without null fields; this is the training target format."""
        return self.model_dump(exclude_none=True, exclude_defaults=False)


SUMMARY_FIELDS: tuple[str, ...] = (
    "subtotal",
    "tax",
    "service_charge",
    "discount",
    "total",
    "cash",
    "change",
    "credit_card",
    "item_count",
)
ITEM_FIELDS: tuple[str, ...] = ("name", "quantity", "unit_price", "price")
