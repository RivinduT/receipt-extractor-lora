"""MCP server exposing receipt extraction as a tool (stdio transport)."""

from __future__ import annotations

from typing import Any

from mcp.server.mcpserver import MCPServer

from receipt_extractor.backends import Backend
from receipt_extractor.config import get_default_backend, get_settings
from receipt_extractor.extractor import extract

mcp = MCPServer(
    "receipt-extractor",
    instructions="Extracts structured line items and totals from receipt OCR text.",
)


def _backend() -> Backend:
    return get_default_backend()


@mcp.tool()
def extract_receipt(ocr_text: str) -> dict[str, Any]:
    """Extract structured data from the raw OCR text of a shop/restaurant receipt.

    Pass the receipt text exactly as read by OCR (one printed line per line; do not
    clean up or reformat numbers). A locally hosted, fine-tuned Qwen2.5 model returns:

    - receipt: object with optional keys "items" (list of {name, quantity, unit_price,
      price}), "subtotal", "tax", "service_charge", "discount", "total", "cash", "change",
      "credit_card", "item_count". Values are strings copied verbatim from the receipt
      (e.g. "45,500"); keys absent from the receipt are omitted. null if extraction failed.
    - valid_json: whether the model output validated against the schema.
    - latency_ms: model inference time in milliseconds.
    - raw_output: the unparsed model output (only present when valid_json is false).
    """
    if not ocr_text.strip():
        raise ValueError("ocr_text must not be empty")
    result = extract(ocr_text, _backend(), max_retries=get_settings().max_retries)
    out: dict[str, Any] = {
        "receipt": result.receipt.to_compact_dict() if result.receipt else None,
        "valid_json": result.valid_json,
        "latency_ms": round(result.latency_s * 1000),
    }
    if not result.valid_json:
        out["raw_output"] = result.raw_output
    return out


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
