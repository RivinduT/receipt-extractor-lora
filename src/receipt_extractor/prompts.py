"""Prompt shared by training data, local inference and hosted baselines."""

SYSTEM_PROMPT = """You extract structured data from receipt OCR text.
Return only a JSON object with these keys (omit any key that is not on the receipt):
- "items": list of line items, each with optional "name", "quantity", "unit_price", "price"
- "subtotal", "tax", "service_charge", "discount", "total",
  "cash", "change", "credit_card", "item_count"
Copy every value exactly as printed on the receipt, including separators like "45,500".
Do not invent values. Output JSON only, no markdown."""


def user_prompt(ocr_text: str) -> str:
    return f"Receipt OCR text:\n{ocr_text}"


def build_messages(ocr_text: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt(ocr_text)},
    ]
