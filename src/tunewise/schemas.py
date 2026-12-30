"""The four document types and their fields.

Every field has a kind, which decides how the scorer compares values:
str, date (YYYY-MM-DD), time (HH:MM), num (two decimals), int, or items (a list of
objects with their own fields).
"""

from __future__ import annotations

SCHEMAS: dict[str, dict] = {
    "invoice": {
        "name": "invoice",
        "fields": {
            "vendor": "str",
            "customer": "str",
            "invoice_number": "str",
            "invoice_date": "date",
            "due_date": "date",
            "currency": "str",
            "subtotal": "num",
            "tax": "num",
            "total": "num",
            "items": {"description": "str", "quantity": "int", "amount": "num"},
        },
        "hints": {"currency": "ISO code", "items": "list of {description, quantity, amount}"},
    },
    "receipt": {
        "name": "receipt",
        "fields": {
            "merchant": "str",
            "date": "date",
            "time": "time",
            "total": "num",
            "payment_method": "str",
            "card_last4": "str",
        },
        "hints": {"time": "HH:MM, 24-hour", "payment_method": "cash, card or mobile"},
    },
    "purchase_order": {
        "name": "purchase order",
        "fields": {
            "po_number": "str",
            "buyer": "str",
            "supplier": "str",
            "order_date": "date",
            "delivery_date": "date",
            "currency": "str",
            "total": "num",
        },
        "hints": {"currency": "ISO code"},
    },
    "shipping_notice": {
        "name": "shipping notice",
        "fields": {
            "tracking_number": "str",
            "carrier": "str",
            "ship_date": "date",
            "origin": "str",
            "destination": "str",
            "packages": "int",
            "weight_kg": "num",
        },
        "hints": {"origin": "city", "destination": "city"},
    },
}

DOC_TYPES = list(SCHEMAS)


def field_list(doc_type: str) -> str:
    """The field list as written in the prompt, e.g. 'vendor, currency (ISO code), ...'."""
    schema = SCHEMAS[doc_type]
    parts = []
    for name in schema["fields"]:
        hint = schema["hints"].get(name)
        parts.append(f"{name} ({hint})" if hint else name)
    return ", ".join(parts)
