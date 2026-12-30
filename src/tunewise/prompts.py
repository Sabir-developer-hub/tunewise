"""The prompt: the same words for the base model, the fine-tuned model and Gemini."""

from __future__ import annotations

import json

from .schemas import SCHEMAS, field_list

SYSTEM = "You extract data from business documents. Reply with one JSON object and nothing else."


def user_message(doc_type: str, text: str) -> str:
    return (f"Extract these fields from the {SCHEMAS[doc_type]['name']} below as JSON: {field_list(doc_type)}.\n"
            "Use null for a field that is not in the document, YYYY-MM-DD for dates and plain numbers for amounts.\n\n"
            f"{text}")


def answer(label: dict) -> str:
    """The target text: compact JSON in schema order."""
    return json.dumps(label, ensure_ascii=False, separators=(", ", ": "))


def messages(doc: dict, shots: list[dict] | None = None) -> list[dict]:
    """Chat messages for one document, optionally preceded by solved examples."""
    msgs = [{"role": "system", "content": SYSTEM}]
    for s in shots or []:
        msgs.append({"role": "user", "content": user_message(s["type"], s["text"])})
        msgs.append({"role": "assistant", "content": answer(s["label"])})
    msgs.append({"role": "user", "content": user_message(doc["type"], doc["text"])})
    return msgs
