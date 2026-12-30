"""Field-level scoring of model output against the label.

Every expected field, including the ones whose label is null, is one scoring unit.
Invoice items are scored per item and per item field, matched by position, so a missing
item costs all of its fields and an extra item counts as invented.

Outcomes for a field:
  correct  - value matches (null expected and null/absent given counts as correct)
  wrong    - a value was given but it is not the expected one
  missed   - a value was expected but the output has null or nothing
  invented - null was expected but the output has a value
"""

from __future__ import annotations

import json
import re
from collections import Counter

from .schemas import SCHEMAS

OUTCOMES = ("correct", "wrong", "missed", "invented")


def parse_json(text: str) -> dict | None:
    """The first JSON object in the text, tolerating code fences and chatter around it."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    start = text.find("{")
    if start < 0:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def _empty(v) -> bool:
    return v is None or (isinstance(v, str) and v.strip().lower() in ("", "null", "none", "n/a"))


def _num(v) -> float | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        s = re.sub(r"[^\d.,\-]", "", v)
        if re.fullmatch(r"-?\d{1,3}(\.\d{3})*,\d{1,2}", s):
            s = s.replace(".", "").replace(",", ".")   # European 1.234,50
        else:
            s = s.replace(",", "")
        try:
            return float(s)
        except ValueError:
            return None
    return None


def _norm_str(v) -> str:
    return re.sub(r"\s+", " ", str(v)).strip().strip(".").casefold()


def same(kind: str, expected, got) -> bool:
    """Whether a non-empty given value matches a non-empty expected one."""
    if kind in ("num", "int"):
        g = _num(got)
        return g is not None and abs(g - float(expected)) < 0.006
    if kind in ("date", "time"):
        return isinstance(got, str) and got.strip() == expected
    return _norm_str(expected) == _norm_str(got)


def _outcome(kind: str, expected, got) -> str:
    if _empty(expected):
        return "correct" if _empty(got) else "invented"
    if _empty(got):
        return "missed"
    return "correct" if same(kind, expected, got) else "wrong"


def score_doc(doc_type: str, label: dict, output: str) -> dict:
    """{'valid_json': bool, 'fields': {name: outcome}, 'counts': Counter}."""
    pred = parse_json(output)
    fields: dict[str, str] = {}
    spec = SCHEMAS[doc_type]["fields"]
    for name, kind in spec.items():
        got = pred.get(name) if pred else None
        if isinstance(kind, dict):  # a list of items
            exp_items = label.get(name) or []
            got_items = got if isinstance(got, list) else []
            for i, exp in enumerate(exp_items):
                g = got_items[i] if i < len(got_items) and isinstance(got_items[i], dict) else {}
                for sub, sub_kind in kind.items():
                    fields[f"{name}[{i}].{sub}"] = _outcome(sub_kind, exp.get(sub), g.get(sub))
            for i in range(len(exp_items), len(got_items)):
                fields[f"{name}[{i}]"] = "invented"
        else:
            fields[name] = _outcome(kind, label.get(name), got)
    counts = Counter(fields.values())
    return {"valid_json": pred is not None, "fields": fields, "counts": counts,
            "exact": all(v == "correct" for v in fields.values())}


def summarize(scored: list[dict]) -> dict:
    """Totals over many scored documents."""
    total = Counter()
    for s in scored:
        total.update(s["counts"])
    n_fields = sum(total.values())
    n = len(scored)
    return {
        "docs": n,
        "valid_json": sum(s["valid_json"] for s in scored) / n if n else 0.0,
        "field_accuracy": total["correct"] / n_fields if n_fields else 0.0,
        "exact_docs": sum(s["exact"] for s in scored) / n if n else 0.0,
        **{k: total[k] for k in OUTCOMES},
    }
