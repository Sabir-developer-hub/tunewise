import datetime as dt
import json
import re

import pytest

from tunewise import prompts, synth
from tunewise.schemas import DOC_TYPES, SCHEMAS
from tunewise.score import score_doc


def test_deterministic():
    assert synth.make_doc("invoice", 2, 7) == synth.make_doc("invoice", 2, 7)
    assert synth.make_doc("invoice", 2, 7) != synth.make_doc("invoice", 2, 8)


def test_splits_are_disjoint_and_balanced():
    ids = {}
    for split in synth.SPLITS:
        docs = synth.make_split(split, 40)
        assert [d["type"] for d in docs[:4]] == DOC_TYPES
        for d in docs:
            assert d["id"] not in ids, f"{d['id']} in {split} and {ids[d['id']]}"
            ids[d["id"]] = split
    assert {d["layout"] for d in synth.make_split("heldout", 20)} == {synth.HELDOUT_LAYOUT}
    assert synth.HELDOUT_LAYOUT not in {d["layout"] for d in synth.make_split("train", 400)}
    assert {d["layout"] for d in synth.make_split("train", 400)} == {0, 1, 2, 3}


ALL = [(t, layout, seed) for t in DOC_TYPES for layout in range(synth.N_LAYOUTS) for seed in range(25)]


@pytest.mark.parametrize("doc_type,layout,seed", ALL)
def test_label_shape_and_text(doc_type, layout, seed):
    d = synth.make_doc(doc_type, layout, seed)
    spec = SCHEMAS[doc_type]["fields"]
    assert list(d["label"]) == list(spec), "label keys must follow schema order"
    for name, kind in spec.items():
        v = d["label"][name]
        if v is None:
            continue
        if kind == "date":
            dt.date.fromisoformat(v)
        elif kind == "time":
            assert re.fullmatch(r"\d\d:\d\d", v)
        elif kind == "num":
            assert isinstance(v, float) and round(v, 2) == v
        elif kind == "int":
            assert isinstance(v, int)
        elif isinstance(kind, dict):
            assert v and all(list(i) == list(kind) for i in v)
        else:
            assert isinstance(v, str) and v
    # every string value can be found in the text (case-insensitively), so it is extractable
    low = d["text"].lower()
    for name, kind in spec.items():
        v = d["label"][name]
        if kind == "str" and v and name not in ("currency", "payment_method"):
            assert v.lower() in low, f"{name}={v!r} not in text"
    # the label scores perfectly against itself
    assert score_doc(doc_type, d["label"], prompts.answer(d["label"]))["exact"]


def test_invoice_arithmetic():
    for seed in range(200):
        lab = synth.make_doc("invoice", seed % 5, seed)["label"]
        assert abs(sum(i["amount"] for i in lab["items"]) - lab["subtotal"]) < 0.006
        assert abs(lab["subtotal"] + (lab["tax"] or 0) - lab["total"]) < 0.006


def test_nulls_occur():
    labels = [synth.make_doc(t, s % 4, s)["label"] for t in DOC_TYPES for s in range(200)]
    assert any(lab.get("due_date") is None for lab in labels if "due_date" in lab)
    assert any(lab.get("tax") is None for lab in labels if "tax" in lab)
    assert any(lab.get("card_last4") is None for lab in labels if "card_last4" in lab)
    assert any(lab.get("delivery_date") is None for lab in labels if "delivery_date" in lab)


def test_prompt_contains_fields_and_text():
    d = synth.make_doc("shipping_notice", 0, 1)
    msgs = prompts.messages(d)
    assert msgs[0]["role"] == "system" and msgs[-1]["role"] == "user"
    assert "tracking_number" in msgs[-1]["content"] and d["text"] in msgs[-1]["content"]
    shot = synth.make_doc("shipping_notice", 1, 2)
    msgs = prompts.messages(d, [shot])
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert json.loads(msgs[2]["content"]) == shot["label"]
