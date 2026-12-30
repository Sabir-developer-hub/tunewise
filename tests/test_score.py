import json

from tunewise.score import parse_json, same, score_doc, summarize

LABEL = {"tracking_number": "1Z123", "carrier": "Atlas Courier", "ship_date": "2026-03-04",
         "origin": "Lisbon", "destination": "Porto", "packages": 2, "weight_kg": 12.5}


def out(**changes):
    d = dict(LABEL, **changes)
    return json.dumps({k: v for k, v in d.items() if v is not ...})


def test_parse_json_variants():
    assert parse_json('{"a": 1}') == {"a": 1}
    assert parse_json('Sure! ```json\n{"a": 1}\n``` done') == {"a": 1}
    assert parse_json('Here: {"a": {"b": 2}} and more {') == {"a": {"b": 2}}
    assert parse_json("no json") is None
    assert parse_json('{"a": ') is None
    assert parse_json("[1, 2]") is None


def test_same():
    assert same("num", 1234.5, "1,234.50") and same("num", 1234.5, "€1.234,50") and same("num", 1234.5, 1234.5)
    assert same("num", 1234.0, "1,234")
    assert not same("num", 1234.5, "1234.6") and not same("num", 1.0, True)
    assert same("str", "Atlas Courier", " atlas  courier. ")
    assert not same("date", "2026-03-04", "04.03.2026")
    assert same("int", 2, "2")


def test_outcomes():
    s = score_doc("shipping_notice", LABEL, out())
    assert s["exact"] and s["valid_json"] and s["counts"]["correct"] == 7
    s = score_doc("shipping_notice", LABEL, out(carrier="Falcon Parcel", origin=None, packages=...))
    assert s["fields"]["carrier"] == "wrong" and s["fields"]["origin"] == "missed"
    assert s["fields"]["packages"] == "missed" and not s["exact"]
    s = score_doc("shipping_notice", LABEL, "garbage")
    assert not s["valid_json"] and s["counts"]["missed"] == 7


def test_null_expected():
    label = {"merchant": "Daily Mart", "date": "2026-01-02", "time": "09:05", "total": 3.5,
             "payment_method": "cash", "card_last4": None}
    good = dict(label)
    assert score_doc("receipt", label, json.dumps(good))["exact"]
    good.pop("card_last4")
    assert score_doc("receipt", label, json.dumps(good))["exact"]
    bad = dict(label, card_last4="1234")
    assert score_doc("receipt", label, json.dumps(bad))["fields"]["card_last4"] == "invented"


def test_items_by_position():
    label = {"vendor": "A", "customer": "B", "invoice_number": "1", "invoice_date": "2026-01-01",
             "due_date": None, "currency": "USD", "subtotal": 3.0, "tax": None, "total": 3.0,
             "items": [{"description": "x", "quantity": 1, "amount": 1.0},
                       {"description": "y", "quantity": 1, "amount": 2.0}]}
    pred = dict(label, items=[{"description": "x", "quantity": 1, "amount": 1.0}])
    s = score_doc("invoice", label, json.dumps(pred))
    assert s["fields"]["items[1].amount"] == "missed" and s["fields"]["items[0].amount"] == "correct"
    pred = dict(label, items=label["items"] + [{"description": "z", "quantity": 1, "amount": 0.0}])
    s = score_doc("invoice", label, json.dumps(pred))
    assert s["fields"]["items[2]"] == "invented"


def test_summarize():
    a = score_doc("shipping_notice", LABEL, out())
    b = score_doc("shipping_notice", LABEL, "nope")
    t = summarize([a, b])
    assert t["docs"] == 2 and t["valid_json"] == 0.5 and t["field_accuracy"] == 0.5 and t["exact_docs"] == 0.5
