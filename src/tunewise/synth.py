"""Synthetic business documents with exact labels.

Each document is plain text written by one of several layouts (a labelled form, an email,
a table, a terse printout ...). The generator first draws the record, which is the label,
and then renders it, so labels are always right and no model is needed to make them.

Variation that the model has to see through: date formats, amount formats (including
European "1.234,50"), label synonyms, field order, distractor numbers (reference numbers,
phone numbers, unit prices, subtotals) and fields that are simply absent (label: null).

Layouts 0-3 of every type are used for training and testing. Layout 4 is never trained
on: the held-out split measures whether the model learned the task or the templates.
"""

from __future__ import annotations

import datetime as dt
import random

from .schemas import DOC_TYPES

N_LAYOUTS = 5
HELDOUT_LAYOUT = 4

# ---------------------------------------------------------------- vocabulary

_A = ["Alder", "Brook", "Cobalt", "Dune", "Ember", "Fern", "Granite", "Harbor", "Iris", "Juniper",
      "Kestrel", "Lumen", "Maple", "Nimbus", "Onyx", "Pine", "Quarry", "Ridge", "Sable", "Tidal",
      "Umber", "Vale", "Willow", "Yarrow", "Zephyr", "Copper", "Silver", "North", "Blue", "Red"]
_B = ["Supply", "Works", "Trading", "Labs", "Logistics", "Foods", "Textiles", "Electric", "Hardware",
      "Print", "Systems", "Outfitters", "Studio", "Partners", "Industries", "Tools", "Bakery", "Market"]
_C = ["Ltd", "LLC", "Inc.", "Co.", "GmbH", "Pvt Ltd", "", "", ""]
_SHOP = ["Corner", "Daily", "Fresh", "Green", "Sunny", "Urban", "Village", "Prime", "Golden", "Little"]
_SHOP_B = ["Mart", "Grocers", "Cafe", "Pharmacy", "Books", "Bakery", "Kitchen", "Hardware", "Deli"]
_ITEMS = ["Printer paper A4", "Steel bolts M8", "Cotton fabric roll", "LED panel 40W", "Office chair",
          "Shipping boxes (pack)", "Copper wire 2.5mm", "Safety gloves", "Laptop stand", "Ink cartridge",
          "Network cable 5m", "Cleaning service", "Website maintenance", "Consulting hours",
          "Packing tape", "Desk lamp", "Hand sanitizer 5L", "Paint, white 10L", "Wooden pallets",
          "Label printer", "Extension cord", "Storage rack", "Coffee beans 1kg", "Delivery fee"]
_CITIES = ["Lisbon", "Rotterdam", "Karachi", "Lahore", "Dubai", "Singapore", "Toronto", "Nairobi",
           "Istanbul", "Hamburg", "Osaka", "Chicago", "Melbourne", "Lyon", "Porto", "Gdansk",
           "Valencia", "Seoul", "Manila", "Cape Town", "Austin", "Denver", "Leeds", "Turin"]
_CARRIERS = ["SwiftLine Freight", "Bluewave Cargo", "Atlas Courier", "Northstar Express",
             "Meridian Shipping", "Falcon Parcel", "Orbit Logistics"]
_STREETS = ["Ridge Road", "Harbor Street", "Mill Lane", "Station Avenue", "Market Square", "Canal Way"]
_CURRENCIES = {"USD": "$", "EUR": "€", "GBP": "£", "PKR": "Rs", "AED": "AED", "CAD": "C$"}

# ---------------------------------------------------------------- formatting


def _company(r: random.Random) -> str:
    return " ".join(p for p in (r.choice(_A), r.choice(_B), r.choice(_C)) if p)


def _shop(r: random.Random) -> str:
    return f"{r.choice(_SHOP)} {r.choice(_SHOP_B)}"


def _date(r: random.Random) -> dt.date:
    return dt.date(2025, 1, 1) + dt.timedelta(days=r.randrange(0, 730))


_DATE_FORMATS = ["%Y-%m-%d", "%d %b %Y", "%B %d, %Y", "%d.%m.%Y", "%b %d %Y", "%d %B %Y"]


def fmt_date(d: dt.date, r: random.Random) -> str:
    s = d.strftime(r.choice(_DATE_FORMATS))
    # strftime pads days with a zero; people often don't
    if r.random() < 0.3:
        s = s.replace(" 0", " ")
    return s


def fmt_amount(x: float, cur: str, r: random.Random, symbol: bool = True) -> str:
    european = cur == "EUR" and r.random() < 0.5
    grouped = r.random() < 0.7
    s = f"{x:,.2f}" if grouped else f"{x:.2f}"
    if european:
        s = s.replace(",", "_").replace(".", ",").replace("_", ".")
    if not symbol:
        return s
    style = r.random()
    if style < 0.4:
        sym = _CURRENCIES[cur]
        return f"{sym}{s}" if len(sym) <= 2 and sym != "Rs" else f"{sym} {s}"
    if style < 0.7:
        return f"{cur} {s}"
    if style < 0.85:
        return f"{s} {cur}"
    return s


def _ref(r: random.Random) -> str:
    return f"{r.choice('ABCDEFGHJKLMNPRSTUVWXYZ')}{r.choice('ABCDEFGHJKLMNPRSTUVWXYZ')}-{r.randrange(1000, 99999)}"


def _phone(r: random.Random) -> str:
    return f"+{r.randrange(1, 99)} {r.randrange(100, 999)} {r.randrange(1000000, 9999999)}"


def _address(r: random.Random) -> str:
    return f"{r.randrange(1, 300)} {r.choice(_STREETS)}, {r.choice(_CITIES)}"


def _noise(r: random.Random, k: int) -> list[str]:
    pool = [f"Phone: {_phone(r)}", f"Ref: {_ref(r)}", f"Address: {_address(r)}", "Page 1 of 1",
            "Thank you for your business!", f"Account manager: desk {r.randrange(10, 99)}",
            "Please keep this document for your records.", f"Branch code {r.randrange(100, 999)}"]
    return r.sample(pool, k)


def _label(r: random.Random, *options: str) -> str:
    return r.choice(options)


# ---------------------------------------------------------------- invoices


def _invoice_record(r: random.Random) -> dict:
    cur = r.choice(list(_CURRENCIES))
    items = []
    for desc in r.sample(_ITEMS, r.randint(1, 4)):
        qty = r.choice([1, 1, 2, 3, 4, 5, 10, 12, 20, 25, 50])
        unit = round(r.uniform(2, 800 if qty < 5 else 60), 2)
        items.append({"description": desc, "quantity": qty, "unit_price": unit,
                      "amount": round(qty * unit, 2)})
    subtotal = round(sum(i["amount"] for i in items), 2)
    has_tax = r.random() < 0.8
    rate = r.choice([0.05, 0.08, 0.1, 0.13, 0.17, 0.2]) if has_tax else 0.0
    tax = round(subtotal * rate, 2) if has_tax else None
    d = _date(r)
    due = d + dt.timedelta(days=r.choice([7, 14, 30, 45, 60])) if r.random() < 0.75 else None
    return {
        "vendor": _company(r), "customer": _company(r),
        "invoice_number": r.choice([f"INV-{r.randrange(1000, 99999)}", f"{r.randrange(2025, 2027)}-{r.randrange(100, 9999):04d}",
                                    f"#{r.randrange(10000, 999999)}", f"IN{r.randrange(100000, 999999)}"]).lstrip("#"),
        "invoice_date": d, "due_date": due, "currency": cur,
        "subtotal": subtotal, "tax": tax, "total": round(subtotal + (tax or 0), 2),
        "_items": items, "_rate": rate,
    }


def _invoice_text(rec: dict, layout: int, r: random.Random) -> str:
    cur = rec["currency"]
    A = lambda x: fmt_amount(x, cur, r)  # noqa: E731
    D = lambda x: fmt_date(x, r)  # noqa: E731
    items = rec["_items"]
    rate_pct = f"{rec['_rate'] * 100:g}%"
    if layout == 0:  # classic labelled form with an item table
        lines = [rec["vendor"].upper(), _address(r), "", _label(r, "INVOICE", "TAX INVOICE", "Invoice"),
                 f"{_label(r, 'Invoice No', 'Invoice #', 'Invoice number')}: {rec['invoice_number']}",
                 f"{_label(r, 'Date', 'Invoice date', 'Issued')}: {D(rec['invoice_date'])}"]
        if rec["due_date"]:
            lines.append(f"{_label(r, 'Due date', 'Payment due', 'Due')}: {D(rec['due_date'])}")
        lines += ["", f"{_label(r, 'Bill to', 'Customer', 'Billed to')}: {rec['customer']}", "",
                  "Description | Qty | Unit price | Amount"]
        lines += [f"{i['description']} | {i['quantity']} | {A(i['unit_price'])} | {A(i['amount'])}" for i in items]
        lines += ["", f"Subtotal: {A(rec['subtotal'])}"]
        if rec["tax"] is not None:
            lines.append(f"{_label(r, 'Tax', 'VAT', 'Sales tax', 'GST')} ({rate_pct}): {A(rec['tax'])}")
        lines.append(f"{_label(r, 'Total', 'Total due', 'Amount due', 'TOTAL')}: {A(rec['total'])}")
        lines += _noise(r, r.randint(0, 2))
        return "\n".join(lines)
    if layout == 1:  # an email
        greet = _label(r, "Hi", "Hello", "Dear")
        body = [f"Subject: {_label(r, 'Invoice', 'Your invoice', 'Billing')} {rec['invoice_number']} from {rec['vendor']}", "",
                f"{greet} {rec['customer']} team,", "",
                f"Please find our invoice {rec['invoice_number']} dated {D(rec['invoice_date'])} below."]
        for i in items:
            body.append(f"- {i['description']}: {i['quantity']} x {A(i['unit_price'])} = {A(i['amount'])}")
        tax = f", plus {_label(r, 'tax', 'VAT')} of {A(rec['tax'])}" if rec["tax"] is not None else ""
        body.append(f"That comes to {A(rec['subtotal'])}{tax}, so the total is {A(rec['total'])}.")
        if rec["due_date"]:
            body.append(f"Payment is due by {D(rec['due_date'])}.")
        body += ["", _label(r, "Best regards,", "Thanks,", "Kind regards,"), rec["vendor"], _phone(r)]
        return "\n".join(body)
    if layout == 2:  # terse key=value printout, keys in random order
        head = [f"INVOICE_NO={rec['invoice_number']}", f"DATE={D(rec['invoice_date'])}",
                f"SELLER={rec['vendor']}", f"BUYER={rec['customer']}", f"CURRENCY={cur}"]
        if rec["due_date"]:
            head.append(f"DUE={D(rec['due_date'])}")
        r.shuffle(head)
        lines = head + [f"LINE {n}: {i['description']}; QTY {i['quantity']}; PRICE {fmt_amount(i['unit_price'], cur, r, False)}; "
                        f"LINE_TOTAL {fmt_amount(i['amount'], cur, r, False)}" for n, i in enumerate(items, 1)]
        lines.append(f"NET={fmt_amount(rec['subtotal'], cur, r, False)}")
        if rec["tax"] is not None:
            lines.append(f"TAX={fmt_amount(rec['tax'], cur, r, False)}")
        lines.append(f"GROSS={fmt_amount(rec['total'], cur, r, False)}")
        return "\n".join(lines + _noise(r, r.randint(0, 1)))
    if layout == 3:  # two-column layout flattened by a PDF-to-text step
        lines = [f"{rec['vendor']}          {_label(r, 'Invoice', 'INVOICE')} {rec['invoice_number']}",
                 f"{_address(r)}          {D(rec['invoice_date'])}",
                 f"Sold to: {rec['customer']}"]
        if rec["due_date"]:
            lines.append(f"Terms: due {D(rec['due_date'])}")
        lines.append(f"Amounts in {cur}")
        for i in items:
            lines.append(f"{i['quantity']:>4}  {i['description']:<24} {fmt_amount(i['unit_price'], cur, r, False):>10} {fmt_amount(i['amount'], cur, r, False):>10}")
        lines.append(f"{'Sub-total':>40} {fmt_amount(rec['subtotal'], cur, r, False):>10}")
        if rec["tax"] is not None:
            lines.append(f"{'Tax ' + rate_pct:>40} {fmt_amount(rec['tax'], cur, r, False):>10}")
        lines.append(f"{'Balance due':>40} {fmt_amount(rec['total'], cur, r, False):>10}")
        return "\n".join(lines + _noise(r, r.randint(0, 2)))
    # layout 4 (held out): a paragraph of prose with the items in a sentence
    parts = [f"{rec['vendor']} issued invoice {rec['invoice_number']} to {rec['customer']} on {D(rec['invoice_date'])}."]
    things = "; ".join(f"{i['quantity']} of {i['description']} for {A(i['amount'])}" for i in items)
    parts.append(f"It covers {things}.")
    if rec["tax"] is not None:
        parts.append(f"Before tax the sum is {A(rec['subtotal'])}; tax adds {A(rec['tax'])}, giving {A(rec['total'])} in total.")
    else:
        parts.append(f"No tax applies; the amount owed is {A(rec['total'])} (subtotal {A(rec['subtotal'])}).")
    parts.append(f"All amounts are in {cur}.")
    if rec["due_date"]:
        parts.append(f"Please pay by {D(rec['due_date'])}.")
    parts.append(f"Questions: {_phone(r)}.")
    return " ".join(parts)


# ---------------------------------------------------------------- receipts


def _receipt_record(r: random.Random) -> dict:
    method = r.choice(["card", "card", "cash", "mobile"])
    return {
        "merchant": _shop(r), "date": _date(r),
        "time": f"{r.randrange(7, 23):02d}:{r.randrange(0, 60):02d}",
        "total": round(r.uniform(1.5, 250), 2), "payment_method": method,
        "card_last4": f"{r.randrange(0, 10000):04d}" if method == "card" else None,
        "_cur": r.choice(["USD", "EUR", "GBP", "PKR"]),
    }


def _receipt_text(rec: dict, layout: int, r: random.Random) -> str:
    cur = rec["_cur"]
    A = lambda x: fmt_amount(x, cur, r)  # noqa: E731
    hh, mm = map(int, rec["time"].split(":"))
    t24 = rec["time"]
    t12 = f"{(hh - 1) % 12 + 1}:{mm:02d} {'PM' if hh >= 12 else 'AM'}"
    tm = t12 if r.random() < 0.4 else t24
    n_items = r.randint(1, 4)
    # split the total over a few items so the item prices are distractors
    cuts = sorted(round(r.uniform(0, rec["total"]), 2) for _ in range(n_items - 1))
    prices = [round(b - a, 2) for a, b in zip([0.0] + cuts, cuts + [rec["total"]])]
    prices[-1] = round(rec["total"] - sum(prices[:-1]), 2)
    names = r.sample(["Milk", "Bread", "Coffee", "Notebook", "Batteries", "Apples", "Tea", "Pen set",
                      "Soap", "Rice 5kg", "Juice", "Sandwich", "Pastry", "Water"], n_items)
    if rec["payment_method"] == "card":
        pay = r.choice([f"VISA **** {rec['card_last4']}", f"Card ending {rec['card_last4']}",
                        f"MASTERCARD XXXX{rec['card_last4']}", f"Debit card ...{rec['card_last4']}"])
    elif rec["payment_method"] == "cash":
        pay = r.choice(["CASH", "Paid cash", "Cash"])
    else:
        pay = r.choice(["Mobile wallet", "Paid by phone (NFC)", "MOBILE PAY", "QR payment"])
    if layout == 0:
        lines = [rec["merchant"].upper(), _address(r), f"{fmt_date(rec['date'], r)}  {tm}", ""]
        lines += [f"{n:<16}{A(p):>12}" for n, p in zip(names, prices)]
        lines += ["", f"{_label(r, 'TOTAL', 'Total', 'AMOUNT')}{A(rec['total']):>16}", pay, _label(r, "THANK YOU", "Come again!", "")]
        return "\n".join(lines)
    if layout == 1:
        lines = [f"Receipt from {rec['merchant']}", f"Date: {fmt_date(rec['date'], r)}", f"Time: {tm}"]
        lines += [f"  {n} ... {A(p)}" for n, p in zip(names, prices)]
        lines += [f"Paid: {A(rec['total'])}", f"Payment: {pay}", f"Txn {r.randrange(100000, 999999)}"]
        return "\n".join(lines)
    if layout == 2:
        cash_given = rec["total"] + r.choice([0.5, 1, 5, 10, 20])
        lines = [f"*** {rec['merchant']} ***", f"{t24 if tm == t24 else t12} {fmt_date(rec['date'], r)}",
                 f"Items: {n_items}"]
        lines += [f"{n} {fmt_amount(p, cur, r, False)}" for n, p in zip(names, prices)]
        lines.append(f"SUM {fmt_amount(rec['total'], cur, r, False)} {cur}")
        if rec["payment_method"] == "cash":
            lines += [f"TENDERED {fmt_amount(cash_given, cur, r, False)}", f"CHANGE {fmt_amount(cash_given - rec['total'], cur, r, False)}"]
        lines.append(pay)
        return "\n".join(lines + _noise(r, 1))
    if layout == 3:
        return "\n".join([f"{rec['merchant']} | {fmt_date(rec['date'], r)} | {tm}",
                          " | ".join(f"{n} {A(p)}" for n, p in zip(names, prices)),
                          f"Total {A(rec['total'])} | {pay}", f"Store #{r.randrange(10, 999)}"])
    how = {"card": f"your card ending in {rec['card_last4']}", "cash": "cash",
           "mobile": r.choice(["your phone", "a mobile wallet"])}[rec["payment_method"]]
    return (f"Thanks for shopping at {rec['merchant']}! On {fmt_date(rec['date'], r)} at {tm} you bought "
            f"{', '.join(names)} and paid {A(rec['total'])} with {how}. Keep this message as your receipt.")


# ---------------------------------------------------------------- purchase orders


def _po_record(r: random.Random) -> dict:
    d = _date(r)
    return {
        "po_number": r.choice([f"PO-{r.randrange(1000, 99999)}", f"PO{r.randrange(100000, 999999)}",
                               f"{r.randrange(4500000000, 4599999999)}"]),
        "buyer": _company(r), "supplier": _company(r), "order_date": d,
        "delivery_date": d + dt.timedelta(days=r.randrange(3, 60)) if r.random() < 0.7 else None,
        "currency": r.choice(list(_CURRENCIES)),
        "total": round(r.uniform(100, 50000), 2),
    }


def _po_text(rec: dict, layout: int, r: random.Random) -> str:
    cur = rec["currency"]
    A = lambda x: fmt_amount(x, cur, r)  # noqa: E731
    D = lambda x: fmt_date(x, r)  # noqa: E731
    deliv = rec["delivery_date"]
    if layout == 0:
        lines = [_label(r, "PURCHASE ORDER", "Purchase Order"), f"PO number: {rec['po_number']}",
                 f"Order date: {D(rec['order_date'])}", f"Buyer: {rec['buyer']}", f"Supplier: {rec['supplier']}"]
        if deliv:
            lines.append(f"{_label(r, 'Deliver by', 'Delivery date', 'Required by')}: {D(deliv)}")
        lines.append(f"Order total: {A(rec['total'])}")
        return "\n".join(lines + _noise(r, r.randint(1, 2)))
    if layout == 1:
        when = f" Please deliver by {D(deliv)}." if deliv else ""
        return "\n".join([f"To: {rec['supplier']}", f"From: {rec['buyer']} purchasing", f"Subject: Order {rec['po_number']}", "",
                          f"We are placing order {rec['po_number']} today, {D(rec['order_date'])}, for a total of {A(rec['total'])}.{when}",
                          "Please confirm receipt.", _phone(r)])
    if layout == 2:
        fields = [f"po={rec['po_number']}", f"buyer={rec['buyer']}", f"vendor={rec['supplier']}",
                  f"ordered={D(rec['order_date'])}", f"value={fmt_amount(rec['total'], cur, r, False)}", f"ccy={cur}"]
        if deliv:
            fields.append(f"eta={D(deliv)}")
        r.shuffle(fields)
        return "\n".join(fields + [f"approved_by=desk-{r.randrange(10, 99)}"])
    if layout == 3:
        lines = [f"{rec['buyer']}                     PO {rec['po_number']}",
                 f"Vendor: {rec['supplier']}      Date {D(rec['order_date'])}",
                 f"Qty {r.randrange(1, 500)}   Item code {_ref(r)}",
                 f"{'Total ' + cur:>36} {fmt_amount(rec['total'], cur, r, False)}"]
        if deliv:
            lines.insert(2, f"Ship no later than {D(deliv)}")
        return "\n".join(lines)
    when = f", with delivery expected on {D(deliv)}" if deliv else ""
    return (f"On {D(rec['order_date'])}, {rec['buyer']} ordered goods worth {A(rec['total'])} from "
            f"{rec['supplier']} under purchase order {rec['po_number']}{when}. Contact {_phone(r)} with questions.")


# ---------------------------------------------------------------- shipping notices


def _ship_record(r: random.Random) -> dict:
    o, dest = r.sample(_CITIES, 2)
    return {
        "tracking_number": r.choice([f"{r.randrange(10**11, 10**12)}", f"1Z{r.randrange(10**15, 10**16)}",
                                     f"{r.choice('ABCDEFGHJKLMNPRSTUVWXYZ')}{r.choice('ABCDEFGHJKLMNPRSTUVWXYZ')}{r.randrange(10**8, 10**9)}XX"]),
        "carrier": r.choice(_CARRIERS), "ship_date": _date(r), "origin": o, "destination": dest,
        "packages": r.choice([1, 1, 1, 2, 2, 3, 4, 6, 10]),
        "weight_kg": round(r.uniform(0.2, 900), 1),
    }


def _ship_text(rec: dict, layout: int, r: random.Random) -> str:
    D = lambda x: fmt_date(x, r)  # noqa: E731
    kg = rec["weight_kg"]
    w = f"{kg:g} kg" if r.random() < 0.6 else f"{kg:g}kg"
    if layout == 0:
        return "\n".join([_label(r, "SHIPPING NOTICE", "Advance Shipping Notice", "Dispatch note"),
                          f"Carrier: {rec['carrier']}", f"Tracking: {rec['tracking_number']}",
                          f"Shipped: {D(rec['ship_date'])}", f"From: {rec['origin']}", f"To: {rec['destination']}",
                          f"Packages: {rec['packages']}", f"Gross weight: {w}"] + _noise(r, r.randint(0, 2)))
    if layout == 1:
        return "\n".join([f"Subject: Your shipment is on its way ({rec['tracking_number']})", "",
                          f"Good news: {rec['packages']} package{'s' if rec['packages'] > 1 else ''} left {rec['origin']} on "
                          f"{D(rec['ship_date'])} with {rec['carrier']}, headed for {rec['destination']}.",
                          f"Total weight is {w}. Track it with number {rec['tracking_number']}.",
                          f"Order ref {_ref(r)}"])
    if layout == 2:
        fields = [f"TRK {rec['tracking_number']}", f"CARRIER {rec['carrier'].upper()}", f"SHIPDATE {D(rec['ship_date'])}",
                  f"ORIG {rec['origin'].upper()}", f"DEST {rec['destination'].upper()}", f"PCS {rec['packages']}", f"WT {w}"]
        r.shuffle(fields)
        return "\n".join(fields + [f"PHONE {_phone(r)}"])
    if layout == 3:
        return "\n".join([f"{rec['carrier']}       {D(rec['ship_date'])}",
                          f"{rec['origin']}  ->  {rec['destination']}",
                          f"{rec['packages']} pc / {w} / dims {r.randrange(20, 120)}x{r.randrange(20, 80)}x{r.randrange(10, 60)} cm",
                          f"AWB {rec['tracking_number']}"])
    return (f"{rec['carrier']} picked up {rec['packages']} parcel(s) weighing {w} in {rec['origin']} on "
            f"{D(rec['ship_date'])}. They are travelling to {rec['destination']}; the tracking code is "
            f"{rec['tracking_number']}.")


# ---------------------------------------------------------------- public API

_RECORD = {"invoice": _invoice_record, "receipt": _receipt_record,
           "purchase_order": _po_record, "shipping_notice": _ship_record}
_TEXT = {"invoice": _invoice_text, "receipt": _receipt_text,
         "purchase_order": _po_text, "shipping_notice": _ship_text}


def label_of(doc_type: str, rec: dict) -> dict:
    """The public label: private keys dropped, dates as ISO strings, items trimmed."""
    out = {}
    for k, v in rec.items():
        if k.startswith("_"):
            continue
        out[k] = v.isoformat() if isinstance(v, dt.date) else v
    if doc_type == "invoice":
        out["items"] = [{"description": i["description"], "quantity": i["quantity"], "amount": i["amount"]}
                        for i in rec["_items"]]
    return out


def make_doc(doc_type: str, layout: int, seed: int) -> dict:
    """One document: {id, type, layout, text, label}. Deterministic in (type, layout, seed)."""
    r = random.Random(f"{doc_type}/{layout}/{seed}")
    rec = _RECORD[doc_type](r)
    text = _TEXT[doc_type](rec, layout, r)
    return {"id": f"{doc_type}-{layout}-{seed}", "type": doc_type, "layout": layout,
            "text": text, "label": label_of(doc_type, rec)}


# Seeds are disjoint between splits, so no document appears in two of them.
SPLITS = {
    "train": (0, 100_000),
    "val": (100_000, 200_000),
    "test": (200_000, 300_000),
    "heldout": (300_000, 400_000),
}


def make_split(split: str, n: int) -> list[dict]:
    """n documents, balanced over types; 'heldout' uses only the held-out layout."""
    lo, _ = SPLITS[split]
    docs = []
    for k in range(n):
        doc_type = DOC_TYPES[k % len(DOC_TYPES)]
        if split == "heldout":
            layout = HELDOUT_LAYOUT
        else:
            layout = (k // len(DOC_TYPES)) % HELDOUT_LAYOUT
        docs.append(make_doc(doc_type, layout, lo + k))
    return docs
