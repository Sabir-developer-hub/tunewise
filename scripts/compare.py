"""Compare runs side by side, as Markdown tables.

    python scripts/compare.py evals/runs/base-1shot evals/runs/lora-r16 evals/runs/gemini-3.1-flash-lite \
        --labels "base 1-shot,fine-tuned,Gemini" --out evals/compare.md

Each run directory holds one predictions file per split (test.jsonl, heldout.jsonl). For each split,
only the documents that every run answered are compared, so a run that stopped early does not
shift the others' scores. Tables: overall, outcomes, per document type, per field (line items are
pooled by item field), and per layout.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter, defaultdict

from tunewise import score, synth


def read(path: str) -> dict[str, dict]:
    with open(path, encoding="utf-8") as f:
        return {r["id"]: r for r in (json.loads(x) for x in f if x.strip())}


def docs_for(split: str, ids: set[str]) -> dict[str, dict]:
    n = max(int(i.rsplit("-", 1)[1]) for i in ids) - synth.SPLITS[split][0] + 1
    return {d["id"]: d for d in synth.make_split(split, n) if d["id"] in ids}


def pct(c: Counter) -> str:
    n = sum(c.values())
    return f"{c['correct'] / n:.1%}" if n else "-"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--labels")
    ap.add_argument("--splits", default="test,heldout")
    ap.add_argument("--out")
    a = ap.parse_args()
    labels = a.labels.split(",") if a.labels else [os.path.basename(r.rstrip("/\\")) for r in a.runs]
    lines: list[str] = []

    def table(title: str, header: list[str], rows: list[list[str]]) -> None:
        lines.extend([f"### {title}", "", "| " + " | ".join(header) + " |",
                      "|" + "---|" * len(header)])
        lines.extend("| " + " | ".join(r) + " |" for r in rows)
        lines.append("")

    for split in a.splits.split(","):
        preds = [read(os.path.join(r, f"{split}.jsonl")) for r in a.runs]
        ids = set.intersection(*(set(p) for p in preds))
        if not ids:
            continue
        docs = docs_for(split, ids)
        overall, fields, types, layouts, valid, exact = ([defaultdict(Counter) for _ in a.runs] for _ in range(6))
        secs: list[list[float]] = [[] for _ in a.runs]
        for k, p in enumerate(preds):
            for i in sorted(ids):
                d, r = docs[i], p[i]
                s = score.score_doc(d["type"], d["label"], r["output"])
                overall[k]["all"].update(s["counts"])
                types[k][d["type"]].update(s["counts"])
                layouts[k][f"layout {d['layout']}"].update(s["counts"])
                for name, outcome in s["fields"].items():
                    name = re.sub(r"\[\d+\]", "[]", name)
                    fields[k][f"{d['type']}.{name}"][outcome] += 1
                valid[k]["all"]["valid"] += s["valid_json"]
                exact[k]["all"]["exact"] += s["exact"]
                secs[k].append(r["seconds"])
        n = len(ids)
        lines.extend([f"## {split} ({n} documents)", ""])
        table("Overall", ["run", "fields correct", "documents fully correct", "valid JSON", "seconds per doc"],
              [[labels[k], pct(overall[k]["all"]), f"{exact[k]['all']['exact'] / n:.0%}",
                f"{valid[k]['all']['valid'] / n:.0%}", f"{sum(secs[k]) / n:.2f}"] for k in range(len(a.runs))])
        table("Outcomes (field counts)", ["run", "correct", "wrong", "missed", "invented"],
              [[labels[k]] + [str(overall[k]["all"][o]) for o in ("correct", "wrong", "missed", "invented")]
               for k in range(len(a.runs))])
        for title, groups in (("Per document type", types), ("Per layout", layouts)):
            keys = sorted(set().union(*(g.keys() for g in groups)))
            table(title, ["group"] + labels, [[g] + [pct(groups[k][g]) for k in range(len(a.runs))] for g in keys])
        keys = sorted(set().union(*(g.keys() for g in fields)))
        keys = [f for f in keys if not f.endswith("[]")]  # extra items are counted in Outcomes
        table("Per field", ["field"] + labels, [[f"`{f}`"] + [pct(fields[k][f]) for k in range(len(a.runs))]
                                               for f in keys])
    text = "\n".join(lines)
    print(text)
    if a.out:
        with open(a.out, "w", encoding="utf-8", newline="\n") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
