"""tunewise command line.

  tunewise data    --split test --n 200 [--out FILE]      write documents as JSONL
  tunewise show    --split test --index 0                 print one prompt and its answer
  tunewise predict --model M --split test --n 200 --out RUN.jsonl [--shots 1]
  tunewise score   RUN.jsonl [RUN2.jsonl ...]             accuracy per run, type and layout
  tunewise train   --out checkpoints/NAME [--method lora|full --rank 16 --epochs 2 ...]
  tunewise export  checkpoints/NAME/best.pt models/NAME   merge the adapter, save a model directory

--model for predict: a Hugging Face name or directory, a checkpoint (.pt),
gemini:MODEL (needs GEMINI_API_KEY) or tokenwise:URL (a running `tokenwise serve`).

A checkpoint (checkpoints/NAME/best.pt) can be passed to predict as --model.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

from . import prompts, score, synth
from .schemas import DOC_TYPES


def _shots(doc_type: str, k: int) -> list[dict]:
    """k solved training examples of the same type, from different layouts."""
    out, seed = [], synth.SPLITS["train"][1] - 1000  # top of the train range, away from training data
    for layout in range(k):
        out.append(synth.make_doc(doc_type, layout % synth.HELDOUT_LAYOUT, seed + layout))
    return out


def cmd_data(a) -> None:
    docs = synth.make_split(a.split, a.n)
    f = open(a.out, "w", encoding="utf-8", newline="\n") if a.out else sys.stdout
    for d in docs:
        f.write(json.dumps(d, ensure_ascii=False) + "\n")
    if a.out:
        f.close()
        print(f"wrote {len(docs)} documents to {a.out}", file=sys.stderr)


def cmd_show(a) -> None:
    d = synth.make_split(a.split, a.index + 1)[a.index]
    for m in prompts.messages(d):
        print(f"--- {m['role']}\n{m['content']}")
    print(f"--- answer\n{prompts.answer(d['label'])}")


def _read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def cmd_predict(a) -> None:
    from . import infer

    docs = synth.make_split(a.split, a.n)
    done = {}
    if os.path.exists(a.out):  # resume
        done = {r["id"]: r for r in _read_jsonl(a.out)}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    todo = [d for d in docs if d["id"] not in done]
    if a.model.startswith(("gemini:", "tokenwise:")):
        from . import api
        kind, target = a.model.split(":", 1)
        with open(a.out, "a", encoding="utf-8", newline="\n") as f:
            for i, d in enumerate(todo):
                msgs = prompts.messages(d, _shots(d["type"], a.shots))
                if kind == "gemini":
                    r = api.gemini_generate(target, msgs)
                else:  # tokenwise:http://127.0.0.1:8090/v1
                    r = api.openai_generate(target, "local", msgs, a.max_new_tokens)
                row = {"id": d["id"], "split": a.split, "model": a.model, "shots": a.shots, **r}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                sc = score.score_doc(d["type"], d["label"], r["output"])
                print(f"[{len(done) + i + 1}/{len(docs)}] {d['id']}: {sc['counts']['correct']}/"
                      f"{sum(sc['counts'].values())} fields, {r['seconds']:.1f}s", file=sys.stderr)
        return
    lm, tok = infer.load(a.model)
    with open(a.out, "a", encoding="utf-8", newline="\n") as f:
        for s in range(0, len(todo), a.batch):
            chunk = todo[s:s + a.batch]
            results = infer.generate_batch(lm, tok, [prompts.messages(d, _shots(d["type"], a.shots)) for d in chunk],
                                           a.max_new_tokens)
            for d, r in zip(chunk, results):
                row = {"id": d["id"], "split": a.split, "model": a.model, "shots": a.shots, "batch": a.batch, **r}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                sc = score.score_doc(d["type"], d["label"], r["output"])
                print(f"[{len(done) + s + chunk.index(d) + 1}/{len(docs)}] {d['id']}: {sc['counts']['correct']}/"
                      f"{sum(sc['counts'].values())} fields, {r['gen_tokens']} tokens", file=sys.stderr)
            f.flush()


def score_run(path: str) -> dict:
    """Scores for one predictions file: overall, per type and per layout."""
    rows = _read_jsonl(path)
    by_split: dict[str, dict] = {}
    for split in {r["split"] for r in rows}:
        n = max(int(r["id"].rsplit("-", 1)[1]) for r in rows if r["split"] == split) - synth.SPLITS[split][0] + 1
        by_split[split] = {d["id"]: d for d in synth.make_split(split, n)}
    scored, groups = [], defaultdict(list)
    for r in rows:
        d = by_split[r["split"]][r["id"]]
        s = score.score_doc(d["type"], d["label"], r["output"])
        scored.append(s)
        groups[f"type:{d['type']}"].append(s)
        groups[f"layout:{d['layout']}"].append(s)
    secs = [r["seconds"] for r in rows]
    out = {"run": path, "overall": score.summarize(scored),
           "groups": {k: score.summarize(v) for k, v in sorted(groups.items())},
           "seconds_per_doc": sum(secs) / len(secs) if secs else 0.0,
           "gen_tokens_per_doc": sum(r["gen_tokens"] for r in rows) / len(rows) if rows else 0.0}
    costs = [r.get("cost_usd") for r in rows]
    if rows and all(c is not None for c in costs):
        out["cost_per_doc_usd"] = sum(costs) / len(costs)
    return out


def cmd_score(a) -> None:
    for path in a.runs:
        s = score_run(path)
        o = s["overall"]
        print(f"{path}: {o['docs']} docs, field accuracy {o['field_accuracy']:.1%}, exact docs {o['exact_docs']:.1%}, "
              f"valid JSON {o['valid_json']:.1%}, {s['seconds_per_doc']:.2f}s/doc")
        print(f"  correct {o['correct']}, wrong {o['wrong']}, missed {o['missed']}, invented {o['invented']}")
        for k, g in s["groups"].items():
            print(f"  {k:<22} {g['field_accuracy']:6.1%} fields  {g['exact_docs']:6.1%} exact  ({g['docs']} docs)")
        if a.write:
            out = os.path.splitext(path)[0] + ".scores.json"
            with open(out, "w", encoding="utf-8", newline="\n") as f:
                json.dump(s, f, indent=2)
                f.write("\n")


def cmd_export(a) -> None:
    """Merges a checkpoint into its base model and saves an ordinary model directory."""
    from transformers import AutoTokenizer

    from .train import load_adapter
    lm = load_adapter(a.checkpoint)
    tok = AutoTokenizer.from_pretrained(lm.name_or_path, local_files_only=True)
    lm.save_pretrained(a.out, safe_serialization=True)
    tok.save_pretrained(a.out)
    print(f"saved merged model to {a.out}")


def cmd_train(a) -> None:
    from .train import Config, train

    cfg = Config(out=a.out, method=a.method, n_train=a.n_train, n_val=a.n_val, epochs=a.epochs,
                 batch_size=a.batch_size, micro_batch=a.micro_batch, lr=a.lr, rank=a.rank, alpha=a.alpha,
                 dropout=a.dropout, eval_every=a.eval_every, save_every=a.eval_every, seed=a.seed,
                 threads=a.threads)
    if a.targets:
        cfg.targets = tuple(a.targets.split(","))
    state = train(cfg, log=lambda s: print(s, flush=True))
    print(f"done: {state['step']} steps in {state['seconds'] / 60:.1f} min, best val loss "
          f"{state['best_val']:.4f} at step {state['best_step']}")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="tunewise")
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("data")
    d.add_argument("--split", choices=list(synth.SPLITS), default="train")
    d.add_argument("--n", type=int, default=len(DOC_TYPES) * 25)
    d.add_argument("--out")
    s = sub.add_parser("show")
    s.add_argument("--split", choices=list(synth.SPLITS), default="train")
    s.add_argument("--index", type=int, default=0)
    pr = sub.add_parser("predict")
    pr.add_argument("--model", default="HuggingFaceTB/SmolLM2-135M-Instruct")
    pr.add_argument("--split", choices=list(synth.SPLITS), default="test")
    pr.add_argument("--n", type=int, default=200)
    pr.add_argument("--shots", type=int, default=0)
    pr.add_argument("--max-new-tokens", type=int, default=320)
    pr.add_argument("--batch", type=int, default=8, help="documents decoded together")
    pr.add_argument("--out", required=True)
    sc = sub.add_parser("score")
    sc.add_argument("runs", nargs="+")
    sc.add_argument("--write", action="store_true", help="save RUN.scores.json next to each run")
    t = sub.add_parser("train")
    t.add_argument("--out", required=True)
    t.add_argument("--method", choices=["lora", "full"], default="lora")
    t.add_argument("--n-train", type=int, default=2000)
    t.add_argument("--n-val", type=int, default=100)
    t.add_argument("--epochs", type=float, default=2.0)
    t.add_argument("--batch-size", type=int, default=8)
    t.add_argument("--micro-batch", type=int, default=4)
    t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--rank", type=int, default=16)
    t.add_argument("--alpha", type=float, default=32.0)
    t.add_argument("--dropout", type=float, default=0.05)
    t.add_argument("--targets", help="comma-separated layer names (default: all attention and MLP projections)")
    t.add_argument("--eval-every", type=int, default=50)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--threads", type=int, default=0)
    ex = sub.add_parser("export")
    ex.add_argument("checkpoint")
    ex.add_argument("out")
    a = p.parse_args(argv)
    {"data": cmd_data, "show": cmd_show, "predict": cmd_predict, "score": cmd_score,
     "train": cmd_train, "export": cmd_export}[a.cmd](a)


if __name__ == "__main__":
    main()
