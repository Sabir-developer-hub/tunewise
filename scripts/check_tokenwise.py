"""Check that tokenwise runs the fine-tuned model exactly like PyTorch does.

    python scripts/check_tokenwise.py models/ft models/ft.tw --tokenwise ../tokenwise/build/tokenwise.exe

For a few test documents, the full sequence (prompt + reference answer) goes through the
merged model in transformers and through tokenwise's `logits` command. Reports the
largest logit difference and how often the top token agrees, per document.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from tunewise import synth, train  # noqa: E402


def tw_logits(exe: str, model: str, ids: list[int], vocab: int) -> np.ndarray:
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "logits.bin"
        subprocess.run([exe, "logits", model, "--tokens", ",".join(map(str, ids)), "--out", str(out)],
                       check=True, capture_output=True)
        return np.fromfile(out, dtype=np.float32).reshape(len(ids), vocab)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("hf_dir")
    ap.add_argument("tw_model")
    ap.add_argument("--tokenwise", required=True)
    ap.add_argument("--n", type=int, default=4)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.hf_dir, local_files_only=True)
    lm = AutoModelForCausalLM.from_pretrained(a.hf_dir, local_files_only=True, dtype=torch.float32).eval()
    vocab = lm.config.vocab_size
    worst, agree, total = 0.0, 0, 0
    for d in synth.make_split("test", a.n):
        ids = train.encode(tok, d)["input_ids"]
        with torch.no_grad():
            ref = lm(torch.tensor([ids])).logits[0].numpy()
        ours = tw_logits(a.tokenwise, a.tw_model, ids, vocab)
        diff = float(np.abs(ref - ours).max())
        same = int((ref.argmax(-1) == ours.argmax(-1)).sum())
        worst, agree, total = max(worst, diff), agree + same, total + len(ids)
        print(f"{d['id']}: {len(ids)} positions, max |logit difference| {diff:.2e}, top token agrees {same}/{len(ids)}")
    print(f"overall: max |logit difference| {worst:.2e}, top token agrees {agree}/{total}")


if __name__ == "__main__":
    main()
