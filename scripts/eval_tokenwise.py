"""Score a model through tokenwise: start `tokenwise serve`, run the splits, stop it.

    python scripts/eval_tokenwise.py models/ft.tw evals/runs/ft --tokenwise ../tokenwise/build/tokenwise.exe

tokenwise reproduces the PyTorch logits of the merged model (scripts/check_tokenwise.py),
and on this CPU it generates several times faster than transformers' generate().
"""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import time
import urllib.request


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out_dir")
    ap.add_argument("--tokenwise", required=True)
    ap.add_argument("--splits", default="test,heldout")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    port = free_port()
    cmd = [a.tokenwise, "serve", a.model, "--port", str(port), "--name", "local"]
    if a.threads:
        cmd += ["--threads", str(a.threads)]
    server = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        url = f"http://127.0.0.1:{port}/v1"
        for _ in range(120):
            try:
                urllib.request.urlopen(url.rsplit("/v1", 1)[0] + "/health", timeout=2)
                break
            except OSError:
                time.sleep(0.5)
        else:
            raise SystemExit("tokenwise did not start")
        for split in a.splits.split(","):
            out = os.path.join(a.out_dir, f"{split}.jsonl")
            subprocess.run([sys.executable, "-m", "tunewise.cli", "predict", "--model", f"tokenwise:{url}",
                            "--split", split, "--n", str(a.n), "--out", out], check=True)
            subprocess.run([sys.executable, "-m", "tunewise.cli", "score", "--write", out], check=True)
    finally:
        server.terminate()
        server.wait(timeout=30)


if __name__ == "__main__":
    main()
