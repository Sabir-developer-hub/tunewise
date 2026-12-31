"""Loss curves from training logs.

    python scripts/plot_curves.py checkpoints/lora-r16 --out docs/loss.png
    python scripts/plot_curves.py checkpoints/a checkpoints/b --val-only --out docs/ablation.png

One run: training loss (per step, light) with its moving average, and validation loss.
Several runs: validation loss of each, so runs can be compared.
"""

from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BG = "#F6F5F2"
INK = "#1C1C1C"
SUB = "#6E6E6E"
GRID = "#E2E0DA"
COLORS = ["#1D4ED8", "#C2410C", "#047857", "#7C3AED", "#B45309"]


def read(run: str) -> list[dict]:
    with open(os.path.join(run, "log.jsonl"), encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def style(ax) -> None:
    ax.set_facecolor(BG)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=SUB, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--labels", help="comma-separated names for the runs")
    p.add_argument("--val-only", action="store_true")
    p.add_argument("--title", default="")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    labels = a.labels.split(",") if a.labels else [os.path.basename(r.rstrip("/\\")) for r in a.runs]

    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    fig.patch.set_facecolor(BG)
    style(ax)
    for k, (run, label) in enumerate(zip(a.runs, labels)):
        rows = read(run)
        color = COLORS[k % len(COLORS)]
        val = [(r["step"], r["val_loss"]) for r in rows if "val_loss" in r]
        if not a.val_only and len(a.runs) == 1:
            tr = [(r["step"], r["loss"]) for r in rows if "loss" in r]
            xs, ys = zip(*tr)
            ax.plot(xs, ys, color=COLORS[0], alpha=0.25, linewidth=1)
            w = 5
            avg = [sum(ys[max(0, i - w + 1):i + 1]) / len(ys[max(0, i - w + 1):i + 1]) for i in range(len(ys))]
            ax.plot(xs, avg, color=COLORS[0], linewidth=2, label="training loss (5-step average)")
            color = COLORS[1]
            label = "validation loss"
        vx, vy = zip(*val)
        ax.plot(vx, vy, color=color, linewidth=2, marker="o", markersize=4, label=label)
    ax.set_xlabel("optimizer step", color=SUB, fontsize=9)
    ax.set_ylabel("loss on answer tokens", color=SUB, fontsize=9)
    ax.set_ylim(bottom=0)
    if a.title:
        ax.set_title(a.title, color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fig.savefig(a.out, facecolor=BG)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
