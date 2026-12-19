#!/usr/bin/env python3
"""tools/plot_paper_workflow.py  --  perch-hoplite

UT27 paper Fig. 1: labeling workflow.
  (a) Bootstrap: Google Multispecies Whale Model scores on April 2018 -> candidates
      (orca sigmoid >= 0.5 positive, < 0.01 negative) -> 100 clips screened by ear.
  (b) Iterative refinement driven by the classifier's own detections:
      Train -> Infer -> Review -> Label -> (retrain), over frozen Perch 2.0 embeddings.

Usage:
    python3 tools/plot_paper_workflow.py --out paper/figures
Writes fig_workflow.pdf and fig_workflow.png (300 dpi).
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

TEXT = "#191919"
MUTED = "#555555"
EDGE = "#7a7a7a"
FILL = "#f2f2f2"
FILL_ACCENT = "#e3eef6"   # light blue tint for the loop steps
EDGE_ACCENT = "#257de0"

W, H = 3.5, 3.12          # inches (single IEEE column)


def box(ax, x, y, w, h, title, body, fill=FILL, edge=EDGE, lw=0.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.05",
                                fc=fill, ec=edge, lw=lw))
    if title:
        ax.text(x + w / 2, y + h - 0.07, title, ha="center", va="top",
                fontsize=8, fontweight="bold", color=TEXT)
        ax.text(x + w / 2, y + h - 0.23, body, ha="center", va="top",
                fontsize=7, color=TEXT, linespacing=1.15)
    else:
        ax.text(x + w / 2, y + h / 2, body, ha="center", va="center",
                fontsize=7, color=TEXT, linespacing=1.15)


def arrow(ax, p0, p1, color=TEXT, style="-|>", ls="-", rad=0.0, lw=0.8):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=7,
                                 color=color, lw=lw, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}",
                                 shrinkA=1.5, shrinkB=1.5))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
        "pdf.fonttype": 42,
    })
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    # ---- (a) bootstrap -------------------------------------------------------
    ax.text(0.02, H - 0.04, "(a) Bootstrap", ha="left", va="top", fontsize=8,
            fontweight="bold", color=TEXT)
    bw, bh, by = 1.06, 0.52, H - 0.78
    xs = [0.02, 1.22, 2.42]
    box(ax, xs[0], by, bw, bh, None,
        "Google multispecies\nwhale model scores,\nApril 2018")
    box(ax, xs[1], by, bw, bh, None,
        "Candidates by orca\nscore: positive ≥ 0.5,\nnegative < 0.01")
    box(ax, xs[2], by, bw, bh, None,
        "100 clips screened\nby ear (50 + 50);\nfirst training set")
    for i in range(2):
        arrow(ax, (xs[i] + bw, by + bh / 2), (xs[i + 1], by + bh / 2))

    # ---- (b) iterative refinement -------------------------------------------
    ax.text(0.02, by - 0.14, "(b) Iterative refinement", ha="left", va="top",
            fontsize=8, fontweight="bold", color=TEXT)

    # 2 x 2 loop, starting under the end of the bootstrap:
    # Train (TR) -> Infer (BR) -> Review (BL) -> Label (TL) -> Train
    lw_, lh = 1.30, 0.55
    lx = [0.22, W - 0.22 - lw_]
    top = by - 0.36
    ly = [top - lh, top - lh - 0.40 - lh]
    steps = [
        (lx[1], ly[0], "Train", "linear classifier on\nall labels (about 30 s)"),
        (lx[1], ly[1], "Infer", "score every window\nof a month"),
        (lx[0], ly[1], "Review", "top-scoring detections\nby ear, 5 s window in\n30 s of context"),
        (lx[0], ly[0], "Label", "confirmed calls and\nhard negatives"),
    ]
    for x, y, t, bdy in steps:
        box(ax, x, y, lw_, lh, t, bdy, fill=FILL_ACCENT, edge=EDGE_ACCENT, lw=0.7)

    cx = [x + lw_ / 2 for x in lx]
    arrow(ax, (cx[1], ly[0]), (cx[1], ly[1] + lh))                       # train -> infer
    arrow(ax, (lx[1], ly[1] + lh / 2), (lx[0] + lw_, ly[1] + lh / 2))    # infer -> review
    arrow(ax, (cx[0], ly[1] + lh), (cx[0], ly[0]))                       # review -> label
    arrow(ax, (lx[0] + lw_, ly[0] + lh / 2), (lx[1], ly[0] + lh / 2))    # label -> train
    ax.text((lx[0] + lw_ + lx[1]) / 2, ly[0] + lh / 2 + 0.04, "retrain", ha="center",
            va="bottom", fontsize=7, style="italic", color=MUTED)

    # bootstrap's first training set feeds the first Train
    arrow(ax, (xs[2] + bw / 2, by), (xs[2] + bw / 2, ly[0] + lh))

    # base band: every step works on the stored embeddings
    eh = 0.30
    ey = ly[1] - 0.14 - eh
    box(ax, 0.02, ey, W - 0.04, eh, None,
        "All steps use Perch 2.0 embeddings of every 5 s window,\ncomputed once with the frozen encoder",
        fill="#ffffff", edge=EDGE)

    fig.savefig(os.path.join(args.out, "fig_workflow.pdf"))
    fig.savefig(os.path.join(args.out, "fig_workflow.png"), dpi=300)
    print("wrote", os.path.join(args.out, "fig_workflow.pdf"))


if __name__ == "__main__":
    main()
