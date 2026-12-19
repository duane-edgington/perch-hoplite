#!/usr/bin/env python3
"""tools/plot_tsne_v10_paper.py  --  perch-hoplite

Paper figure: t-SNE of the orca_v10 training set, as small multiples.
One panel per class; that class is drawn in color over all other labeled
windows in light gray. Identity is carried by the panel title, not by color,
so the figure reads in grayscale print.

Input is the .npz written by tools/export_tsne_data.py (runs anywhere, CPU only).
Windows annotated more than once are plotted once (all repeats in the v10 set
carry the same label; the script stops if it finds a conflict).

t-SNE settings match tools/plot_tsne.py: unit-normalized embeddings,
cosine metric, perplexity 30, 1000 iterations, random_state 42.

Usage:
    python3 tools/plot_tsne_v10_paper.py \
        --npz paper/data/tsne_v10_training_labels.npz \
        --out-prefix paper/figures/fig_tsne_v10_training_set
Writes <prefix>.pdf, <prefix>.png (300 dpi), and <prefix>_coords.csv.
"""
import argparse
import csv
import os
import sys
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Panel order and display names. ("orca_call", 2) = orca hard negative (background).
PANELS = [
    (("orca_call", 1), "Orca call"),
    (("orca_call", 2), "Background (orca negative)"),
    (("humpback_song", 1), "Humpback song"),
    (("dolphin_call", 1), "Dolphin call"),
    (("ship_noise", 1), "Ship noise"),
    (("other", 1), "Other"),
]
ACCENT = "#257de0"      # validated: lightness, chroma, 3:1 contrast on white
CONTEXT = "#d4d4d4"     # all other labeled windows
TEXT = "#191919"


def load_unique(npz_path):
    z = np.load(npz_path)
    emb, lab, lt, wid = z["embeddings"], z["label"], z["label_type"], z["window_id"]
    first_row, seen = {}, defaultdict(set)
    for i, w in enumerate(wid):
        key = int(w)
        seen[key].add((str(lab[i]), int(lt[i])))
        if len(seen[key]) > 1:
            sys.exit(f"ERROR: window {key} has conflicting labels {seen[key]}")
        first_row.setdefault(key, i)
    first = np.array(sorted(first_row.values()))
    print(f"annotations: {len(wid)}  unique windows: {len(first)}")
    return (emb[first].astype(np.float64),
            [(str(lab[i]), int(lt[i])) for i in first],
            z["month"][first], wid[first])


def run_tsne(emb, perplexity, n_iter, seed):
    from sklearn.manifold import TSNE
    x = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8)
    tsne = TSNE(n_components=2, perplexity=perplexity, max_iter=n_iter,
                random_state=seed, metric="cosine", init="pca")
    xy = tsne.fit_transform(x)
    print(f"t-SNE KL divergence: {tsne.kl_divergence_:.4f}")
    return xy


def plot(xy, keys, out_prefix):
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman",
                       "DejaVu Serif"],
        "font.size": 8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(3, 2, figsize=(3.5, 4.3), sharex=True, sharey=True)
    keys_arr = np.array([f"{k[0]}|{k[1]}" for k in keys])
    pad_x = 0.04 * np.ptp(xy[:, 0])
    pad_y = 0.04 * np.ptp(xy[:, 1])
    for ax, (key, name) in zip(axes.ravel(), PANELS):
        sel = keys_arr == f"{key[0]}|{key[1]}"
        ax.scatter(xy[~sel, 0], xy[~sel, 1], s=3, c=CONTEXT,
                   linewidths=0, rasterized=True)
        ax.scatter(xy[sel, 0], xy[sel, 1], s=6, c=ACCENT,
                   edgecolors="white", linewidths=0.25, rasterized=True)
        ax.set_title(f"{name} (n = {int(sel.sum())})", fontsize=8,
                     color=TEXT, pad=2)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlim(xy[:, 0].min() - pad_x, xy[:, 0].max() + pad_x)
        ax.set_ylim(xy[:, 1].min() - pad_y, xy[:, 1].max() + pad_y)
        for s in ax.spines.values():
            s.set_edgecolor("#b0b0b0")
            s.set_linewidth(0.5)
    for ax in axes[-1, :]:
        ax.set_xlabel("t-SNE dimension 1", fontsize=8, color=TEXT)
    for ax in axes[:, 0]:
        ax.set_ylabel("t-SNE dimension 2", fontsize=8, color=TEXT)
    fig.tight_layout(pad=0.3, h_pad=0.6, w_pad=0.4)
    fig.savefig(out_prefix + ".pdf", dpi=600)
    fig.savefig(out_prefix + ".png", dpi=300)
    print(f"wrote {out_prefix}.pdf and {out_prefix}.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out-prefix", required=True)
    ap.add_argument("--perplexity", type=int, default=30)
    ap.add_argument("--n-iter", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    emb, keys, month, wid = load_unique(args.npz)
    xy = run_tsne(emb, args.perplexity, args.n_iter, args.seed)
    os.makedirs(os.path.dirname(args.out_prefix) or ".", exist_ok=True)
    with open(args.out_prefix + "_coords.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["window_id", "label", "label_type", "month", "tsne_x", "tsne_y"])
        for i in range(len(keys)):
            w.writerow([int(wid[i]), keys[i][0], keys[i][1], month[i],
                        f"{xy[i, 0]:.4f}", f"{xy[i, 1]:.4f}"])
    plot(xy, keys, args.out_prefix)


if __name__ == "__main__":
    main()
