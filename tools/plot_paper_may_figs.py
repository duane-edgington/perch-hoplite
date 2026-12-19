#!/usr/bin/env python3
"""tools/plot_paper_may_figs.py  --  perch-hoplite

Two UT27 paper figures from files in paper/data:

  fig_may2018_recall_vs_threshold.pdf
      Fraction of the ear-confirmed May 2018 orca windows (labels_2018_05_orca_call.json)
      that orca_v4 and orca_v10 score at or above each logit threshold.
  fig_per_day_apr_may_2018.pdf
      Per-day orca detections at logit >= +1.16, April and May 2018, both models,
      with ear-confirmed orca days marked.

Inference CSVs hold every window with logit >= 0.0, so curves start at 0.0.

Usage:
    python3 tools/plot_paper_may_figs.py --data paper/data --out paper/figures
"""
import argparse
import csv
import json
import os
import re
from collections import Counter

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

V4 = "#00829e"     # teal (validated with V10: lightness, chroma, CVD separation)
V10 = "#e0a030"    # amber (below 3:1 on white, so every series is direct-labeled)
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"

# Days with ear-confirmed orca (project database, per-day review through Sept 2026).
CONFIRMED_DAYS = {
    "04": [13, 18, 21, 23, 24, 25],
    "05": [2, 3, 7, 12, 13, 14, 16, 29],
}
THRESHOLDS = (1.16, 2.00, 2.31)


def style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"],
        "font.size": 8,
        "axes.edgecolor": "#b0b0b0",
        "axes.linewidth": 0.5,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "pdf.fonttype": 42,
    })


def orca_scores(path):
    out = {}
    for r in csv.DictReader(open(path)):
        if r["label"] == "orca_call":
            fn = r["filename"].split("/")[-1].replace(".wav", "")
            out[(fn, float(r["window_start"]))] = float(r["logits"])
    return out


def recall_figure(data, out):
    J = json.load(open(os.path.join(data, "labels_2018_05_orca_call.json")))
    conf = {(a["recording_32khz"].split("/")[-1].replace(".wav", ""),
             float(a["annotation_offset_s"])) for a in J["annotations"] if a["label"] == 1}
    n = len(conf)
    t = np.linspace(0.0, 4.0, 401)
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    ax.grid(axis="y", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for name, color, f in (("orca_v4", V4, "MARS_20180501_20180531_v4_orcaval.csv"),
                           ("orca_v10", V10, "MARS_20180501_20180531_v10_orcaval.csv")):
        s = orca_scores(os.path.join(data, f))
        vals = np.array([s.get(k, -np.inf) for k in conf])
        rec = [(vals >= x).mean() for x in t]
        ax.plot(t, rec, color=color, linewidth=1.5)
        for th in THRESHOLDS:
            r = (vals >= th).mean()
            ax.plot([th], [r], "o", ms=4, color=color, mec="white", mew=0.6, zorder=3)
            ax.annotate(f"{100 * r:.0f}%", (th, r), xytext=(3, 3) if th != 2.00 else (-3, -9),
                        textcoords="offset points", ha="left" if th != 2.00 else "right",
                        fontsize=7, color=TEXT)
        ax.annotate(name, (t[-1], rec[-1]), xytext=(-2, 5), textcoords="offset points",
                    ha="right", fontsize=8, color=TEXT)
        print(name, {th: round(float((vals >= th).mean()), 3) for th in (1.00,) + THRESHOLDS}, f"n={n}")
    for th in THRESHOLDS:
        ax.axvline(th, color=MUTED, linewidth=0.6, linestyle=(0, (3, 2)))
        ax.text(th, 1.04, f"+{th:.2f}", ha="center" if th != 2.00 else "right", va="bottom", fontsize=7, color=MUTED)
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("Logit threshold", color=TEXT)
    ax.set_ylabel(f"Recall of ear-confirmed windows (n = {n})", color=TEXT)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(out, "fig_may2018_recall_vs_threshold.pdf"))
    fig.savefig(os.path.join(out, "fig_may2018_recall_vs_threshold.png"), dpi=300)
    plt.close(fig)


def per_day(path, th=1.16):
    c = Counter()
    for (fn, _), v in orca_scores(path).items():
        if v >= th:
            c[int(re.search(r"MARS_\d{6}(\d{2})_", fn).group(1))] += 1
    return c


def per_day_figure(data, out):
    months = (("04", "April 2018 (training month)", 30),
              ("05", "May 2018 (held-out month)", 31))
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 3.4))
    w = 0.4
    for ax, (mm, title, ndays) in zip(axes, months):
        end = f"{ndays}"
        c4 = per_day(os.path.join(data, f"MARS_2018{mm}01_2018{mm}{end}_v4_orcaval.csv"))
        c10 = per_day(os.path.join(data, f"MARS_2018{mm}01_2018{mm}{end}_v10_orcaval.csv"))
        days = np.arange(1, ndays + 1)
        h4 = np.array([c4.get(d, 0) for d in days], float)
        h10 = np.array([c10.get(d, 0) for d in days], float)
        base = 0.6
        ax.bar(days - w / 2, np.where(h4 > 0, h4 - base, 0), w * 0.92, bottom=base,
               color=V4, linewidth=0)
        ax.bar(days + w / 2, np.where(h10 > 0, h10 - base, 0), w * 0.92, bottom=base,
               color=V10, linewidth=0)
        ax.set_yscale("log")
        ax.set_ylim(base, 600)
        ax.set_yticks([1, 10, 100])
        ax.set_yticklabels(["1", "10", "100"])
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.grid(axis="y", color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)
        ax.set_xlim(0.3, ndays + 0.7)
        ax.set_xticks([1, 5, 10, 15, 20, 25, ndays])
        conf = CONFIRMED_DAYS[mm]
        ax.plot(conf, [400] * len(conf), "v", ms=4, color=TEXT, clip_on=False)
        ax.set_title(title, fontsize=8, color=TEXT, loc="left", pad=3)
        ax.set_ylabel("Detections", color=TEXT)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[-1].set_xlabel("Day of month (UTC)", color=TEXT)
    # Legend doubles as direct labels: two series and the confirmed-day marker.
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    handles = [Patch(color=V4, label="orca_v4"), Patch(color=V10, label="orca_v10"),
               Line2D([], [], marker="v", color=TEXT, linestyle="none", ms=4,
                      label="Ear-confirmed orca day")]
    axes[0].legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 0.93),
                   frameon=False, fontsize=7, handlelength=1.0, labelcolor=TEXT)
    fig.tight_layout(pad=0.3, h_pad=0.8)
    fig.savefig(os.path.join(out, "fig_per_day_apr_may_2018.pdf"))
    fig.savefig(os.path.join(out, "fig_per_day_apr_may_2018.png"), dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    style()
    recall_figure(args.data, args.out)
    per_day_figure(args.data, args.out)
    print("wrote figures to", args.out)


if __name__ == "__main__":
    main()
