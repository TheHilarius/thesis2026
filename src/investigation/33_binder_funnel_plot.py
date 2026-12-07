#!/usr/bin/env python3
"""
33_binder_funnel_plot.py — methods-section funnel for the fake-protein
binder investigation (32_fake_protein_netmhcpan_logo.py chain).

Counts are the measured pipeline numbers (verified against the netmhcpan
CSVs and collect logs, 2026-11); also written to funnel_methods.csv.

Flow:
  77,000 unique fake proteins
    -> 51,128,669 9-mers scanned (NetMHCpan 4.2, HLA-A*02:01)
    -> 1,190,513 predicted binders (%Rank < 2, NB==1)
    -> 1,172,601 fully in-protein 19-mer windows (no X pads)
    -> 1,000,000 scored windows (seeded cap; dedup/exclusion removed 0)
    -> 100,000 top decile (P >= 0.705) / 100,000 bottom decile (P <= 0.056)

Usage:  python src/investigation/33_binder_funnel_plot.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrow, Polygon

PIPELINE_DIR = Path(__file__).resolve().parent.parent / "pipeline" / "python"
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

from config import PROJECT_ROOT

OUT = PROJECT_ROOT / "runs" / "fake_protein_netmhcpan_h6"

import argparse

# funnel stages for both variants of the pipeline; counts are the measured
# pipeline numbers (verified against netmhcpan CSVs + collect logs, 2026-11)
STAGES_NOX = [
    ("Unique fake proteins", 77_000,
     "uniform 20 AA, lengths from the real 130\u2013500 aa pool,\n"
     "zero matches to real training proteins", 1.00, "#BBBBBB"),
    ("9-mers scanned by NetMHCpan 4.2", 51_128_669,
     "HLA-A*02:01, one prediction per residue position", 1.00, "#BBBBBB"),
    ("Predicted binders (%Rank < 2)", 1_190_513,
     "2.33% of scanned 9-mers (NB == 1)", 0.72, "#33288B"),
    ("Fully in-protein 19-mer windows", 1_172_601,
     "17,912 terminus binders skipped (no X pads)", 0.62, "#33288B"),
    ("Scored windows", 1_000_000,
     "dedup + training-window exclusion removed 0;\n"
     "seeded subsample \u2212172,601", 0.54, "#33288B"),
]
STAGES_XPAD = [
    ("Unique fake proteins", 77_000,
     "uniform 20 AA, lengths from the real 130\u2013500 aa pool,\n"
     "zero matches to real training proteins", 1.00, "#BBBBBB"),
    ("9-mers scanned by NetMHCpan 4.2", 51_128_669,
     "HLA-A*02:01, one prediction per residue position", 1.00, "#BBBBBB"),
    ("Predicted binders (%Rank < 2)", 1_190_513,
     "2.33% of scanned 9-mers (NB == 1)", 0.72, "#33288B"),
    ("19-mer windows incl. X-padded termini", 1_190_513,
     "17,912 terminus binders X-padded like the training pipeline", 0.62,
     "#33288B"),
    ("Scored windows", 1_000_000,
     "dedup + training-window exclusion removed 0;\n"
     "seeded subsample \u2212190,513", 0.54, "#33288B"),
]
TOP = ("Top decile \u2014 model calls PRESENTED", 100_000,
       "P \u2265 0.705", "#33288B")
BOT = ("Bottom decile \u2014 model calls NOT PRESENTED", 100_000,
       "P \u2264 0.056", "#888888")

# between-stage drops: (label, from_stage_idx)
DROPS_NOX = {
    1: "\u221249,938,156 non-binders (Rank \u2265 2%)",
    3: "\u221217,912 terminus binders",
    4: "\u2212172,601 (seeded cap to target)",
}
DROPS_XPAD = {
    1: "\u221249,938,156 non-binders (Rank \u2265 2%)",
    4: "\u2212190,513 (seeded cap to target)",
}


def fmt(n: int) -> str:
    return f"{n:,}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--xpad", action="store_true",
                    help="funnel for the --xpad variant (termini X-padded, "
                         "included in the scored pool)")
    ap.add_argument("--out-dir", default=None,
                    help="output dir (default: runs/fake_protein_netmhcpan_h6"
                         " or ..._h6_xpad)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else (
        PROJECT_ROOT / "runs" /
        ("fake_protein_netmhcpan_h6_xpad" if args.xpad
         else "fake_protein_netmhcpan_h6"))
    stages = STAGES_XPAD if args.xpad else STAGES_NOX
    drops = DROPS_XPAD if args.xpad else DROPS_NOX
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 7.2))

    bar_h, gap = 0.74, 0.52
    y = 0.0
    centers, widths = [], []

    for i, (title, count, note, w, color) in enumerate(stages):
        ax.add_patch(Polygon([(-w / 2, y), (w / 2, y),
                              (w / 2, y + bar_h), (-w / 2, y + bar_h)],
                             closed=True, facecolor=color, edgecolor="white",
                             linewidth=1.5, zorder=2))
        ax.text(0, y + bar_h / 2, f"{title}\n{fmt(count)}",
                ha="center", va="center", color="white", fontsize=11,
                fontweight="bold", zorder=3)
        ax.text(0.62, y + bar_h / 2, note, ha="left", va="center",
                fontsize=8.5, color="0.3", zorder=3)
        centers.append(y + bar_h / 2)
        widths.append(w)
        drop = drops.get(i, "")
        if i < len(stages) - 1:
            ax.add_patch(FancyArrow(0, y - gap * 0.9, 0, gap * 0.62,
                                    width=0.02, head_width=0.09,
                                    head_length=0.16, color="0.55",
                                    zorder=1))
        if drop:
            ax.text(0.1, y - gap * 0.55, drop, ha="left", va="center",
                    fontsize=8.5, color="0.4", style="italic", zorder=3)
        y -= bar_h + gap

    # final split into top/bottom deciles
    w = widths[-1]
    for off, (title, count, note, color), dx in \
            ((0, TOP, -0.28), (1, BOT, 0.28)):
        ax.add_patch(Polygon([(dx - w * 0.23, y), (dx + w * 0.23, y),
                              (dx + w * 0.23, y + bar_h),
                              (dx - w * 0.23, y + bar_h)],
                             closed=True, facecolor=color, edgecolor="white",
                             linewidth=1.5, zorder=2))
        ax.text(dx, y + bar_h / 2,
                f"{title}\n{fmt(count)}\n{note}",
                ha="center", va="center", color="white", fontsize=9.5,
                fontweight="bold", zorder=3)
    ax.add_patch(FancyArrow(-0.14, y - gap * 0.9, -0.06, gap * 0.55,
                            width=0.015, head_width=0.08, head_length=0.14,
                            color="0.55", zorder=1))
    ax.add_patch(FancyArrow(0.14, y - gap * 0.9, 0.06, gap * 0.55,
                            width=0.015, head_width=0.08, head_length=0.14,
                            color="0.55", zorder=1))

    ax.set_xlim(-0.85, 1.6)
    ax.set_ylim(y - 0.15,
                bar_h * len(stages) + gap * (len(stages) - 1) + 0.25)
    ax.axis("off")
    title = "Synthetic binder funnel: fake proteins \u2192 NetMHCpan 4.2 " \
            "\u2192 model-scored context windows"
    if args.xpad:
        title += " (termini X-padded, included)"
    ax.set_title(title, fontsize=13, fontweight="bold", pad=14)
    ax.text(0, bar_h * len(stages) + gap * (len(stages) - 1) + 0.12,
            "XGB BLOSUM50 (_flank5_rmdup, h6 split, pre-Optuna) \u00b7 "
            "every scored window is a predicted binder",
            ha="center", va="center", fontsize=9, color="0.3")

    fig.tight_layout()
    out_png = out_dir / "funnel_methods.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    print(f"Saved: {out_png}")

    with open(out_dir / "funnel_methods.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["stage", "count", "note"])
        for title, count, note, *_ in stages:
            w.writerow([title, count, note])
        w.writerow([TOP[0], TOP[1], TOP[2]])
        w.writerow([BOT[0], BOT[1], BOT[2]])
    print(f"Saved: {out_dir / 'funnel_methods.csv'}")


if __name__ == "__main__":
    main()
