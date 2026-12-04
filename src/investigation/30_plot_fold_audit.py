#!/usr/bin/env python3
"""
30_plot_fold_audit.py
Visualize fold-difficulty audit results (Analysis A).

Plot 1 -- point-range panels: ALL 6 buckets (5 CV folds + held-out).
  CV folds: observed stat (blue point) vs cluster-preserving
  permutation-null 95% interval (whisker). The held-out bucket has NO
  null (its clusters never entered the CV re-deal) and is shown
  observed-only: black point, no whisker, no verdict. One point color,
  no outlier highlighting, no value annotations.
Plot 2 -- cluster-size distribution per fold: counts of homology clusters
  by size (1..max), log-y, one curve per fold (held-out included).
  Shows whether any fold hoards the large homology blocks.

Usage:
    python src/investigation/30_plot_fold_audit.py
    python src/investigation/30_plot_fold_audit.py \
        --audit runs/r19_rmdup/results/fold_audit_context_h6_pepcut1.csv \
        --cmap data/processed/cluster_map_context_h6_pepcut1.csv \
        --outdir results/figures/fold_audit --prefix h6_pepcut1_ \
        --tag-label "robust 3-rule split, h6+pepcut1"

Inputs (any fold_audit_*.csv from 02_datasplit_analysis.py + the
matching cluster map from 29_build_cluster_map.py):
    results/tables/fold_audit_cluster.csv
    data/processed/cluster_map_peptide.csv
"""

import argparse
import os
import sys
from pathlib import Path

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PIPELINE_DIR = os.path.join(SRC_DIR, "..", "pipeline", "python")
if PIPELINE_DIR not in sys.path:
    sys.path.insert(0, PIPELINE_DIR)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from config import DATA_DIR, N_CV_FOLDS, HELD_OUT_INDEX

DEFAULT_AUDIT = Path("runs/r19_rmdup/results/fold_audit_cluster.csv")
DEFAULT_CMAP = DATA_DIR / "cluster_map_peptide.csv"
DEFAULT_RUN_ROOT = Path("runs/r19_rmdup")

STAT_ORDER = ["rows", "pos_pct", "dup_frac", "n_clusters",
              "mean_cl_size", "largest_share"]
STAT_LABELS = {
    "rows": "Rows",
    "pos_pct": "Positive %",
    "dup_frac": "Duplicate-row fraction",
    "n_clusters": "N clusters",
    "mean_cl_size": "Mean cluster size",
    "largest_share": "Largest-cluster share (%)",
}

OK_COLOR = "#2a6fb0"   # CV-fold observed points
HO_COLOR = "#222222"   # held-out observed point (no null -> no whisker)


def plot_intervals(audit_df, out_path, tag_label=""):
    """
    Point-range panels for ALL 6 buckets: observed stat (point) vs
    cluster-preserving permutation-null 95% interval (whisker).
    CV folds get whiskers; the held-out bucket has NO null (its
    clusters never entered the CV re-deal) and is drawn observed-only:
    black point, no whisker, no verdict.
    """
    folds = sorted(audit_df["fold"].unique())
    x = np.arange(len(folds))
    is_ho = np.array([f == HELD_OUT_INDEX for f in folds])
    xlabels = ["held-out" if ho else f"fold {f}"
               for f, ho in zip(folds, is_ho)]

    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), sharex=True)
    for ax, stat in zip(axes.flat, STAT_ORDER):
        sub = (audit_df[audit_df["stat"] == stat]
               .set_index("fold").reindex(folds))
        obs = sub["observed"].to_numpy(dtype=float)
        lo = sub["null_lo"].to_numpy(dtype=float)
        hi = sub["null_hi"].to_numpy(dtype=float)

        # Whiskers only where a null exists (CV folds; held-out: NaN).
        # Observed outside [lo, hi] clips to 0 so the whisker collapses
        # on that side and the point sits beyond the cap.
        has_null = np.isfinite(lo) & np.isfinite(hi) & np.isfinite(obs)
        ax.errorbar(x[has_null], obs[has_null],
                    yerr=[np.clip(obs[has_null] - lo[has_null], 0, None),
                          np.clip(hi[has_null] - obs[has_null], 0, None)],
                    fmt="o", ecolor="grey", elinewidth=1.5, capsize=4,
                    zorder=1)
        # Observed points: CV blue, held-out black. NaN observed
        # (held-out mean_cl_size / largest_share) leaves the slot empty.
        cv_mask = ~is_ho & np.isfinite(obs)
        ho_mask = is_ho & np.isfinite(obs)
        ax.scatter(x[cv_mask], obs[cv_mask], c=OK_COLOR, s=60, zorder=2)
        ax.scatter(x[ho_mask], obs[ho_mask], c=HO_COLOR, s=60, zorder=2)
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels)
        ax.set_title(STAT_LABELS[stat])
        # Y-range must include the observed points, not just the null
        # whiskers -- points outside the null otherwise fall off-axis.
        v_lo = min(np.nanmin(lo), np.nanmin(obs))
        v_hi = max(np.nanmax(hi), np.nanmax(obs))
        span = v_hi - v_lo
        if span > 0 and np.isfinite(span):
            ax.set_ylim(v_lo - 0.15 * span, v_hi + 0.15 * span)

    tag = f" ({tag_label})" if tag_label else ""
    fig.suptitle(f"Fold-difficulty audit{tag}: observed vs "
                 f"cluster-preserving permutation null (95% whiskers)")
    fig.tight_layout(rect=(0, 0.10, 1, 0.95))
    handles = [
        Line2D([], [], ls="", marker="o", color=OK_COLOR, markersize=7,
               label="observed (CV folds)"),
        Line2D([], [], ls="-", color="grey", marker="|", markersize=11,
               markeredgewidth=1.5, label="95% permutation-null interval"),
        Line2D([], [], ls="", marker="o", color=HO_COLOR, markersize=7,
               label="held-out (observed only, no null)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9,
               frameon=False)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return str(out_path)


def plot_cluster_sizes(cmap_df, out_path):
    one = cmap_df.drop_duplicates("cluster_id")
    folds = sorted(one["fold"].unique())
    max_size = int(one["cluster_size"].max())

    fig, ax = plt.subplots(figsize=(9, 5))
    for f in folds:
        sizes = one.loc[one["fold"] == f, "cluster_size"].to_numpy()
        counts = np.bincount(sizes, minlength=max_size + 1)[1:]
        xs = np.arange(1, max_size + 1)
        mask = counts > 0
        role = "held-out" if f == HELD_OUT_INDEX else f"fold {f}"
        ax.plot(xs[mask], counts[mask], marker="o", ms=4, label=role)

    ax.set_yscale("log")
    ax.set_xlabel("Homology-cluster size (unique peptides)")
    ax.set_ylabel("N clusters (log)")
    ax.set_title("Homology-cluster size distribution per fold")
    ax.legend(fontsize=8, title="Bucket")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return str(out_path)


def main():
    ap = argparse.ArgumentParser(description="Plot fold-difficulty audit results.")
    ap.add_argument("--audit", default=str(DEFAULT_AUDIT))
    ap.add_argument("--cmap", default=str(DEFAULT_CMAP))
    ap.add_argument("--run-root", default=str(DEFAULT_RUN_ROOT),
                    help="run tree the audit belongs to; outdir defaults "
                         "to <run-root>/plots/<audit-stem-minus-fold_audit_>")
    ap.add_argument("--outdir", default=None,
                    help="override the derived output directory")
    ap.add_argument("--prefix", default="",
                    help="output filename prefix, e.g. 'h1_' or 'h6_pepcut1_' "
                         "(report naming: <prefix>fold_audit_intervals.png)")
    ap.add_argument("--tag-label", default=None,
                    help="qualifier in the suptitle, e.g. "
                         "'robust 3-rule split, h6+pepcut1'")
    ap.add_argument("--skip-cluster-dist", action="store_true",
                    help="render only the intervals plot (plot 2 needs "
                         "the cluster map)")
    a = ap.parse_args()

    audit_df = pd.read_csv(a.audit)

    if a.outdir:
        outdir = Path(a.outdir)
    else:
        stem = Path(a.audit if a.audit else DEFAULT_AUDIT).stem
        suffix = stem.replace("fold_audit_", "", 1) if stem.startswith("fold_audit_") else stem
        outdir = Path(a.run_root) / "plots" / f"fold_audit_{suffix}" if suffix != "cluster" \
            else Path(a.run_root) / "plots" / "fold_audit"
    outdir.mkdir(parents=True, exist_ok=True)

    p1 = plot_intervals(audit_df,
                        outdir / f"{a.prefix}fold_audit_intervals.png",
                        tag_label=a.tag_label or "")
    print(f"  wrote {p1}")
    if a.skip_cluster_dist:
        return
    cmap_df = pd.read_csv(a.cmap)
    p2 = plot_cluster_sizes(cmap_df, outdir / f"{a.prefix}cluster_size_dist.png")
    print(f"  wrote {p2}")


if __name__ == "__main__":
    main()
