#!/usr/bin/env python3
"""
49_a0101_external_plots.py
Standalone thesis figures for the HLA-A*01:01 (a0101) external-validation
scoring: 30 XGB+BLOSUM50 nested-CV inner models (runs/r19_rmdup/h6/
models/flat, run-tag xgb_blosum50_flat) scored with NO retraining on the
a0101 external set via src/pipeline/python/14_predict_external.py
(--dataset a0101).

Inputs (copied from hub1, identical layout):
  data/processed/hla_a0101/predictions/xgb_blosum50_flat_external_metrics.json
  data/processed/hla_a0101/predictions/xgb_blosum50_flat_external_predictions.csv
    columns: peptide, uniprot_id, start, end, label, prob_avg,
             prob_outer{i}_inner{j} (i=0..5, j=0..4)

Figures (results/figures/external_a0101/, one panel each so they can be
placed independently on a LaTeX page; caption.txt beside every png —
caption lives OUTSIDE the figure, same convention as 44_/45_/48_):
  a0101_roc.png             ensemble ROC + 30 per-model band + chance line
  a0101_pr.png              PR curve + prevalence baseline (72.6% positive)
  a0101_score_dist.png      pos/neg predicted-probability distributions
                            with t=0.5 and Youden t=0.718 lines
  a0101_per_model_auc.png   30 per-model AUCs grouped by outer fold

Pure numpy implementations of ROC/PR (no sklearn dependency).

Usage (repo root):
    python src/investigation/49_a0101_external_plots.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PRED_DIR = PROJECT_ROOT / "data" / "processed" / "hla_a0101" / "predictions"
OUT_DIR = PROJECT_ROOT / "results" / "figures" / "external_a0101"

def newest(pattern: str) -> Path:
    hits = sorted(PRED_DIR.glob(pattern), key=lambda p: p.stat().st_mtime)
    if not hits:
        return None
    return hits[-1]


METRICS = newest("xgb_blosum50_flat_external_metrics*.json")
PREDS = newest("xgb_blosum50_flat_external_predictions*.csv")

# stable dataset colors (Tol, same palette as 18_/44_/45_):
C_POS = "#4477AA"    # Tol blue   — presented / ensemble
C_NEG = "#EE6677"    # Tol red    — non-presented
C_BAND = "#BBBBBB"   # Tol grey   — per-model band
C_REF = "#332288"    # Tol indigo — reference lines


def roc_curve(y: np.ndarray, p: np.ndarray):
    """Descending-threshold ROC points (fpr, tpr)."""
    order = np.argsort(-p, kind="mergesort")
    y_sorted = y[order]
    p_sorted = p[order]
    distinct = np.empty(len(p_sorted), dtype=bool)
    distinct[0] = True
    distinct[1:] = p_sorted[1:] != p_sorted[:-1]
    tp = np.cumsum(y_sorted)[distinct]
    fp = np.cumsum(1 - y_sorted)[distinct]
    tps = np.concatenate(([0.0], tp)) / y.sum()
    fps = np.concatenate(([0.0], fp)) / (len(y) - y.sum())
    return fps, tps


def auc_roc(y: np.ndarray, p: np.ndarray) -> float:
    """Mann-Whitney AUC (handles ties via average ranks)."""
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p))
    sp = p[order]
    i = 0
    r = 1.0
    while i < len(sp):
        j = i
        while j + 1 < len(sp) and sp[j + 1] == sp[i]:
            j += 1
        avg = (r + (r + j - i)) / 2.0
        ranks[order[i:j + 1]] = avg
        r += j - i + 1
        i = j + 1
    return (ranks[y == 1].sum() - y.sum() * (y.sum() + 1) / 2) \
        / (y.sum() * (len(y) - y.sum()))


def pr_curve(y: np.ndarray, p: np.ndarray):
    """Descending-threshold PR points (recall, precision)."""
    order = np.argsort(-p, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    rec = tp / y.sum()
    prec = tp / np.maximum(tp + fp, 1)
    # append the vertical segment start (recall 0, precision@top)
    rec = np.concatenate(([0.0], rec))
    prec = np.concatenate(([prec[0]], prec))
    return rec, prec


def auc_pr(y: np.ndarray, p: np.ndarray) -> float:
    rec, prec = pr_curve(y, p)
    return float(np.trapz(prec, rec))


def save(fig, png: Path, caption: str, cap_name: str):
    fig.savefig(png, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    cap_path = OUT_DIR / cap_name
    cap_path.write_text(caption + "\n")
    print(f"  Saved: {png}")
    print(f"  Caption -> {cap_path}")
    print(f"  CAPTION: {caption}")


def main() -> None:
    if not METRICS.exists():
        sys.exit(f"FATAL: missing {METRICS}")
    if not PREDS.exists():
        sys.exit(f"FATAL: missing {PREDS}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    met = json.loads(METRICS.read_text())
    df = pd.read_csv(PREDS)

    y = df["label"].to_numpy(dtype=int)
    p_avg = df["prob_avg"].to_numpy(dtype=float)
    model_cols = sorted(c for c in df.columns if c.startswith("prob_outer"))
    n_pos, n_neg = int(y.sum()), int((y == 0).sum())
    prevalence = n_pos / len(y)
    youden_t = met["youden"]["threshold"]

    aucs = {c: auc_roc(y, df[c].to_numpy(dtype=float)) for c in model_cols}
    ens_auc = auc_roc(y, p_avg)
    ens_auc_json = met["metrics"]["auc_roc"]
    if not np.isclose(ens_auc, ens_auc_json, atol=5e-4):
        sys.exit(f"FATAL: recomputed ensemble AUROC {ens_auc:.4f} != "
                 f"JSON {ens_auc_json:.4f}")
    ens_pr = auc_pr(y, p_avg)
    per_mean = float(np.mean(list(aucs.values())))
    per_std = float(np.std(list(aucs.values()), ddof=1))

    print(f"n={len(y)} ({n_pos} pos / {n_neg} neg), {len(model_cols)} models")
    print(f"ensemble AUROC {ens_auc:.4f} (JSON {ens_auc_json:.4f}), "
          f"AUPRC {ens_pr:.4f}, prevalence {prevalence:.3f}")
    print(f"per-model AUC {per_mean:.4f} +/- {per_std:.4f} "
          f"[{min(aucs.values()):.4f}, {max(aucs.values()):.4f}]")

    # ── 1. ROC ── ────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(4.8, 4.8))
    for c in model_cols:
        fpr, tpr = roc_curve(y, df[c].to_numpy(dtype=float))
        ax.plot(fpr, tpr, color=C_BAND, lw=0.7, alpha=0.45, zorder=1)
    fpr, tpr = roc_curve(y, p_avg)
    ax.plot(fpr, tpr, color=C_POS, lw=2.2, zorder=3)
    ax.plot([0, 1], [0, 1], color="black", lw=0.9, ls=":")
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)
    ax.set_xlabel("False-positive rate")
    ax.set_ylabel("True-positive rate")
    ax.grid(alpha=0.3)
    ax.text(0.97, 0.04,
            f"ensemble AUROC = {ens_auc:.3f}\n"
            f"30 per-model curves\n(range {min(aucs.values()):.3f}"
            f"–{max(aucs.values()):.3f})",
            ha="right", va="bottom", fontsize=9,
            bbox=dict(facecolor="white", edgecolor="grey", alpha=0.9))
    ax.set_title("A*02:01-trained XGB on the A*01:01 external set (ROC)",
                 fontsize=11)
    fig.tight_layout()
    save(fig, OUT_DIR / "a0101_roc.png",
         f"a0101 external validation (n={len(y)}: {n_pos} presented / "
         f"{n_neg} non-presented; no retraining, threshold-free). Ensemble "
         f"(mean of 30 nested-CV inner models) AUROC {ens_auc:.3f}; grey "
         f"band = individual models ({per_mean:.3f} ± {per_std:.3f}). "
         "Dotted diagonal = chance.",
         "a0101_roc_caption.txt")

    # ── 2. PR curve + prevalence baseline ── ─────────────────────────
    fig, ax = plt.subplots(figsize=(4.8, 4.8))
    rec, prec = pr_curve(y, p_avg)
    ax.plot(rec, prec, color=C_POS, lw=2.2, zorder=3)
    ax.axhline(prevalence, color=C_REF, lw=1.2, ls="--", zorder=2)
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(0, 1.01)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.grid(alpha=0.3)
    ax.text(0.97, prevalence + 0.025,
            f"prevalence = {prevalence:.3f}",
            ha="right", va="bottom", fontsize=9, color=C_REF)
    ax.text(0.03, 0.97,
            f"AUPRC = {ens_pr:.3f}",
            ha="left", va="top", fontsize=10, fontweight="bold",
            bbox=dict(facecolor="white", edgecolor="grey", alpha=0.9))
    ax.set_title("A*02:01-trained XGB on the A*01:01 external set (PR)",
                 fontsize=11)
    fig.tight_layout()
    save(fig, OUT_DIR / "a0101_pr.png",
         f"Precision-recall for the same ensemble predictions. AUPRC "
         f"{ens_pr:.3f} against a random-classifier baseline of "
         f"{prevalence:.3f} (dashed; the a0101 set is "
         f"{100 * prevalence:.1f}% presented) — apparent precision is "
         "mostly class balance, the ROC gain above chance is the "
         "discrimination actually transferred.",
         "a0101_pr_caption.txt")

    # ── 3. score distributions ── ────────────────────────────────────
    fig, ax = plt.subplots(figsize=(5.0, 4.6))
    bins = np.linspace(0, 1, 41)
    ax.hist(p_avg[y == 1], bins=bins, density=True, color=C_POS,
            alpha=0.55, edgecolor="black", linewidth=0.4,
            label="presented")
    ax.hist(p_avg[y == 0], bins=bins, density=True, color=C_NEG,
            alpha=0.55, edgecolor="black", linewidth=0.4,
            label="non-presented")
    ax.axvline(0.5, color="black", lw=1.0, ls=":")
    ax.axvline(youden_t, color=C_REF, lw=1.2, ls="--")
    pos_mean = p_avg[y == 1].mean()
    neg_mean = p_avg[y == 0].mean()
    ax.text(0.5, ax.get_ylim()[1], " t=0.5", ha="left", va="top",
            fontsize=9)
    ax.text(youden_t, ax.get_ylim()[1], f" Youden t={youden_t:.3f}",
            ha="left", va="top", fontsize=9, color=C_REF)
    ax.set_xlabel("Ensemble predicted probability")
    ax.set_ylabel("Density")
    ax.set_xlim(0, 1)
    ax.grid(axis="y", alpha=0.3)
    ax.text(0.02, 0.72,
            f"presented: {pos_mean:.2f} ± {p_avg[y == 1].std():.2f}\n"
            f"non-presented: {neg_mean:.2f} ± {p_avg[y == 0].std():.2f}",
            ha="left", va="top", fontsize=9, transform=ax.transAxes,
            bbox=dict(facecolor="white", edgecolor="grey", alpha=0.9))
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=c, edgecolor="black")
               for c in (C_POS, C_NEG)]
    ax.legend(handles, ["presented", "non-presented"], fontsize=9,
              frameon=False, loc="upper right")
    ax.set_title("Predicted-probability distributions, A*01:01 external set",
                 fontsize=11)
    fig.tight_layout()
    save(fig, OUT_DIR / "a0101_score_dist.png",
         f"Heavy distribution overlap explains the weak thresholded "
         f"metrics: at t=0.5 accuracy "
         f"{met['metrics']['accuracy']:.2f}, MCC "
         f"{met['metrics']['mcc']:.2f}, specificity "
         f"{met['metrics']['specificity']:.2f}; the Youden-optimal "
         f"threshold ({youden_t:.3f}) trades sensitivity for specificity "
         f"(MCC {met['youden']['metrics']['mcc']:.2f}). No threshold "
         "separates the classes — the signal is only in ranking.",
         "a0101_score_dist_caption.txt")

    # ── 4. per-model AUC spread ── ───────────────────────────────────
    fig, ax = plt.subplots(figsize=(5.0, 4.6))
    folds = np.array([int(c.split("_")[1].removeprefix("outer")) for c in model_cols])
    for f in np.unique(folds):
        m = (folds == f).nonzero()[0]
        a_f = [aucs[model_cols[i]] for i in m]
        x_f = np.full(len(m), f, dtype=float)
        ax.scatter(x_f, a_f, s=48, facecolor=C_POS, edgecolor="black",
                   linewidth=0.7, zorder=3)
        ax.hlines(np.mean(a_f), f - 0.28, f + 0.28, color="black",
                  lw=1.1, zorder=4)
    ax.axhline(ens_auc, color=C_REF, lw=1.2, ls="--", zorder=2)
    ax.text(5.45, ens_auc, f" ensemble {ens_auc:.3f}", ha="left",
            va="center", fontsize=9, color=C_REF)
    ax.axhline(0.5, color="black", lw=0.9, ls=":")
    ax.set_xticks(np.unique(folds))
    ax.set_xlabel("Outer fold of the training run (5 inner models each)")
    ax.set_ylabel("AUC-ROC on the a0101 set")
    ax.set_ylim(0.5, max(max(aucs.values()), ens_auc) + 0.03)
    ax.set_xlim(-0.6, len(np.unique(folds)) - 0.4 + 1.1)
    ax.grid(axis="y", alpha=0.3)
    ax.set_title("Per-model transfer is uniformly weak, not fold-specific",
                 fontsize=11)
    fig.tight_layout()
    save(fig, OUT_DIR / "a0101_per_model_auc.png",
         f"All {len(model_cols)} inner models score {per_mean:.3f} ± "
         f"{per_std:.3f} (min {min(aucs.values()):.3f}, max "
         f"{max(aucs.values()):.3f}) — the A*02:01 → A*01:01 transfer "
         "deficit is consistent across the whole nested-CV ensemble, "
         "not driven by one fold. Black ticks = per-fold means; dotted "
         "line = chance.",
         "a0101_per_model_auc_caption.txt")

    print(f"\nAll figures + captions in {OUT_DIR}")


if __name__ == "__main__":
    main()
