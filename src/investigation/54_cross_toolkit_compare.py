#!/usr/bin/env python3
"""
54_cross_toolkit_compare.py
Full-data head-to-head: ESM-C-600M (<pad> fill) vs ESM-IF (BOS/EOS-repeat).

Two-bar figure + one stars-only DeLong bracket (paired, pooled OOF,
Holm over the 1-pair family -> p_adj == p). Subset version is NOT
computable: the toolkits' padded masks differ (1443 vs 1442 rows), so
this figure is full-dataset only (n = 46617, pre-h6/rmdup split —
requires THESIS_VARIANT=none).

Bars read the pooled OOF AUC straight from the two padmode_choice
JSONs (the same runs behind padmode_data_compare_auc_roc.png).

Outputs (into runs/padmode_choice/plots/):
    cross_toolkit_full_auc.png          bars + bracket
    cross_toolkit_full_auc.csv          sidecar
    cross_toolkit_full_auc_caption.txt  stats + caveats (no in-image text)

Usage:
    THESIS_VARIANT=none env_esmc/bin/python src/investigation/54_cross_toolkit_compare.py
"""

import csv
import glob
import json
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
PIPELINE_DIR = SRC_DIR.parent / "pipeline" / "python"
for p in (str(SRC_DIR), str(PIPELINE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

from config import PROJECT_ROOT, SPLIT_DATA_PATH  # noqa: E402

FLAT = PROJECT_ROOT / "runs" / "padmode_choice" / "models" / "flat"
OUT_DIR = PROJECT_ROOT / "runs" / "padmode_choice" / "plots"

ARMS = [
    # (key, glob part, label, color)
    ("esmc", "cv_results_xgb_emb_esmc_win_padtoken_pca6389_flat_*.json",
     "ESM-C 600M\n<pad>", "#C95461"),
    ("esmif", "cv_results_xgb_emb_esmif_eos_bos_repeat_pca4308_flat_*.json",
     "ESM-IF\nBOS/EOS-repeat", "#4477AA"),
]

# sanity targets from the 2026-12 cross-toolkit run (15_'s pad_vs family)
DELTA_REF = -0.0551      # esmif - esmc, pooled OOF
P_REF = 1.27e-92


# ── paired DeLong (proven pattern, inlined like 23_pool_delong.py) ──
def delong_structure(y, p):
    pos = p[y == 1]
    neg = p[y == 0]
    m, n = len(pos), len(neg)
    neg_sorted = np.sort(neg)
    left = np.searchsorted(neg_sorted, pos, side="left")
    right = np.searchsorted(neg_sorted, pos, side="right")
    v10 = (left + 0.5 * (right - left)) / n
    pos_sorted = np.sort(pos)
    leftp = np.searchsorted(pos_sorted, neg, side="left")
    rightp = np.searchsorted(pos_sorted, neg, side="right")
    v01 = 1.0 - (leftp + 0.5 * (rightp - leftp)) / m
    return v10, v01


def delong_test(y, p_a, p_b):
    v10a, v01a = delong_structure(y, p_a)
    v10b, v01b = delong_structure(y, p_b)
    auc_a, auc_b = float(v10a.mean()), float(v10b.mean())
    m, n = len(v10a), len(v01a)
    var_d = (np.var(v10a, ddof=1) / m + np.var(v01a, ddof=1) / n
             + np.var(v10b, ddof=1) / m + np.var(v01b, ddof=1) / n
             - 2.0 * (np.cov(v10a, v10b, ddof=1)[0, 1] / m
                      + np.cov(v01a, v01b, ddof=1)[0, 1] / n))
    return auc_a, auc_b, float(var_d)


def reconstruct_oof(path, folds, n):
    with open(path) as fh:
        res = json.load(fh)
    probs = np.full(n, np.nan)
    for fk, entry in res["outer_val_predictions"].items():
        mask = folds == int(fk)
        probs[mask] = np.asarray(entry["y_prob"], dtype=float)
    if np.isnan(probs).any():
        raise ValueError(f"{path.name}: rows never predicted")
    return probs


def stars(p):
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def main():
    df = pd.read_csv(SPLIT_DATA_PATH, usecols=["label", "fold"])
    y = df["label"].to_numpy()
    folds = df["fold"].to_numpy()
    n = len(df)
    if n != 46617:
        raise SystemExit(
            f"n={n}, expected 46617 (pre-h6/rmdup split) — "
            "run with THESIS_VARIANT=none")

    probs, labels, colors = {}, [], []
    for key, pattern, label, color in ARMS:
        hits = sorted(glob.glob(str(FLAT / pattern)))
        if not hits:
            raise SystemExit(f"no JSON for {key}: {pattern}")
        probs[key] = reconstruct_oof(Path(hits[-1]), folds, n)
        labels.append(label)
        colors.append(color)

    auc_esmc, auc_esmif, var_d = delong_test(y, probs["esmc"], probs["esmif"])
    assert abs(auc_esmc - roc_auc_score(y, probs["esmc"])) < 1e-12
    assert abs(auc_esmif - roc_auc_score(y, probs["esmif"])) < 1e-12
    delta = auc_esmif - auc_esmc              # ESM-IF minus ESM-C
    se = float(np.sqrt(var_d))
    z = delta / se
    p = 2 * norm.sf(abs(z))
    p_adj = p                                 # Holm over a 1-pair family
    ci_lo, ci_hi = delta - 1.96 * se, delta + 1.96 * se

    assert abs(delta - DELTA_REF) < 5e-4, (delta, DELTA_REF)
    assert abs(np.log10(p) - np.log10(P_REF)) < 0.05, (p, P_REF)
    print(f"  AUC ESM-C={auc_esmc:.4f}  ESM-IF={auc_esmif:.4f}  "
          f"delta={delta:+.4f}  se={se:.4f}  z={z:.2f}  p={p:.4g}")

    # ── figure ──────────────────────────────────────────────────────
    x = np.arange(2)
    values = [auc_esmc, auc_esmif]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.bar(x, values, color=colors, width=0.62, edgecolor="black",
           linewidth=0.5)
    for xi, v in zip(x, values):
        ax.text(xi, v + 0.005, f"{v:.3f}", ha="center", va="bottom",
                fontsize=9)
    ax.set_ylim(0, 1.0)

    y_br = max(values) * 1.08
    ax.plot([x[0], x[0], x[1], x[1]],
            [y_br * 0.985, y_br, y_br, y_br * 0.985],
            color="black", lw=0.9)
    ax.text(x.mean(), y_br + 0.012, stars(p_adj),
            ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("CV-AUC", fontsize=12)
    ax.set_title("XGBoost comparison of ESM-C and ESM-IF", fontsize=16)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    png = OUT_DIR / "cross_toolkit_full_auc.png"
    fig.savefig(png, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Saved: {png}")

    csvp = OUT_DIR / "cross_toolkit_full_auc.csv"
    with open(csvp, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["bar", "auc_roc", "n_rows"])
        for lbl, v in zip(labels, values):
            w.writerow([lbl.replace("\n", " "), f"{v:.6f}", n])
    print(f"  Saved: {csvp}")

    cap = OUT_DIR / "cross_toolkit_full_auc_caption.txt"
    cap.write_text(
        f"XGBoost comparison of ESM-C and ESM-IF on the full dataset "
        f"(n = {n:,}; nested CV, pooled out-of-fold predictions; "
        f"pre-h6/rmdup split). Bars: pooled AUC-ROC, ESM-C-600M windows "
        f"with <pad> fill = {auc_esmc:.4f}; ESM-IF with BOS/EOS-repeat "
        f"fill at 90% EV (k = 4308) = {auc_esmif:.4f}. Bracket: paired "
        f"DeLong test for correlated ROC curves on identical rows, "
        f"delta-AUC (ESM-IF minus ESM-C) = {delta:.4f} "
        f"(95% CI [{ci_lo:.4f}, {ci_hi:.4f}]), z = {z:.2f}, "
        f"p_adj = {p:.3g} (Holm-adjusted within the 1-pair cross-toolkit "
        f"family, so p_adj = p). Inference is conditional on a single CV "
        f"partition (random_state = 42); no subset version is shown "
        f"because the toolkits' padded masks differ (1443 vs 1442 rows).\n"
    )
    print(f"  Saved: {cap}")


if __name__ == "__main__":
    main()
