#!/usr/bin/env python3
"""52_a02_delong.py — paired DeLong within each A02-supertype facet.

Feeds the A02-supertype bar panel (51_cross_allele_heatmap.R) with its
significance annotation. Within ONE fixed dataset (facet), the native
model's out-of-fold CV predictions and the A02-partner donor model's
external predictions cover the SAME rows (label alignment is asserted
below) — exactly DeLong's paired, same-test-set regime. Cross-dataset
comparisons stay descriptive (the 49 collector matrix); they are never
tested here.

Facets (all-default models, no Optuna):
  A*02:01 data: native = legacy r19_rmdup/h6 def a0201 (the matrix's own
                a0201 model), donor = a0207 model (reverse scoring)
  A*02:07 data: native = runs/a0207_baseline def a0207,
                donor = def a0201 model (bare run-tag external scoring)

DeLong util copied verbatim from 15_padmode_significance.py (repo
convention). Writes results/tables/a02_delong.csv.

Usage (server, repo root, seconds — no sbatch needed):
  env_esmc_server/bin/python src/investigation/52_a02_delong.py
"""

import glob
import json
import math
import os

import numpy as np
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

FACETS = [
    # facet          folds csv                                        native cv_results glob (def tag only)          donor predictions glob (def tag only)
    ("hla_a0201",
     "data/processed/df_all_with_folds_flank5_rmdup_updated_h6_pepcut1.csv",
     "runs/r19_rmdup/h6/models/flat/cv_results_xgb_blosum50_flat_*.json",
     "data/processed/predictions/a0207_xgb_blosum50_flat_external_predictions_*.csv"),
    ("hla_a0207",
     "data/processed/hla_a0207/df_all_with_folds_updated_h6_pepcut1.csv",
     "runs/a0207_baseline/models/flat/cv_results_a0207_*.json",
     "data/processed/hla_a0207/predictions/xgb_blosum50_flat_external_predictions_*.csv"),
]

# Known values from the verified matrix (49 collector) — hard guards that
# the DEF artifacts were picked, never tuned (_xgblr) ones.
KNOWN = {"hla_a0201": (0.7688, 0.5956), "hla_a0207": (0.7469, 0.6710)}


# ── DeLong util (verbatim from 15_padmode_significance.py) ─────────────
def delong_structure(y: np.ndarray, p: np.ndarray):
    """DeLong V10 (positives) and V01 (negatives) structure terms."""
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


def delong_test(y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray):
    """Paired DeLong for two correlated AUCs on the same rows.

    Returns auc_a, auc_b, delta, z, p, ci95_lo, ci95_hi. Conditional
    (scores fixed) variance; two-sided p via erfc.
    """
    v10a, v01a = delong_structure(y, p_a)
    v10b, v01b = delong_structure(y, p_b)
    auc_a, auc_b = float(v10a.mean()), float(v10b.mean())
    m, n = len(v10a), len(v01a)
    s10a = np.var(v10a, ddof=1) / m
    s10b = np.var(v10b, ddof=1) / m
    s01a = np.var(v01a, ddof=1) / n
    s01b = np.var(v01b, ddof=1) / n
    cov10 = np.cov(v10a, v10b, ddof=1)[0, 1] / m
    cov01 = np.cov(v01a, v01b, ddof=1)[0, 1] / n
    var_d = s10a + s01a + s10b + s01b - 2.0 * (cov10 + cov01)
    se = math.sqrt(var_d)
    delta = auc_a - auc_b
    z = delta / se
    p = math.erfc(abs(z) / math.sqrt(2))
    return auc_a, auc_b, delta, z, p, delta - 1.96 * se, delta + 1.96 * se


def heal(path: str) -> None:
    """hub2 negative-dentry poison heal: bare readdir before first open."""
    os.listdir(os.path.dirname(path))


def no_tuned(paths):
    return [p for p in sorted(paths) if "xgblr" not in os.path.basename(p)]


def facet(dataset, folds_csv, ovp_glob, donor_glob):
    heal(folds_csv)
    nat = json.load(open(no_tuned(glob.glob(ovp_glob))[-1]))
    fdf = pd.read_csv(folds_csv)
    fcol = [c for c in fdf.columns if "fold" in c.lower()][0]
    lcol = [c for c in fdf.columns if c.lower() == "label"][0]
    don = pd.read_csv(no_tuned(glob.glob(donor_glob))[-1])

    ovp = nat["outer_val_predictions"]
    assert len(fdf) == len(don) == sum(len(e["y_true"]) for e in ovp.values()), \
        f"{dataset}: row-count mismatch folds={len(fdf)} donor={len(don)}"

    n = len(fdf)
    y = np.empty(n)
    p_nat = np.empty(n)
    for fk, e in ovp.items():
        m = (fdf[fcol] == int(fk)).to_numpy()
        assert list(e["y_true"]) == list(fdf.loc[m, lcol]), \
            f"{dataset}: native/folds label mismatch fold {fk}"
        assert list(e["y_true"]) == list(don.loc[m, "label"]), \
            f"{dataset}: donor row-order mismatch fold {fk}"
        y[m] = e["y_true"]
        p_nat[m] = e["y_prob"]
    p_don = don["prob_avg"].to_numpy(dtype=float)

    a, b, d, z, p, lo, hi = delong_test(y, p_nat, p_don)
    print(f"\n[{dataset}] n={n} (pos={int(y.sum())}) native={a:.4f} donor={b:.4f}")
    print(f"  delta={d:+.4f}  z={z:+.1f}  p={p:.3g}  95% CI [{lo:.4f}, {hi:.4f}]")

    nat_auc, don_auc = KNOWN[dataset]
    assert abs(b - don_auc) < 1e-4, f"{dataset}: donor AUC != matrix cell"
    assert abs(a - nat_auc) < 0.005, f"{dataset}: native pooled AUC != CV summary"
    return dict(dataset=dataset, n_rows=n, n_pos=int(y.sum()),
                native_model=dataset, donor_model="hla_a0207" if dataset == "hla_a0201" else "hla_a0201",
                auc_native=a, auc_donor=b, delta_auc=d, z=z, p_delong=p,
                ci95_lo=lo, ci95_hi=hi)


def main():
    os.chdir(REPO)
    rows = [facet(*spec) for spec in FACETS]
    out = pd.DataFrame(rows)
    out_path = os.path.join("results", "tables", "a02_delong.csv")
    out.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")
    print("\nALL ALIGNMENT + AUC ASSERTS PASS")


if __name__ == "__main__":
    main()
