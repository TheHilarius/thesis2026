#!/usr/bin/env python3
"""
50_handcrafted_helping_h6.py
Does-the-handcrafted-layer-help figure for the FINAL model improvements
section: XGB+BLOSUM50 defaults vs XGB+BLOSUM50+handcrafted defaults on the
post-fix dataset (flank5_rmdup + updated homology split h6/pepcut1), i.e.
the pre-Optuna model. Reuses the two existing nested-CV arms instead of
rerunning anything:

  blosum50            runs/r19_rmdup/h6/models/flat/..._004521.json
  handcrafted_blosum50 runs/xgb_hc_baseline/models/flat/..._102808.json

Both arms are pinned by exact filename (no newest-mtime glob) so a future
rerun under the same dirs can never silently swap the thesis figure's data.

Regenerates runs/r19_rmdup/plots/handcrafted_helping_h6.{png,csv} and the
handcrafted_helping_h6_caption.txt thesis caption (captions live OUTSIDE
figures, same convention as 44_/48_).

Usage (repo root):
    python src/investigation/50_handcrafted_helping_h6.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUN_ROOT = PROJECT_ROOT / "runs" / "r19_rmdup"
SPLIT = (PROJECT_ROOT / "data" / "processed" /
         "df_all_with_folds_flank5_rmdup_updated_h6_pepcut1.csv")
N_ROWS, N_FOLDS, N_POS = 45278, 6, 21127

# explicit arm files: (label, json, colour)
# colours chain to the Optuna figure (48_): blosum50 defaults = Tol indigo
# #332288 (h6 dataset identity, same run), handcrafted pair = Tol sand
# #DDCC77 (= d19.C_EXP, the 48_ hc_def bar)
ARMS = [
    ("BLOSUM50",
     PROJECT_ROOT / "runs" / "r19_rmdup" / "h6" / "models" / "flat" /
     "cv_results_xgb_blosum50_flat_20261114_004521.json",
     "#332288"),
    ("BLOSUM50 + handcrafted",
     PROJECT_ROOT / "runs" / "xgb_hc_baseline" / "models" / "flat" /
     "cv_results_xgb_handcrafted_blosum50_flat_20261126_102808.json",
     "#DDCC77"),
]

import importlib.util

spec = importlib.util.spec_from_file_location(
    "d18", PROJECT_ROOT / "src" / "investigation" / "18_encodings_sweep_delong.py")
d18 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d18)


def oof_aligned(json_path: Path, fold: np.ndarray, lab: np.ndarray):
    """Rebuild pooled OOF (y, p); aborts unless folds are in split order."""
    ev = json.load(open(json_path))["outer_val_predictions"]
    y = np.empty(len(fold), dtype=int)
    p = np.empty(len(fold))
    for fk, e in ev.items():
        pos = np.where(fold == int(fk))[0]
        yt = np.asarray(e["y_true"])
        if len(pos) != len(yt) or not (yt == lab[pos]).all():
            sys.exit(f"FATAL: fold {fk} in {json_path.name} not in split order")
        y[pos] = yt
        p[pos] = np.asarray(e["y_prob"])
    return y, p


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    split = pd.read_csv(SPLIT)
    fold = split["fold"].to_numpy(dtype=int)
    lab = split["label"].to_numpy(dtype=int)
    if len(split) != N_ROWS or len(set(fold)) != N_FOLDS or lab.sum() != N_POS:
        sys.exit(f"FATAL: split {SPLIT.name} n={len(split)} folds="
                  f"{len(set(fold))} pos={lab.sum()} -- expected "
                  f"{N_ROWS}/{N_FOLDS}/{N_POS}")
    print(f"Split: {SPLIT.name}  n={len(split)}  pos={int(lab.sum())}  "
          f"folds={N_FOLDS}")

    xs, vals, errs, colors = [], [], [], []
    oof = {}
    for x, (label, jp, color) in enumerate(ARMS):
        if not jp.exists():
            sys.exit(f"FATAL: missing arm {jp}")
        d = json.load(open(jp))
        s = d["cv_summary"]["auc_roc"]
        m, sd = float(s["mean"]), float(s["std"])
        xs.append(x)
        vals.append(m)
        errs.append(sd)
        colors.append(color)
        oof[x] = oof_aligned(jp, fold, lab)
        print(f"  {label:<24} AUC {m:.4f} ± {sd:.4f}  ({jp.name})")

    if not (oof[0][0] == oof[1][0]).all():
        sys.exit("FATAL: labels differ between arms (row order?)")
    y = oof[0][0]
    # delta = (hc+blosum) - blosum: positive = handcrafted layer helps
    _, _, delta, _, z, p = d18.delong_full(y, oof[1][1], oof[0][1])
    p_adj = d18.holm_adjust(np.array([p]))[0]
    print(f"DeLong handcrafted effect: delta={delta:+.4f} z={z:+.2f} "
          f"p={p:.4g} p_adj={p_adj:.4g} {d18.stars(float(p_adj))}")

    fig, ax = plt.subplots(figsize=(4.6, 4.8))
    d18._padmode_bars(ax, xs, vals, errs, colors)
    d18._padmode_brackets(ax, [(0, 1, float(p), float(p_adj))], vals)
    ax.set_xticks(xs)
    ax.set_xticklabels(["BLOSUM50", "BLOSUM50 +\nhandcrafted"], fontsize=9.5)

    # caption lives OUTSIDE the figure: printed + caption.txt
    caption = (
        "flank5_rmdup (19aa dedup, n=45,278) with the updated homology split "
        "(pepcut1, c=6); XGB nested CV, default hyperparameters (pre-Optuna), "
        "6 folds; paired DeLong on identical rows. Adding the handcrafted "
        f"layer changes AUC by {delta:+.4f} (z={z:+.2f}, p={p:.3g}). The "
        "~0.002-AUC DeLong detection threshold sits below the outer-fold SD "
        f"(~{errs[0]:.3f}), so a delta of this size stays immaterial "
        "regardless of significance.")
    out_caption = RUN_ROOT / "plots" / "handcrafted_helping_h6_caption.txt"
    out_caption.write_text(caption + "\n")
    print(f"  Caption -> {out_caption}")
    print(f"  CAPTION: {caption}")
    d18._finish_padmode(
        fig, ax,
        "Do handcrafted features help the final model?",
        RUN_ROOT / "plots" / "handcrafted_helping_h6.png",
        [])  # x-tick labels already name both bars; a legend would duplicate

    out_csv = RUN_ROOT / "plots" / "handcrafted_helping_h6.csv"
    with open(out_csv, "w") as f:
        f.write("arm,auc_mean,auc_std,json\n")
        for x, (label, jp, _c) in enumerate(ARMS):
            f.write(f'"{label}",{vals[x]:.6f},{errs[x]:.6f},{jp.name}\n')
        f.write(f"delong_hc_minus_blosum,,,{delta:.6f},{p:.6g}\n")
    print(f"Saved: {out_csv}")


if __name__ == "__main__":
    main()
