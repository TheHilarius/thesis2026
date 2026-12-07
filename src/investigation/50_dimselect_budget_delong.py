#!/usr/bin/env python3
"""50_dimselect_budget_delong.py
Within-campaign paired DeLong: the ESM-C 6B dimselect budget pin (N=1437)
vs the full-width raw arm — plus all 7 ladder rungs vs raw.

All arms are official 04_modelling nested CV on the SAME 45,278 rows with
the SAME h6_pepcut1 folds (campaign runs/dimselect_flank5_6b_rmdup_h6,
submitted with THESIS_VARIANT=flank5_rmdup and
--split df_all_with_folds_flank5_rmdup_updated_h6_pepcut1.csv), so the
pooled OOF vectors are row-aligned and the paired DeLong is exact.

Statistical protocol (verbatim from 18_encodings_sweep_delong, same as
48_xgb_optuna_delong):
  * bar values = pooled OOF AUC (roc_auc_score on concatenated outer-fold
    predictions) — the same vector DeLong tests
  * paired DeLong two-sided z, dimselect-vs-raw, one pair per ladder rung
  * Holm over the 7-comparison family
  * the 300M anchor (dimselect-643, same campaign) is reported as context
    only — NOT part of the family

Emits:
  runs/dimselect_flank5_6b_rmdup_h6/results/dimselect_budget_delong.tsv

Usage (repo root; canon env pinned so DEFAULT_SPLIT_PATH is the h6 CSV):
  THESIS_VARIANT=flank5_rmdup \
    python src/investigation/50_dimselect_budget_delong.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import importlib.util
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

SRC_DIR = Path(__file__).resolve().parent
PIPELINE_DIR = SRC_DIR.parent / "pipeline" / "python"
for p in (str(SRC_DIR), str(PIPELINE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from config import DEFAULT_SPLIT_PATH, FOLD_COL, LABEL_COL, PROJECT_ROOT  # noqa: E402

# ── proven stats: reuse 18_encodings_sweep_delong (reconstruct/delong/holm) ──
_spec = importlib.util.spec_from_file_location(
    "d18", SRC_DIR / "18_encodings_sweep_delong.py")
d18 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(d18)

CAMPAIGN = PROJECT_ROOT / "runs" / "dimselect_flank5_6b_rmdup_h6"
OUT_TSV = CAMPAIGN / "results" / "dimselect_budget_delong.tsv"

RAW_GLOB = ("models/flat_raw/"
            "cv_results_xgb_emb_esmc6b_win_padtoken_flat_raw_*.json")
LADDER_GLOB = ("models/dimselect/"
               "cv_results_xgb_emb_esmc6b_win_padtoken_dimselect_top*.json")
ANCHOR_GLOB = ("models/dimselect/"
               "cv_results_xgb_emb_esmc300m_win_padtoken_dimselect_top643_*.json")


def latest(glob_pat: str) -> Path | None:
    hits = sorted((CAMPAIGN / glob_pat).parent.glob(Path(glob_pat).name))
    return hits[-1] if hits else None


def load_arm(path: Path, fold_vec, y, tag):
    res = json.loads(path.read_text())
    if "outer_val_predictions" not in res:
        sys.exit(f"FATAL: {path.name} has no outer_val_predictions")
    probs = d18.reconstruct(res, fold_vec, y, tag)
    outer = [float(m["auc_roc"]) for m in res["outer_val_metrics"]]
    assert len(outer) == 6, f"{tag}: expected 6 outer folds"
    pooled = float(roc_auc_score(y, probs))
    reported = float(res["cv_summary"]["auc_roc"]["mean"])
    assert abs(pooled - reported) < 0.002, (
        f"{tag}: pooled OOF {pooled:.4f} vs cv_summary {reported:.4f}")
    n_feats = int(res["config"]["n_features"])
    print(f"  [OK] {tag:<16} pooled AUC={pooled:.4f} "
          f"(fold-std {np.std(outer, ddof=1):.4f}, {n_feats} feats)  "
          f"{path.name}")
    return {"probs": probs, "pooled": pooled,
            "outer_std": float(np.std(outer, ddof=1)),
            "n_feats": n_feats, "file": path.name}


def main():
    print(f"Split (fold_vec source): {DEFAULT_SPLIT_PATH}")
    if "updated_h6_pepcut1" not in str(DEFAULT_SPLIT_PATH):
        sys.exit("FATAL: split is not the h6_pepcut1 canon — run with "
                 "THESIS_VARIANT=flank5_rmdup (see docstring)")
    df_split = pd.read_csv(DEFAULT_SPLIT_PATH)
    fold_vec = df_split[FOLD_COL].to_numpy()
    y = df_split[LABEL_COL].to_numpy(dtype=int)

    raw_path = latest(RAW_GLOB)
    if raw_path is None:
        sys.exit(f"FATAL: no flat_raw cv_results under {CAMPAIGN}")
    print("\nLoading arms (pooled OOF reconstruction):")
    raw = load_arm(raw_path, fold_vec, y, "flat_raw")

    ladder = {}
    for hit in sorted((CAMPAIGN / LADDER_GLOB).parent.glob(
            Path(LADDER_GLOB).name)):
        m = re.search(r"_top(\d+)_xgb_", hit.name)
        if not m:
            continue
        n = int(m.group(1))
        if n in ladder:                      # reruns: keep the latest
            continue
        ladder[n] = load_arm(hit, fold_vec, y, f"dimselect-{n}")
    if not ladder:
        sys.exit(f"FATAL: no dimselect cv_results under {CAMPAIGN}")
    print(f"  ladder rungs: {sorted(ladder)}")

    anchor_path = latest(ANCHOR_GLOB)
    anchor = None
    if anchor_path is not None:
        anchor = load_arm(anchor_path, fold_vec, y, "anchor-300m-643")

    print("\nPaired DeLong vs flat_raw (Holm over the 7 rungs):")
    rows = []
    for n in sorted(ladder):
        arm = ladder[n]
        _, _, delta, se, z, p = d18.delong_full(y, arm["probs"],
                                                raw["probs"])
        rows.append({"arm": f"dimselect-{n}", "n_dims": n,
                     "n_features": arm["n_feats"],
                     "pooled_auc": arm["pooled"], "outer_std": arm["outer_std"],
                     "delta_vs_raw": delta, "se": se, "z": z, "p": p,
                     "source_file": arm["file"]})
    p_holm = d18.holm_adjust([r["p"] for r in rows])
    for r, ph in zip(rows, p_holm):
        r["p_holm"] = ph
        r["star"] = d18.stars(ph)
        print(f"  dimselect-{r['n_dims']:<5} delta={r['delta_vs_raw']:+.4f}  "
              f"p={r['p']:.3e}  Holm p={r['p_holm']:.3e}  {r['star']}")

    OUT_TSV.parent.mkdir(parents=True, exist_ok=True)
    cols = ["arm", "n_dims", "n_features", "pooled_auc", "outer_std",
            "delta_vs_raw", "se", "z", "p", "p_holm", "star", "source_file"]
    with open(OUT_TSV, "w") as fh:
        fh.write("\t".join(cols) + "\n")
        fh.write("\t".join(
            ["flat_raw", str(48640 // 19), str(raw["n_feats"]),
             f"{raw['pooled']:.6f}", f"{raw['outer_std']:.6f}",
             "0", "-", "-", "-", "-", "-", raw["file"]]) + "\n")
        for r in rows:
            fh.write("\t".join(str(r[c]) if isinstance(r[c], str)
                               else f"{r[c]:.6g}" for c in cols) + "\n")
        if anchor is not None:
            fh.write("\t".join(
                ["anchor-300m-643 (context)", str(643), str(anchor["n_feats"]),
                 f"{anchor['pooled']:.6f}", f"{anchor['outer_std']:.6f}",
                 "-", "-", "-", "-", "-", "-", anchor["file"]]) + "\n")
    print(f"\nTable -> {OUT_TSV}")

    pin = next(r for r in rows if r["n_dims"] == 1437) if 1437 in ladder \
        else None
    if pin is not None:
        verdict = "TIES raw" if pin["p_holm"] >= 0.05 else \
            ("ABOVE raw" if pin["delta_vs_raw"] > 0 else "below raw")
        print(f"\nPIN VERDICT: N=1437 vs flat_raw: "
              f"delta={pin['delta_vs_raw']:+.4f}, Holm p={pin['p_holm']:.3e} "
              f"({pin['star']}) -> {verdict} at 27,303/48,640 feats")
    print("\nDONE")


if __name__ == "__main__":
    main()
