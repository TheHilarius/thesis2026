"""
49_cross_allele_matrix.py
Assemble the cross-allele external-validation matrix (the "grid") from
the timestamped metrics JSONs written by 14_predict_external.py, plus
the home-CV diagonal from each training campaign's cv_results.

Grid: rows = trained allele (model), columns = scored dataset allele.
  - diagonal    = home nested-CV AUC (cv_results_<tag>_*.json ->
                  cv_summary.auc_roc.mean) — a model never appears in
                  its own column as an external score (14 refuses it)
  - off-diagonal = external ensemble AUC (external_metrics_*.json ->
                  metrics.auc_roc), newest timestamp per cell; Optuna-
                  tuned run-tags (_xgblr...) are EXCLUDED by default
                  (def-only policy; --include-tuned opts back in)

Sources (all under --root):
  data/processed/hla_<T>/predictions/*_external_metrics_*.json
      per-allele datasets (T != hla0201); the untimestamped legacy
      xgb_blosum50_flat_external_metrics.json (a0101) is also read.
  data/processed/predictions/*_external_metrics_*.json
      the a0201 dataset (reverse mode; edition "hla0201").
  runs/r19_rmdup/h6/models/flat/cv_results_xgb_blosum50_flat_*.json
      a0201 home CV (def campaign).
  runs/<T>_baseline/models/flat/cv_results_<T>_xgb_blosum50_flat_*.json
      per-allele home CV (default XGB blosum50 campaigns).

Outputs (--out-dir, default results/tables):
  cross_allele_matrix.csv   wide AUC grid ("" = cell not scored yet)
  cross_allele_matrix.json  full report: per-cell AUC/AUPRC/MCC, n_rows,
                            pos/neg, run_tag, model_dir, kind
                            (home_cv | external), timestamp, sources.

Usage (repo root):
    python src/investigation/49_cross_allele_matrix.py
    python src/investigation/49_cross_allele_matrix.py --out-dir /tmp/x
"""

import argparse
import glob
import json
import os
from datetime import datetime

# 19 alleles: original 13 + the six A02-family allomorphs
# (2026-12-10; A02 block scored by run_cross_allele_grid.sh — cells
#  outside it stay "" until any future full-19 grid run).
ALLELES = [
    "hla0201",
    "hla_a0101", "hla_a0207",
    "hla_a0202", "hla_a0203", "hla_a0204",
    "hla_a0205", "hla_a0206", "hla_a0211",
    "hla_a0301", "hla_a2402", "hla_a2902",
    "hla_a3001", "hla_b0702", "hla_b0801", "hla_b1501", "hla_b2705",
    "hla_b4402", "hla_b5701",
]
# run-tag prefixes of non-0201-trained models (04_modelling: ALLELE[4:]_)
PREFIXES = {a[4:]: a for a in ALLELES if a != "hla0201"}
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def model_allele(run_tag):
    """a0101_xgb_... -> hla_a0101; unprefixed xgb_... -> hla0201."""
    head = run_tag.split("_", 1)[0]
    return PREFIXES.get(head, "hla0201")


def newest_by_cell(cells):
    """{(model, dataset): cell} keeping the newest timestamp per key."""
    best = {}
    for key, cell in cells.items():
        old = best.get(key)
        if old is None or cell["timestamp"] >= old["timestamp"]:
            best[key] = cell
    return best


def read_external(root, include_tuned=False):
    """Scan external metrics JSONs. By default Optuna-tuned run-tags
    (04_modelling's tuned naming carries the '_xgblr' marker) are
    EXCLUDED — the matrix policy is all-default models, matching the
    pre-Optuna a0201 baseline row. --include-tuned opts back in."""
    cells = {}
    patterns = [
        os.path.join(root, "data", "processed", "hla_*", "predictions",
                     "*_external_metrics_*.json"),
        os.path.join(root, "data", "processed", "hla_a0101", "predictions",
                     "xgb_blosum50_flat_external_metrics.json"),
        os.path.join(root, "data", "processed", "predictions",
                     "*_external_metrics_*.json"),
    ]
    for pat in patterns:
        for p in glob.glob(pat):
            try:
                with open(p) as f:
                    d = json.load(f)
            except (OSError, json.JSONDecodeError):
                continue
            if not include_tuned and "xgblr" in d["run_tag"]:
                continue  # Optuna-tuned model — def-only policy
            m = model_allele(d["run_tag"])
            dataset = d["edition"]
            if m not in ALLELES or dataset not in ALLELES or m == dataset:
                continue
            cell = {
                "kind": "external",
                "auc_roc": d["metrics"]["auc_roc"],
                "auc_pr": d["metrics"].get("auc_pr"),
                "mcc": d["metrics"].get("mcc"),
                "n_rows": d["n_rows"], "n_pos": d["n_pos"], "n_neg": d["n_neg"],
                "run_tag": d["run_tag"], "model_dir": d["model_dir"],
                "timestamp": d["timestamp"],
            }
            # newest timestamp wins per (model, dataset) cell
            old = cells.get((m, dataset))
            if old is None or cell["timestamp"] >= old["timestamp"]:
                cells[(m, dataset)] = cell
    return newest_by_cell(cells)


def read_home_cv(root):
    """Diagonal = home nested-CV AUC. Explicit sources only — the a0201
    r19_rmdup def campaign and the per-allele <T>_baseline campaigns —
    so unrelated 0201 campaigns (grids, optuna variants) can never
    leak into the diagonal."""
    cells = {}

    def add(m, p, d):
        s = d["cv_summary"]["auc_roc"]
        cells[m] = {
            "kind": "home_cv",
            "auc_roc": s["mean"], "auc_roc_std": s.get("std"),
            "auc_pr": d["cv_summary"].get("auc_pr", {}).get("mean"),
            "n_rows": None, "n_pos": None, "n_neg": None,
            "run_tag": d.get("model_key", "") + "_" + d.get("features_key", ""),
            "model_dir": os.path.dirname(p),
            "timestamp": os.path.basename(p),
        }

    # a0201 diagonal: the r19_rmdup default campaign
    for p in glob.glob(os.path.join(
            root, "runs", "r19_rmdup", "h6", "models", "flat",
            "cv_results_xgb_blosum50_flat_*.json")):
        with open(p) as f:
            add("hla0201", p, json.load(f))

    # per-allele diagonals: runs/<T>_baseline campaigns only
    for short, full in PREFIXES.items():
        for p in glob.glob(os.path.join(
                root, "runs", f"{short}_baseline", "models", "flat",
                f"cv_results_{short}_xgb_blosum50_flat_*.json")):
            with open(p) as f:
                add(full, p, json.load(f))
    return cells


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--root", default=REPO, help="repo root (default: script's repo)")
    ap.add_argument("--out-dir", default=None,
                    help="output dir (default: <root>/results/tables)")
    ap.add_argument("--include-tuned", action="store_true",
                    help="also accept Optuna-tuned run-tags (_xgblr...); "
                         "default excludes them (def-only comparison "
                         "policy)")
    args = ap.parse_args()
    root = args.root
    out_dir = args.out_dir or os.path.join(root, "results", "tables")
    os.makedirs(out_dir, exist_ok=True)

    ext = read_external(root, include_tuned=args.include_tuned)
    diag = read_home_cv(root)

    cells = {m: {} for m in ALLELES}
    for (m, d), c in ext.items():
        cells[m][d] = c
    for m, c in diag.items():
        cells[m][m] = c

    # ── CSV: wide AUC grid ────────────────────────────────────────────────
    csv_path = os.path.join(out_dir, "cross_allele_matrix.csv")
    with open(csv_path, "w") as f:
        f.write("model\\dataset," + ",".join(ALLELES) + "\n")
        for m in ALLELES:
            row = []
            for d in ALLELES:
                c = cells[m].get(d)
                row.append(f"{c['auc_roc']:.4f}" if c else "")
            f.write(m + "," + ",".join(row) + "\n")

    # ── JSON: full report ─────────────────────────────────────────────────
    n_ext = sum(1 for m in cells for d in cells[m] if cells[m][d]["kind"] == "external")
    report = {
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "root": os.path.abspath(root),
        "alleles": ALLELES,
        "n_external_cells": n_ext,
        "n_home_cv_cells": sum(1 for m in diag if m in cells and m in cells[m]),
        "expected_full_grid": len(ALLELES) * (len(ALLELES) - 1),
        "missing_external_pairs": [
            [m, d] for m in ALLELES for d in ALLELES
            if m != d and not (cells[m].get(d, {}) or {}).get("kind") == "external"
        ],
        "cells": {m: {d: cells[m][d] for d in cells[m] if d in cells[m]}
                  for m in ALLELES},
    }
    json_path = os.path.join(out_dir, "cross_allele_matrix.json")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)

    # ── console grid ─────────────────────────────────────────────────────
    print(f"{'model\\dataset':>14}" + "".join(f"{a[4:] if a != 'hla0201' else 'a0201':>8}" for a in ALLELES))
    for m in ALLELES:
        row = ""
        for d in ALLELES:
            c = cells[m].get(d)
            row += f"{c['auc_roc']:8.4f}" if c else f"{'---':>8}"
        print(f"{m[4:] if m != 'hla0201' else 'a0201':>14}" + row)
    print(f"\nexternal cells: {n_ext}/{len(ALLELES) * (len(ALLELES) - 1)}"
          f" | home_cv: {len(diag)}/{len(ALLELES)}")
    if report["missing_external_pairs"]:
        print("missing pairs:", ", ".join(f"{m}->{d}" for m, d in report["missing_external_pairs"]))
    print(f"\nSaved: {csv_path}\n       {json_path}")


if __name__ == "__main__":
    main()
