"""
17_assarsson_package.py
Assemble the Assarsson 9-mer external-validation results package:

  1. Context baselines on the SAME 73 9-mer rows: NetMHCpan EL %rank
     and BA %rank AUROC (score = -rank, so higher = more immunogenic;
     classification at the standard %rank<0.5 cutoff).
  2. Comparison table: the SIX locked models + the two baselines
     (model, feature set, family, training CV pooled AUC for
     reference, external AUROC / AUPRC / accuracy @0.5, confusion).
  3. Short write-up: 10-mer parking note, loader provenance, blocked
     models.

Reads the latest results/external/assarsson_<run_tag>_metrics_*.json
per locked model (emitted by 14 --dataset assarsson and
16_external_nn.py) — nothing is recomputed from raw probabilities.
Pending models (no metrics JSON yet, e.g. the handcrafted table not
delivered) get a PENDING row and a note; re-run this script after they
land.

Outputs (timestamped copies are never clobbered; the canonical names
are overwritten only by this packaging step):
  results/external/assarsson_model_comparison_9mer.csv
  results/external/assarsson_model_comparison_9mer.md
"""

import sys
import os
import argparse
import glob
import importlib.util
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             roc_auc_score)

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import config  # noqa: E402

# 14's helpers (confusion_block layout parity)
_spec = importlib.util.spec_from_file_location(
    "predict_external_mod", Path(SRC_DIR) / "14_predict_external.py")
P14 = importlib.util.module_from_spec(_spec)
sys.modules["predict_external_mod"] = P14
_spec.loader.exec_module(P14)

# ── The locked campaign list (exact on-disk run-tags) ──────────────────────
LOCKED_MODELS = [
    {
        "short": "XGB blosum50 (baseline, dedup+h6)",
        "feature_set": "blosum50 (19-mer flat)",
        "family": "xgb",
        "metrics_tag": "xgb_blosum50_flat",
        "cv_dir": "runs/r19_rmdup/h6/models/flat",
        "cv_tag": "xgb_blosum50_flat",
    },
    {
        "short": "XGB blosum50 (optuna tuned)",
        "feature_set": "blosum50 (19-mer flat)",
        "family": "xgb",
        "metrics_tag": "xgb_blosum50_flat_xgblr0p0243566660238978n2472",
        "cv_dir": "runs/xgb_optuna_validation_full/models/flat",
        "cv_tag": "xgb_blosum50_flat_xgblr0p0243566660238978n2472",
    },
    {
        "short": "CNN 6B champion (k19 c128 dp0.2 meanmax)",
        "feature_set": "emb_esmc6b_win_padtoken (raw 19x2560)",
        "family": "cnn",
        "metrics_tag":
            "cnn_simple_k19_c128_emb_esmc6b_win_padtoken_cnn",
        "cv_dir": "runs/embedding_compare_6b/cnn_6b_r2/models/cnn",
        "cv_tag": "cnn_simple_k19_c128_emb_esmc6b_win_padtoken_cnn",
    },
    {
        "short": "FFNN 6B champion (w512 dp0.5)",
        "feature_set": "emb_esmc6b_win_padtoken (raw 19x2560)",
        "family": "ffnn",
        "metrics_tag":
            "ffnn_simple_w512_emb_esmc6b_win_padtoken_ffnn",
        "cv_dir": "runs/embedding_compare_6b/ffnn_6b/models/ffnn",
        "cv_tag": "ffnn_simple_w512_emb_esmc6b_win_padtoken_ffnn",
    },
    {
        "short": "XGB dimselect top1437 (6B, untuned arm)",
        "feature_set": "emb_esmc6b_win_padtoken (dimselect 19x1437)",
        "family": "xgb",
        "metrics_tag":
            "xgb_emb_esmc6b_win_padtoken_dimselect_top1437_xgb",
        "cv_dir": "runs/dimselect_flank5_6b_rmdup_h6/models/dimselect",
        "cv_tag": "xgb_emb_esmc6b_win_padtoken_dimselect_top1437_xgb",
    },
    {
        "short": "XGB handcrafted+blosum50 (width-5 retrained champion)",
        "feature_set": "handcrafted + blosum50 (19-mer flat)",
        "family": "xgb",
        "metrics_tag": "xgb_handcrafted_blosum50_flat_xgblr0p02n5000",
        "cv_dir": "runs/xgb_optuna_validation_full_hc_width5/models/flat",
        "cv_tag": "xgb_handcrafted_blosum50_flat_xgblr0p02n5000",
    },
]

RANK_CUTOFF = 0.5          # NetMHCpan %rank SB threshold (standard)


def parse_args():
    p = argparse.ArgumentParser(
        description="17_assarsson_package: comparison table + baselines "
                    "+ write-up for the Assarsson 9-mer campaign")
    p.add_argument("--out-dir", default=None,
                   help="Output dir (default: results/external)")
    p.add_argument("--no-cv", action="store_true",
                   help="Skip the training-CV reference column lookups")
    return p.parse_args()


def latest_metrics_json(out_dir, metrics_tag):
    cands = sorted(glob.glob(
        str(out_dir / f"assarsson_{metrics_tag}_metrics_*.json")))
    return Path(cands[-1]) if cands else None


def training_cv_auc(cv_dir, cv_tag):
    """Pooled nested-CV AUC (mean ± std) from the training echo."""
    cands = sorted(glob.glob(
        str(config.PROJECT_ROOT / cv_dir / f"cv_results_{cv_tag}_*.json")))
    if not cands:
        return None
    with open(cands[-1]) as f:
        d = json.load(f)
    auc = d.get("cv_summary", {}).get("auc_roc", {})
    if "mean" not in auc:
        return None
    return auc


def baselines():
    """NetMHCpan EL/BA %rank on the locked 9-mer subset (73 rows)."""
    meta = pd.read_csv(config.DATA_DIR / "df_assarsson.csv")
    meta = meta[meta["pep_length"] == 9].reset_index(drop=True)
    y = meta[config.LABEL_COL].to_numpy().astype(int)
    if (len(y), int(y.sum()), int(len(y) - y.sum())) != (73, 47, 26):
        sys.exit("FATAL: 9-mer subset is not (73, 47, 26) — table changed.")
    rows = []
    for col, label in (("rank", "NetMHCpan EL %rank"),
                       ("ba_rank", "NetMHCpan BA %rank")):
        r = meta[col].to_numpy(dtype=float)
        if np.isnan(r).any():
            sys.exit(f"FATAL: {col} has NaNs on the 9-mer subset.")
        score = -r                       # higher = more immunogenic
        y_pred = (r < RANK_CUTOFF).astype(int)   # standard SB cutoff
        tn, fp, fn, tp = confusion_matrix(
            y, y_pred, labels=[0, 1]).ravel()
        rows.append({
            "model": label,
            "feature_set": f"{col} (joined by 10_assarsson_preparation.R)",
            "family": "baseline",
            "cv_pooled_auc": "-",
            "external_auroc": round(float(
                roc_auc_score(y, score)), 4),
            "external_auprc": round(float(
                average_precision_score(y, score)), 4),
            "external_acc@0.5": round(float(
                (y_pred == y).mean()), 4),
            "tn": int(tn), "fp": int(fp),
            "fn": int(fn), "tp": int(tp),
            "n_models": "-",
            "note": f"score=-{col}; cutoff {col}<{RANK_CUTOFF} (SB)",
        })
    return rows


def model_rows(out_dir, no_cv):
    rows, pending = [], []
    for m in LOCKED_MODELS:
        mj = latest_metrics_json(out_dir, m["metrics_tag"])
        if mj is None:
            pending.append(m["short"])
            rows.append({
                "model": m["short"],
                "feature_set": m["feature_set"],
                "family": m["family"],
                "cv_pooled_auc": "-",
                "external_auroc": "-", "external_auprc": "-",
                "external_acc@0.5": "-",
                "tn": "-", "fp": "-", "fn": "-", "tp": "-",
                "n_models": "-",
                "note": "PENDING — no metrics JSON yet",
            })
            continue
        with open(mj) as f:
            d = json.load(f)
        met = d["metrics"]
        cm = d["confusion"]
        cv = None if no_cv else training_cv_auc(m["cv_dir"], m["cv_tag"])
        cv_s = (f"{cv['mean']:.4f} ± {cv['std']:.4f}"
                if cv and "mean" in cv and "std" in cv else "-")
        rows.append({
            "model": m["short"],
            "feature_set": m["feature_set"],
            "family": m["family"],
            "cv_pooled_auc": cv_s,
            "external_auroc": round(float(met["auc_roc"]), 4),
            "external_auprc": round(float(met["auc_pr"]), 4),
            "external_acc@0.5": round(float(met["accuracy"]), 4),
            "tn": int(cm["tn"]), "fp": int(cm["fp"]),
            "fn": int(cm["fn"]), "tp": int(cm["tp"]),
            "n_models": d.get("n_models", "-"),
            "note": Path(mj).name,
        })
    return rows, pending


def write_md(out_dir, df_rows, pending, n9, n10):
    lines = []
    lines.append("# Assarsson external validation — 9-mer campaign\n")
    lines.append(
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')} — "
        "locked-model external scoring, 6 models + 2 NetMHCpan baselines, "
        "no retraining, fixed 0.5 threshold.\n")
    lines.append(
        f"\n**Scored set**: pep_length == 9 only — {n9} rows "
        f"(47 immunogenic / 26 negative). The {n10} 10-mers are PARKED "
        "by the locked campaign policy: they are kept untouched in all "
        "base tables (data/processed/df_assarsson.csv and the per-"
        "component encodings) and are NOT scored in this pass; a later "
        "pass may extend the fixed 19-slot schema for them.\n")

    hdr = ("| model | feature set | family | CV pooled AUC (train) | "
           "ext AUROC | ext AUPRC | ext acc@0.5 | tn/fp/fn/tp |")
    sep = "|---|---|---|---|---|---|---|---|"
    lines.append("\n" + hdr + "\n" + sep)
    for r in df_rows:
        conf = (f"{r['tn']}/{r['fp']}/{r['fn']}/{r['tp']}"
                if r["tn"] != "-" else "-")
        lines.append(
            f"| {r['model']} | {r['feature_set']} | {r['family']} | "
            f"{r['cv_pooled_auc']} | {r['external_auroc']} | "
            f"{r['external_auprc']} | {r['external_acc@0.5']} | {conf} |")

    lines.append(
        "\n## Notes\n\n"
        "- **M6 provenance (model swap)**: the campaign's hc+blosum50 "
        "model is the WIDTH-5 RETRAINED champion "
        "(xgb_handcrafted_blosum50_flat_xgblr0p02n5000, CV pooled "
        "0.7739 ± 0.0049). The originally locked run (CV 0.7756) was "
        "disqualified before external scoring: its training handcrafted "
        "features carried 10-aa flank aggregates computed over "
        "non-existent flanks in the 19-mer regime (legacy 29-mer "
        "convention). The training table was corrected (width-5 splice) "
        "and the optuna arm retrained — fix cost 0.0017 CV AUC; the "
        "feature contract is identical (455 names). The scoring table "
        "df_handcrafted_assarsson.csv is built to the width-5 "
        "convention; 6 Q76ZQ3 rows carry NA structural features (no "
        "NSP3 output — protein outside the 130-5000 length window; "
        "ledger kept) and are replayed through the fold artifacts "
        "exactly as at training.\n"
        "- **Ensembling**: every model row averages the probabilities of "
        "ALL 30 nested inner models (6 outer x 5 inner) — the same "
        "predict_with_averaging logic as training-time validation. "
        "External feature matrices were rebuilt through each fold's "
        "saved artifacts (scaler / fold PCA / column medians / "
        "dimselect dims) and column-checked against each run's "
        "feature_names.json.\n"
        "- **Scoring loaders**: XGB arms via 14_predict_external.py "
        "--dataset assarsson (extended this campaign: embedding "
        "components read session 1's prepared H5 "
        "esmc6b_win_padtoken_prepared_assarsson9mer.h5 + a hard 9-mer "
        "filter); CNN/FFNN champions via the new "
        "16_external_nn.py (state_dict replay, raw windows, no scaler "
        "— the 05a/06a training convention; arch cross-checked "
        "against each run's cv_results echo).\n"
        "- **Baselines**: NetMHCpan EL/BA %rank from the meta table "
        "on the same 73 rows; AUROC/AUPRC on score = -%rank, "
        "classification at the standard %rank<0.5 cutoff.\n"
        "- **Thresholds**: accuracy/confusion at a FIXED 0.5 "
        "probability threshold (no tuning on the external set; "
        "Youden values live in the per-run metrics JSON for "
        "reference only).\n"
        "- **Sanity anchor**: the Nov-11 all-104 29-mer-era precedent "
        "(assarsson_xgb_blosum50_flat_*) scored AUROC 0.667 all-104 / "
        "0.741 on 9-mers; that encoding predates the canonical "
        "flank5 h6 models and is superseded by this campaign.\n")
    if pending:
        lines.append(
            "- **PENDING**: " + "; ".join(pending) + " — waiting on "
            "df_handcrafted_assarsson.csv (session 2). Re-run "
            "17_assarsson_package.py after it lands.\n")
    return "\n".join(lines)


def main():
    args = parse_args()
    out_dir = (Path(args.out_dir) if args.out_dir else
               config.PROJECT_ROOT / "results" / "external")
    if not out_dir.is_absolute():
        out_dir = config.PROJECT_ROOT / out_dir

    meta = pd.read_csv(config.DATA_DIR / "df_assarsson.csv")
    n9 = int((meta["pep_length"] == 9).sum())
    n10 = int((meta["pep_length"] == 10).sum())

    bl = baselines()
    rows, pending = model_rows(out_dir, args.no_cv)
    table = pd.DataFrame(bl + rows)

    csv_path = out_dir / "assarsson_model_comparison_9mer.csv"
    md_path = out_dir / "assarsson_model_comparison_9mer.md"
    table.to_csv(csv_path, index=False)
    md_path.write_text(
        write_md(out_dir, bl + rows, pending, n9, n10))

    print("=" * 80)
    print("  ASSARSSON 9-MER COMPARISON PACKAGE")
    print("=" * 80)
    print(table.to_string(index=False))
    print(f"\nSaved: {csv_path}")
    print(f"Saved: {md_path}")
    if pending:
        print(f"PENDING models: {pending}")


if __name__ == "__main__":
    main()
