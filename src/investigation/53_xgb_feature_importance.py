#!/usr/bin/env python3
"""53_xgb_feature_importance.py — importance battery for the four canonical
h6 XGB arms (final-model-improvements comparison, cf. 48_xgb_optuna_delong):

  blosum_def    runs/r19_rmdup/h6/models/flat            (1M-peptide model)
  blosum_tuned  runs/xgb_optuna_validation_full/models/flat
  hc_def        runs/xgb_hc_baseline/models/flat          (399 BLOSUM + 56 hc)
  hc_tuned      runs/xgb_optuna_validation_full_hc/models/flat

All arms: same 45,278-row h6 split (df_all_with_folds_flank5_rmdup_updated_
h6_pepcut1.csv, 6 folds), 30-pickle nested CV (6 outer x 5 inner), pooled
OOF = mean of the 5 inner models per outer fold (mirrors 04_modelling's
predict_with_averaging — asserted against the stored outer_val_predictions
before anything is computed).

Methods per arm:
  PRIMARY  grouped permutation   19 positions (21 BLOSUM cols each) plus
                                 each handcrafted feature alone; 20 seeded
                                 repeats; dAUC + dAUPRC vs the pooled-OOF
                                 baseline; mean/sd/p2.5/p97.5 over repeats.
           mean-ablation         same groups, columns replaced by the
                                 per-model train-fold mean (deterministic
                                 neutral input; agreement with permutation
                                 is the cross-check).
  SECOND.  gain                  get_score(importance_type="gain") per
                                 model, normalised share, mean +- sd over
                                 30. Wording for the thesis: "training
                                 loss reduction" — NOT "Gini".
           TreeSHAP              pred_contribs=True per inner model on its
                                 own outer-fold block -> mean |SHAP| +
                                 signed mean per feature -> 19x21 heatmap.

  --fake-binders (blosum arms only; no labels exist on the synthetic set,
  so AUC-based methods are undefined there): TreeSHAP profile on a seeded
  subsample of the 1M NetMHCpan-binder windows
  (runs/fake_protein_netmhcpan_h6_xpad/scores.csv.gz), tied to the
  1M-peptides report section.

Outputs -> <out-root>/<arm>/{results,plots};  captions as .txt next to the
figures (house convention: caption lives OUTSIDE).

Usage (repo root):
    python src/investigation/53_xgb_feature_importance.py --arm blosum_def
    python src/investigation/53_xgb_feature_importance.py --arm hc_tuned \
        --repeats 20
    python src/investigation/53_xgb_feature_importance.py --arm blosum_def \
        --fake-binders --fake-n 100000
Smoke (1 outer fold, 2 repeats, tiny SHAP):
    python src/investigation/53_xgb_feature_importance.py --arm blosum_def \
        --smoke --out-root /tmp/xgb_fi_smoke
"""
from __future__ import annotations

import os
# fork-Pool workers share the loaded boosters; libgomp deadlocks in
# forked children when the parent ever ran an OpenMP parallel region.
# Pinning OMP to 1 process-wide (BEFORE numpy/xgboost import) keeps the
# parent single-threaded — the Pool provides the parallelism instead.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import glob
import importlib.util
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

_SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(_SRC.parent / "pipeline" / "python"))

from config import (PROJECT_ROOT, BLOSUM50_DATA_PATH, PEPTIDE_COL,
                    LABEL_COL, FOLD_COL)

SPLIT = (PROJECT_ROOT / "data" / "processed" /
         "df_all_with_folds_flank5_rmdup_updated_h6_pepcut1.csv")
N_ROWS, N_FOLDS, N_POS = 45278, 6, 21127
SEED = 20261209

ARMS = {
    "blosum_def": {
        "model_dir": PROJECT_ROOT / "runs" / "r19_rmdup" / "h6" / "models" / "flat",
        "label": "BLOSUM50 defaults (pre-Optuna)",
        "handcrafted": False,
    },
    "blosum_tuned": {
        "model_dir": PROJECT_ROOT / "runs" / "xgb_optuna_validation_full"
                     / "models" / "flat",
        "label": "BLOSUM50 Optuna-tuned",
        "handcrafted": False,
    },
    "hc_def": {
        "model_dir": PROJECT_ROOT / "runs" / "xgb_hc_baseline" / "models" / "flat",
        "label": "BLOSUM50 + handcrafted defaults (pre-Optuna)",
        "handcrafted": True,
    },
    "hc_tuned": {
        "model_dir": (PROJECT_ROOT / "runs" / "xgb_optuna_validation_full_hc"
                      / "models" / "flat"),
        "label": "BLOSUM50 + handcrafted Optuna-tuned",
        "handcrafted": True,
    },
}

BLOSUM_RE = re.compile(r"^([NCP]\d+)_[A-Z]$")
FAKE_SCORES = (PROJECT_ROOT / "runs" / "fake_protein_netmhcpan_h6_xpad"
               / "scores.csv.gz")


# ── data assembly ─────────────────────────────────────────────────────

def load_matrix(feature_names: list[str]):
    """Split + BLOSUM CSVs -> (X float32, fold, label); alignment asserted
    exactly like 04_modelling's alternate-CSV path (row count, peptide,
    label). Handcrafted columns already live in the split CSV."""
    split = pd.read_csv(SPLIT)
    # 04_modelling (lines ~1847) derives these two context features at load
    # time when absent — replicate exactly or the hc-arm X won't match
    if "start" in split.columns and "n_pad" not in split.columns:
        split["n_pad"] = 10 - np.minimum(10, split["start"].astype(int) - 1)
    if ("protein_length" in split.columns and "end" in split.columns
            and "c_pad" not in split.columns):
        split["c_pad"] = 10 - np.minimum(
            10, split["protein_length"].astype(int) - split["end"].astype(int))
    fold = split[FOLD_COL].to_numpy(dtype=int)
    label = split[LABEL_COL].to_numpy(dtype=int)
    if len(split) != N_ROWS or len(set(fold)) != N_FOLDS or label.sum() != N_POS:
        sys.exit(f"FATAL: split n={len(split)} folds={len(set(fold))} "
                 f"pos={label.sum()} -- expected {N_ROWS}/{N_FOLDS}/{N_POS}")

    alt = pd.read_csv(BLOSUM50_DATA_PATH)
    if len(alt) != len(split):
        sys.exit(f"FATAL: BLOSUM csv rows {len(alt)} != split {len(split)}")
    if (alt[PEPTIDE_COL] != split[PEPTIDE_COL]).any() or \
       (alt[LABEL_COL] != split[LABEL_COL]).any():
        sys.exit("FATAL: BLOSUM csv not aligned with split (peptide/label)")

    df = pd.concat([split.reset_index(drop=True),
                    alt.drop(columns=[c for c in split.columns
                                      if c in alt.columns]
                             ).reset_index(drop=True)], axis=1)
    missing = [c for c in feature_names if c not in df.columns]
    if missing:
        sys.exit(f"FATAL: {len(missing)} feature columns missing, "
                 f"e.g. {missing[:5]}")
    X = df[feature_names].to_numpy(dtype=np.float32)
    print(f"X: {X.shape} | folds {sorted(set(fold))} | pos {label.sum()}")
    return X, fold, label


def groups_from_names(feature_names: list[str], handcrafted: bool):
    """positions: (prefix, [col idx]) in first-appearance order;
    hc: [(name, [col idx])] — the 56 handcrafted features alone."""
    pos_cols: dict[str, list[int]] = {}
    hc: list[tuple[str, list[int]]] = []
    for i, name in enumerate(feature_names):
        m = BLOSUM_RE.match(name)
        if m:
            pos_cols.setdefault(m.group(1), []).append(i)
        else:
            hc.append((name, [i]))
    if handcrafted and len(hc) != 56:
        sys.exit(f"FATAL: expected 56 handcrafted features, got {len(hc)}")
    if not handcrafted and hc:
        sys.exit(f"FATAL: blosum arm has {len(hc)} non-BLOSUM features")
    return list(pos_cols.items()), hc


# ── model loading / scoring ───────────────────────────────────────────

def load_models(model_dir: Path):
    """-> {outer: [(inner_idx, model, col_medians)]} (artifacts guard kept
    for safety; all four arms have col_medians=None, scaler=None)."""
    import pickle
    fn_jsons = sorted(glob.glob(str(model_dir / "*_feature_names.json")))
    cv_jsons = sorted(glob.glob(str(model_dir / "cv_results_*.json")))
    if len(fn_jsons) != 1 or len(cv_jsons) != 1:
        sys.exit(f"FATAL: {model_dir}: need exactly 1 feature_names + 1 "
                 f"cv_results json, found {len(fn_jsons)}/{len(cv_jsons)}")
    feature_names = json.loads(Path(fn_jsons[0]).read_text())
    cv = json.loads(Path(cv_jsons[0]).read_text())

    paths = [p for p in sorted(glob.glob(str(model_dir / "*_outer*_inner*.pkl")))
             if not p.endswith("_artifacts.pkl")]
    if len(paths) != 30:
        sys.exit(f"FATAL: expected 30 pickles, found {len(paths)}")
    models: dict[int, list] = {}
    for p in paths:
        m = re.search(r"outer(\d+)_inner(\d+)\.pkl$", p)
        if not m:
            sys.exit(f"FATAL: unparsable pickle name {p}")
        o, i = int(m.group(1)), int(m.group(2))
        with open(p, "rb") as fh:
            model = pickle.load(fh)
        if getattr(model, "n_features_in_", 0) != len(feature_names):
            sys.exit(f"FATAL: {Path(p).name} has {model.n_features_in_} "
                     f"features, json says {len(feature_names)}")
        with open(str(p).replace(".pkl", "_artifacts.pkl"), "rb") as fh:
            art = pickle.load(fh)
        if art.get("scaler") is not None or art.get("pca_dict"):
            sys.exit(f"FATAL: {Path(p).name}: scaler/PCA artifacts present — "
                     "scoring path not validated for this arm")
        models.setdefault(o, []).append((i, model, art.get("col_medians")))
    if sorted(models) != list(range(N_FOLDS)) or \
       any(len(v) != 5 for v in models.values()):
        sys.exit(f"FATAL: fold structure {[(o, len(v)) for o, v in models.items()]}")
    return feature_names, cv, {o: [m for _i, m, _c in sorted(v)]
                               for o, v in models.items()}, \
        {o: [c for _i, _m, c in sorted(v)] for o, v in models.items()}


def impute(X, med):
    if med is None:
        return X
    out = X.copy()
    for j, mv in enumerate(med):
        col = out[:, j]
        col[np.isnan(col)] = mv
    return out


def score_fold(models, medians, X_fold):
    """Mean predict_proba over the 5 inner models — 04's averaging."""
    acc = np.zeros(len(X_fold), dtype=np.float64)
    for m, med in zip(models, medians):
        acc += m.predict_proba(impute(X_fold, med))[:, 1]
    return acc / len(models)


def pooled_oof(models, medians, X, fold):
    """Pooled OOF probabilities in split-row order (model (o,i) block =
    fold o) — must reproduce the stored outer_val_predictions."""
    p = np.empty(len(X), dtype=np.float64)
    for o, rows in fold_rows(fold):
        p[rows] = score_fold(models[o], medians[o], X[rows])
    return p


def fold_rows(fold):
    for o in range(N_FOLDS):
        yield o, np.where(fold == o)[0]


# ── metrics ──────────────────────────────────────────────────────────

def pooled_metrics(y, p):
    from sklearn.metrics import roc_auc_score, average_precision_score
    return (float(roc_auc_score(y, p)),
            float(average_precision_score(y, p)))


def fold_auc(y, p, fold, o):
    from sklearn.metrics import roc_auc_score
    r = np.where(fold == o)[0]
    return float(roc_auc_score(y[r], p[r]))


# ── primary: grouped permutation + mean-ablation ─────────────────────
# Fork-Pool workers share X/models via copy-on-write globals; each
# booster is pinned to nthread=1 so Pool workers never oversubscribe
# (the pickles carry n_jobs=-1, which would fight the Pool).
_G: dict = {}


def _perm_task(r_o):
    """Score every group's fold-o permuted block with fold o's 5 inner
    models. Returns (r, o, probs_matrix[n_groups, n_rows_fold])."""
    r, o = r_o
    X, models, medians = _G["X"], _G["models"], _G["medians"]
    rows, groups, perms = _G["rows"][o], _G["groups"], _G["perms"][(r, o)]
    out = np.empty((len(groups), len(rows)), dtype=np.float32)
    blk = X[rows]
    for g, (name, cols, kind) in enumerate(groups):
        b = blk.copy()
        b[:, cols] = blk[perms][:, cols]
        out[g] = score_fold(models[o], medians[o], b)
    return r, o, out


def perm_importance(X, y, fold, models, medians, base_p, base_auc,
                    positions, hc, repeats, seed, folds=None, jobs=1):
    """One row-permutation per (repeat, fold), reused across groups within
    the repeat (standard grouped permutation — lowers group-vs-group noise).
    Parallelised over (repeat, fold) tasks. Returns long-form records
    (dAUC only; the deterministic ablation table carries the dAUPRC view)."""
    import multiprocessing
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    use_folds = folds if folds is not None else list(range(N_FOLDS))
    groups = [(n, c, "blosum_position") for n, c in positions] + \
             [(n, c, "handcrafted") for n, c in hc]
    base_fold_auc = {o: fold_auc(y, base_p, fold, o) for o in use_folds}
    rows_by_fold = {o: np.where(fold == o)[0] for o in use_folds}
    perms = {(r, o): rng.permutation(len(rows_by_fold[o]))
             for r in range(repeats) for o in use_folds}
    tasks = [(r, o) for r in range(repeats) for o in use_folds]
    _G.update(X=X, models=models, medians=medians, groups=groups,
              rows=rows_by_fold, perms=perms)
    t0 = time.time()
    blocks = {}
    if jobs > 1:
        with multiprocessing.get_context("fork").Pool(jobs) as pool:
            for r, o, out in pool.imap_unordered(_perm_task, tasks):
                blocks[(r, o)] = out
                if len(blocks) % 20 == 0:
                    print(f"  perm {len(blocks)}/{len(tasks)} task-blocks "
                          f"({time.time() - t0:.0f}s)", flush=True)
    else:
        for t in tasks:
            r, o, out = _perm_task(t)
            blocks[(r, o)] = out
        print(f"  perm {len(tasks)} task-blocks "
              f"({time.time() - t0:.0f}s)", flush=True)
    out_recs = []
    for r in range(repeats):
        for g, (name, cols, kind) in enumerate(groups):
            p = base_p.copy()
            fold_d = {}
            for o in use_folds:
                rows = rows_by_fold[o]
                p[rows] = blocks[(r, o)][g]
                fold_d[o] = base_fold_auc[o] - fold_auc(y, p, fold, o)
            auc = float(roc_auc_score(y, p))
            out_recs.append({"group": name, "kind": kind, "repeat": r,
                              "d_auc": base_auc - auc,
                              **{f"d_auc_f{k}": v for k, v in fold_d.items()}})
    return out_recs


def _abl_task(o):
    """Ablate each group's cols with the per-model train-fold mean, score
    with fold o's 5 inner models. Returns (o, probs_matrix)."""
    X, models, medians, means = _G["X"], _G["models"], _G["medians"], _G["means"]
    rows, groups = _G["rows"][o], _G["groups"]
    blk = X[rows]
    out = np.empty((len(groups), len(rows)), dtype=np.float32)
    for g, (name, cols, kind) in enumerate(groups):
        acc = np.zeros(len(rows))
        for k, (m, med) in enumerate(zip(models[o], medians[o])):
            ab = blk.copy()
            ab[:, cols] = means[o][k][cols]
            acc += m.predict_proba(impute(ab, med))[:, 1]
        out[g] = acc / len(models[o])
    return o, out


def ablation_importance(X, y, fold, models, medians, base_p, base_auc,
                        base_aucpr, positions, hc, folds=None, jobs=1):
    """Deterministic: group columns -> per-model train-fold mean
    (train rows = fold != o and != inner test bucket, ascending buckets —
    mirrors 04_'s inner_folds enumeration)."""
    import multiprocessing
    use_folds = folds if folds is not None else list(range(N_FOLDS))
    groups = [(n, c, "blosum_position") for n, c in positions] + \
             [(n, c, "handcrafted") for n, c in hc]
    means = {o: [] for o in use_folds}
    for o in use_folds:
        inner_buckets = sorted(set(range(N_FOLDS)) - {o})
        for k in range(len(models[o])):
            tr = (fold != o) & (fold != inner_buckets[k])
            with np.errstate(invalid="ignore"):
                mu = np.nanmean(X[tr], axis=0)
            means[o].append(np.where(np.isnan(mu), 0.0, mu))
    _G.update(X=X, models=models, medians=medians, means=means,
              rows={o: np.where(fold == o)[0] for o in use_folds},
              groups=groups)
    blocks = {}
    if jobs > 1:
        with multiprocessing.get_context("fork").Pool(jobs) as pool:
            for o, out in pool.imap_unordered(_abl_task, use_folds):
                blocks[o] = out
    else:
        for o in use_folds:
            blocks[o] = _abl_task(o)[1]
    out = []
    for g, (name, cols, kind) in enumerate(groups):
        p = base_p.copy()   # untouched folds keep baseline probabilities
        fold_d = {}
        for o in use_folds:
            rows = np.where(fold == o)[0]
            p[rows] = blocks[o][g]
            fold_d[o] = fold_auc(y, base_p, fold, o) - fold_auc(y, p, fold, o)
        auc, aucpr = pooled_metrics(y, p)
        out.append({"group": name, "kind": kind,
                    "d_auc": base_auc - auc, "d_aucpr": base_aucpr - aucpr,
                    **{f"d_auc_f{k}": v for k, v in fold_d.items()}})
    return out


def summarize_perm(records, use_folds):
    """per-group mean/sd/CI over repeats + per-fold mean dAUC."""
    by_group: dict[str, list] = {}
    for rec in records:
        by_group.setdefault(rec["group"], []).append(rec)
    rows = []
    for name, recs in by_group.items():
        da = np.array([r["d_auc"] for r in recs])
        rows.append({"group": name, "kind": recs[0]["kind"],
                     "n_repeats": len(recs),
                     "d_auc_mean": float(da.mean()),
                     "d_auc_sd": float(da.std(ddof=1)) if len(da) > 1 else 0.0,
                     "d_auc_p2.5": float(np.percentile(da, 2.5)),
                     "d_auc_p97.5": float(np.percentile(da, 97.5)),
                     **{f"d_auc_f{o}": float(np.mean([r[f"d_auc_f{o}"]
                                                      for r in recs]))
                        for o in use_folds}})
    return rows


# ── secondary: gain + TreeSHAP ───────────────────────────────────────

def gain_importance(models, feature_names):
    """Gain share per model (booster names are f0..fN -> positional)."""
    n = len(feature_names)
    all_models = [m for o in sorted(models) for m in models[o]]
    shares = np.zeros((len(all_models), n))
    for r, m in enumerate(all_models):
        raw = m.get_booster().get_score(importance_type="gain")
        v = np.zeros(n)
        tot = 0.0
        for key, g in raw.items():
            i = int(key[1:]) if key.startswith("f") else \
                feature_names.index(key)
            v[i] += g
            tot += g
        if tot > 0:
            v /= tot
        shares[r] = v
    return shares.mean(axis=0), shares.std(axis=0)


def _shap_task(ok):
    """pred_contribs for one inner model on its outer-fold block.
    Returns (abs_sum, signed_sum, n_rows)."""
    import xgboost
    o, k = ok
    X, models, medians = _G["X"], _G["models"], _G["medians"]
    rows, max_rows = _G["rows"][o], _G["shap_max_rows"]
    if max_rows and len(rows) > max_rows:
        rows = rows[:max_rows]
    m, med = models[o][k], medians[o][k]
    contrib = m.get_booster().predict(
        xgboost.DMatrix(impute(X[rows], med)), pred_contribs=True)
    assert contrib.shape[1] == X.shape[1] + 1, \
        f"pred_contribs cols {contrib.shape[1]} != {X.shape[1]}+1"
    return (np.abs(contrib[:, :-1]).sum(axis=0), contrib[:, :-1].sum(axis=0),
            len(rows))


def shap_importance(models, medians, X, fold, use_folds, shap_max_rows,
                    jobs=1):
    """pred_contribs per inner model on its own outer-fold block; returns
    (mean_abs, mean_signed) per feature pooled over models."""
    import multiprocessing
    n_feat = X.shape[1]
    _G.update(X=X, models=models, medians=medians,
              rows={o: np.where(fold == o)[0] for o in use_folds},
              shap_max_rows=shap_max_rows)
    tasks = [(o, k) for o in use_folds for k in range(len(models[o]))]
    s_abs = np.zeros(n_feat)
    s_sign = np.zeros(n_feat)
    n_rows = 0
    results = []
    if jobs > 1:
        with multiprocessing.get_context("fork").Pool(jobs) as pool:
            results = pool.map(_shap_task, tasks)
    else:
        results = [_shap_task(t) for t in tasks]
    for a, s, n in results:
        s_abs += a
        s_sign += s
        n_rows += n
    return s_abs / n_rows, s_sign / n_rows


# ── fake-binder TreeSHAP (no labels -> SHAP only) ────────────────────

def _fake_task(bounds):
    """TreeSHAP one chunk of synthetic-binder windows through all 30
    models; returns (per-feature |SHAP| sums, n_rows)."""
    import xgboost
    s, e = bounds
    Xf = _G["rpl"].encode(_G["fake_seqs"][s:e])
    s_abs = np.zeros(_G["fake_n_feat"])
    for o in sorted(_G["models"]):
        for m in _G["models"][o]:
            contrib = m.get_booster().predict(
                xgboost.DMatrix(Xf), pred_contribs=True)
            s_abs += np.abs(contrib[:, :-1]).sum(axis=0)
    return s_abs, e - s


def fake_binder_shap(models, feature_names, positions, handcrafted, fake_n,
                     seed, jobs=1):
    import gzip
    import csv as _csv
    if handcrafted:
        sys.exit("FATAL: --fake-binders refused: handcrafted features are "
                 "undefined on synthetic proteins")
    if not FAKE_SCORES.exists():
        sys.exit(f"FATAL: {FAKE_SCORES} missing (run 32_ --collect first)")
    seqs = []
    with gzip.open(FAKE_SCORES, "rt", newline="") as fh:
        for row in _csv.DictReader(fh):
            seqs.append(row["sequence"])
    rng = np.random.default_rng(seed)
    if len(seqs) > fake_n:
        keep = rng.choice(len(seqs), fake_n, replace=False)
        seqs = [seqs[i] for i in sorted(keep)]
    print(f"fake binders: {len(seqs):,} (of 1M, seeded)")

    spec = importlib.util.spec_from_file_location(
        "rpl", _SRC / "31_random_peptide_logo.py")
    rpl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rpl)

    # column-order identity check between rpl.encode and our blosum block
    names_rpl = [f"{p}_{a}" for p, _ in positions
                 for a in rpl.AA_ORDER]
    ours = [n for n in feature_names if BLOSUM_RE.match(n)]
    if names_rpl != ours:
        sys.exit("FATAL: rpl encode order != model blosum column order")

    import xgboost
    n_feat = len(feature_names)
    _G.update(fake_seqs=seqs, fake_n_feat=n_feat, rpl=rpl)
    tasks = []  # (start, stop) chunks
    chunk = 10_000
    for i in range(0, len(seqs), chunk):
        tasks.append((i, min(i + chunk, len(seqs))))
    results = []
    if jobs > 1:
        import multiprocessing
        with multiprocessing.get_context("fork").Pool(jobs) as pool:
            results = pool.map(_fake_task, tasks)
    else:
        results = [_fake_task(t) for t in tasks]
    s_abs = np.zeros(n_feat)
    n_rows = 0
    for a, n in results:
        s_abs += a
        n_rows += n
    print(f"  fake SHAP done: {n_rows:,} rows x 30 models", flush=True)
    # shortcut: pooled per-model TreeSHAP approximates the 30-model average
    # predictor; exact for ranking, not for absolute attribution values.
    return s_abs / n_rows


# ── plots ────────────────────────────────────────────────────────────

def plot_position_profile(perm_rows, abl_rows, out_png, label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [r["group"] for r in perm_rows]
    mean = np.array([r["d_auc_mean"] for r in perm_rows])
    sd = np.array([r["d_auc_sd"] for r in perm_rows])
    abl = {r["group"]: r["d_auc"] for r in abl_rows}
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.bar(x, mean, yerr=sd, capsize=2, color="#332288", alpha=0.85,
           label="permutation (20 repeats)")
    ax.scatter(x, [abl[n] for n in names], marker="D", s=18, zorder=3,
               color="#DDCC77", edgecolor="k", linewidth=0.4,
               label="mean-ablation")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=90, fontsize=7.5)
    ax.set_ylabel(r"$\Delta$AUC (pooled OOF)")
    ax.set_title(f"{label} — position importance", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def plot_position_by_fold(perm_rows, out_png, label, folds):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [r["group"] for r in perm_rows]
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.2), sharey=True)
    for ax, o in zip(axes.ravel(), folds):
        vals = [r[f"d_auc_f{o}"] for r in perm_rows]
        ax.bar(range(len(names)), vals, color="#332288", alpha=0.85)
        ax.set_title(f"outer fold {o}", fontsize=9)
        ax.tick_params(labelsize=7)
    for ax in axes[-1]:
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=90, fontsize=6.5)
    fig.suptitle(f"{label} — permutation by outer fold", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def plot_shap_heatmap(mean_abs, feature_names, out_png, label, cbar_label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pos_order, aa_order = [], ["A", "C", "D", "E", "F", "G", "H", "I", "K",
                              "L", "M", "N", "P", "Q", "R", "S", "T", "V",
                              "W", "Y", "X"]
    mat_idx = {n: i for i, n in enumerate(feature_names)}
    for n in feature_names:
        m = BLOSUM_RE.match(n)
        if m and m.group(1) not in pos_order:
            pos_order.append(m.group(1))
    M = np.zeros((len(aa_order), len(pos_order)))
    for j, p in enumerate(pos_order):
        for i, a in enumerate(aa_order):
            M[i, j] = mean_abs[mat_idx[f"{p}_{a}"]]
    fig, ax = plt.subplots(
        figsize=(1 + 0.42 * len(pos_order), 1 + 0.34 * len(aa_order)))
    im = ax.imshow(M, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(pos_order)))
    ax.set_xticklabels(pos_order, fontsize=7)
    ax.set_yticks(range(len(aa_order)))
    ax.set_yticklabels(aa_order, fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.8, label=cbar_label)
    ax.set_title(f"{label}", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def plot_handcrafted(perm_rows, out_png, label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    hc = [r for r in perm_rows if r["kind"] == "handcrafted"]
    hc.sort(key=lambda r: -r["d_auc_mean"])
    names = [r["group"] for r in hc]
    mean = np.array([r["d_auc_mean"] for r in hc])
    sd = np.array([r["d_auc_sd"] for r in hc])
    fig, ax = plt.subplots(figsize=(6.4, 0.22 * len(names) + 1.2))
    y = np.arange(len(names))
    ax.barh(y, mean, xerr=sd, capsize=2, color="#DDCC77",
            edgecolor="k", linewidth=0.3)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=6.5)
    ax.invert_yaxis()
    ax.set_xlabel(r"$\Delta$AUC (pooled OOF)")
    ax.set_title(f"{label} — handcrafted features", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


# ── main ─────────────────────────────────────────────────────────────

def main() -> None:
    global _ARM
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arm", required=True, choices=sorted(ARMS))
    ap.add_argument("--repeats", type=int, default=20,
                    help="permutation repeats (default 20)")
    ap.add_argument("--jobs", type=int, default=min(8, __import__("os")
                    .cpu_count() or 1),
                    help="fork-Pool workers; boosters pinned to nthread=1 "
                         "when >1 (default: min(8, cpus))")
    ap.add_argument("--out-root", default="runs/xgb_feature_importance")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--fake-binders", action="store_true",
                    help="TreeSHAP on 1M-binder subsample (blosum arms only)")
    ap.add_argument("--fake-n", type=int, default=100_000)
    ap.add_argument("--smoke", action="store_true",
                    help="1 outer fold, 2 repeats, tiny SHAP block")
    args = ap.parse_args()
    cfg = ARMS[args.arm]

    use_folds = [0] if args.smoke else list(range(N_FOLDS))
    repeats = 2 if args.smoke else args.repeats
    shap_max_rows = 500 if args.smoke else 0  # 0 = whole fold block

    out = Path(args.out_root) / ("smoke" if args.smoke else args.arm)
    res_dir, plt_dir = out / "results", out / "plots"
    if out.exists() and not args.smoke:
        sys.exit(f"FATAL: {out} exists — move it aside or use another "
                 "--out-root (never-overwrite policy)")
    res_dir.mkdir(parents=True, exist_ok=True)
    plt_dir.mkdir(parents=True, exist_ok=True)
    print(f"arm {args.arm} ({cfg['label']}) -> {out}")

    feature_names, cv, models, medians = load_models(cfg["model_dir"])
    positions, hc = groups_from_names(feature_names, cfg["handcrafted"])
    X, fold, y = load_matrix(feature_names)
    if args.jobs > 1:
        for o in models:
            for m in models[o]:
                m.get_booster().set_param("nthread", 1)

    # baseline pooled OOF, checked against the stored predictions
    t0 = time.time()
    base_p = pooled_oof(models, medians, X, fold)
    # scatter stored fold blocks into split-row order (folds interleave in
    # the CSV) — same placement logic as 50_handcrafted_helping_h6.oof_aligned
    stored_p = np.empty(N_ROWS)
    stored_y = np.empty(N_ROWS, dtype=int)
    for o in range(N_FOLDS):
        e = cv["outer_val_predictions"][str(o)]
        pos = np.where(fold == o)[0]
        yt = np.asarray(e["y_true"])
        if len(pos) != len(yt) or not (yt == y[pos]).all():
            sys.exit(f"FATAL: fold {o} predictions not in split row order")
        stored_p[pos] = np.asarray(e["y_prob"])
        stored_y[pos] = yt
    dmax = float(np.max(np.abs(base_p - stored_p)))
    if dmax > 1e-4:
        sys.exit(f"FATAL: rebuilt pooled OOF differs from stored "
                 f"(max {dmax:.2e}) — scoring path does not mirror 04_")
    base_auc, base_aucpr = pooled_metrics(y, base_p)
    print(f"baseline pooled OOF: AUC {base_auc:.4f} AUPRC {base_aucpr:.4f} "
          f"| max|dp| vs stored {dmax:.1e} ({time.time() - t0:.0f}s)")

    # ── primary ──
    perm_recs = perm_importance(X, y, fold, models, medians, base_p,
                                base_auc, positions, hc, repeats, args.seed,
                                folds=use_folds, jobs=args.jobs)
    perm_rows = summarize_perm(perm_recs, use_folds)
    abl_rows = ablation_importance(X, y, fold, models, medians, base_p,
                                   base_auc, base_aucpr, positions, hc,
                                   folds=use_folds, jobs=args.jobs)
    pd.DataFrame(perm_recs).to_csv(res_dir / "perm_raw.csv", index=False)
    pd.DataFrame(perm_rows).to_csv(res_dir / "perm_groups.csv", index=False)
    pd.DataFrame(abl_rows).to_csv(res_dir / "ablation_groups.csv",
                                  index=False)

    # ── secondary ──
    g_mean, g_sd = gain_importance(models, feature_names)
    pd.DataFrame({"feature": feature_names, "gain_share_mean": g_mean,
                  "gain_share_sd": g_sd}).to_csv(res_dir / "gain_mean_sd.csv",
                                                 index=False)
    sh_abs, sh_sign = shap_importance(models, medians, X, fold, use_folds,
                                      shap_max_rows, jobs=args.jobs)
    pd.DataFrame({"feature": feature_names, "shap_mean_abs": sh_abs,
                  "shap_mean_signed": sh_sign}).to_csv(res_dir / "shap_mean.csv",
                                                      index=False)

    # baseline record
    cv_file = sorted(glob.glob(str(cfg["model_dir"] / "cv_results_*.json")))[0]
    (res_dir / "baseline.csv").write_text(
        f"arm,pooled_oof_auc,pooled_oof_aucpr,max_dp_vs_stored,cv_json\n"
        f"{args.arm},{base_auc:.6f},{base_aucpr:.6f},{dmax:.2e},"
        f"{Path(cv_file).name}\n")

    # ── plots ──
    plot_position_profile(perm_rows, abl_rows, plt_dir / "position_profile.png",
                          cfg["label"])
    if not args.smoke:
        plot_position_by_fold(perm_rows, plt_dir / "position_profile_by_fold.png",
                              cfg["label"], use_folds)
    plot_shap_heatmap(sh_abs, feature_names, plt_dir / "shap_heatmap.png",
                      f"{cfg['label']} — mean |TreeSHAP| (held-out OOF)",
                      "mean |SHAP|")
    if hc:
        plot_handcrafted(perm_rows, plt_dir / "handcrafted_perm.png",
                         cfg["label"])

    # ── fake-binder TreeSHAP ──
    if args.fake_binders:
        f_abs = fake_binder_shap(models, feature_names, positions,
                                 cfg["handcrafted"], args.fake_n, args.seed,
                                 jobs=args.jobs)
        pd.DataFrame({"feature": feature_names,
                      "shap_mean_abs": f_abs}).to_csv(
            res_dir / "shap_fake.csv", index=False)
        plot_shap_heatmap(f_abs, feature_names,
                          plt_dir / "shap_heatmap_fake.png",
                          f"{cfg['label']} — mean |TreeSHAP| on "
                          f"{args.fake_n:,} synthetic binders",
                          "mean |SHAP|")

    # ── caption ──
    top = sorted(perm_rows, key=lambda r: -r["d_auc_mean"])[:5]
    cap = [f"XGB feature importance — {cfg['label']} "
           f"(arm {args.arm}).",
           f"Pooled-OOF baseline AUC {base_auc:.4f}, AUPRC {base_aucpr:.4f} "
           f"(rebuilt, max diff vs stored predictions {dmax:.1e}).",
           "Primary: grouped slot permutation (21 BLOSUM columns per "
           f"position; {repeats} seeded repeats) and mean-ablation, "
           "dAUC on the pooled OOF. Secondary: gain (training loss "
           "reduction share) and TreeSHAP mean |SHAP| per inner model on "
           "its held-out outer fold.",
           "Top positions by permutation dAUC: " +
           ", ".join(f"{r['group']} ({r['d_auc_mean']:+.4f})" for r in top)
           + "."]
    if hc:
        hc_top = sorted((r for r in perm_rows if r["kind"] == "handcrafted"),
                        key=lambda r: -r["d_auc_mean"])[:5]
        cap.append("Top handcrafted: " +
                   ", ".join(f"{r['group']} ({r['d_auc_mean']:+.4f})"
                             for r in hc_top) + ".")
    (plt_dir / "caption.txt").write_text("\n".join(cap) + "\n")
    print(f"CAPTION: {cap[3]}")
    print(f"done -> {out}")


if __name__ == "__main__":
    main()
