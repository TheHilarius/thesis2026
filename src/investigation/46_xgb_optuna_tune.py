#!/usr/bin/env python3
"""
46_xgb_optuna_tune.py
Optuna TPE tuner for the thesis XGBoost model (default arm: blosum50 flat,
flank5_rmdup; other CSV feature arms via --features, e.g.
handcrafted_blosum50 — each arm gets its own study and output dir).

Conventions (locked 2026-11-19, decision engram #420):
  - FIXED learning_rate=0.1, n_estimators=1000, NO early stopping
    (campaign convention; 21_xgb_es_diagnostics showed inner ES selection
    hurts on every fold). No Optuna pruning — fixed-budget trials are atomic.
  - scale_pos_weight = auto per fold (neg/pos ratio of the train rows),
    exactly like 04_modelling.train_one_fold.
  - Objective: mean AUC-ROC over the 6 outer buckets (folds 0..5), with
    train = fold != bucket, test = fold == bucket — identical to the
    nested-CV outer evaluation. Mean logloss stored per trial as a
    user_attr (free; AUC stays the selection metric, plots check agreement).

Search space:
  max_depth        int   3..10
  min_child_weight float 1..30 (log)
  gamma            float 1e-8..5 (log; 1e-8 ~ 0)
  subsample        float 0.5..1.0
  colsample_bytree float 0.5..1.0
  reg_alpha        float 1e-8..10 (log)
  reg_lambda       float 1e-3..100 (log)

Usage (repo root; blosum50 arm runs in runs/xgb_optuna/, any other arm
in runs/xgb_optuna_<features>/; study name = xgb_<features>):
  python src/investigation/46_xgb_optuna_tune.py --trials 50   # one tune job
  python src/investigation/46_xgb_optuna_tune.py --polish       # low-LR phase 6
  python src/investigation/46_xgb_optuna_tune.py --smoke        # wiring check
  python src/investigation/46_xgb_optuna_tune.py --trials 50 --features handcrafted_blosum50

Embedding arms (esmc6b 6B dimselect, added 2026-12-07): --features
emb_esmc6b_win_padtoken --pca-mode dimselect --top-n 1437 [--full-space].
Featurization mirrors 04_modelling exactly: fold-nested per-dim screening
(12_dim_screening, screen=xgb) per outer bucket — train rows only, cached
under the arm's screening/ (or --screen-cache-dir) — then
concat_window_slots gathers the top-N dims (19 x N float32). No
NaN/inf scrubbing (dense embeddings). Sizing note: a 6-bucket trial =
6 XGB fits; at N=1437/1000 trees that is ~7.5 h, so cap the tree budget
with --max-n-estimators (e.g. 800) and/or run fewer trials — trials are
SQLite-atomic, a wall-clock timeout only loses the in-flight trial.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import sys
import time
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
PIPELINE_DIR = SRC_DIR.parent / "pipeline" / "python"
for p in (str(SRC_DIR), str(PIPELINE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
from sklearn.metrics import log_loss

try:
    import optuna
    from optuna.samplers import TPESampler
    from sqlalchemy.exc import OperationalError as SQLOperationalError
except ImportError:
    sys.exit("optuna not installed. On the server (inside env_esmc_server): "
              "pip install optuna")

from config import (  # noqa: E402
    DEFAULT_SPLIT_PATH, FOLD_COL, LABEL_COL, N_CV_FOLDS, PROJECT_ROOT,
    RANDOM_STATE, get_feature_set_config,
)
import pandas as pd  # noqa: E402

PCA_MODE = "flat"   # default for CSV arms; emb arms take --pca-mode
                    # (dimselect / flat_raw) instead — see load_matrix.


def arm_paths(features_key: str):
    """Per-arm output dir + study name.

    blosum50 keeps the original campaign paths (runs/xgb_optuna, study
    xgb_blosum50) so existing results stay where they are; every other
    arm gets runs/xgb_optuna_<features>/ + study xgb_<features> so
    trials from different feature sets never mix in one study.
    """
    if features_key == "blosum50":
        return PROJECT_ROOT / "runs" / "xgb_optuna", "xgb_blosum50"
    return (PROJECT_ROOT / "runs" / f"xgb_optuna_{features_key}",
            f"xgb_{features_key}")

# ── import 04_modelling as a module (digit-leading filename) ──
_spec = importlib.util.spec_from_file_location(
    "modelling04", PIPELINE_DIR / "04_modelling.py")
mod04 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod04)


def load_matrix(features_key: str, args=None):
    """Load split data + the arm's features exactly like 04_modelling main.

    Returns a featurizer provider: provider(bucket, tr_idx, te_idx) ->
    (X_tr, X_te). CSV arms build one static float64 matrix (historic
    behaviour); embedding arms (--pca-mode dimselect / flat_raw) stream
    the prepared H5 per bucket via 04's concat_window_slots, with
    fold-nested per-dim screening (12_dim_screening) per bucket —
    lazily, on first access, so --smoke only screens its 2 buckets.
    """
    split_path = (Path(args.split) if getattr(args, "split", None)
                  else DEFAULT_SPLIT_PATH)
    df_split = pd.read_csv(split_path)
    print(f"Split data: {split_path}  ({df_split.shape[0]} rows)")

    # per-peptide pad-count context features (verbatim from 04_modelling
    # main, width-inferred revision): flank width inferred from
    # full_context (19 -> 5, 29 -> 10) so pads match the table's actual
    # window; falls back to 5 (19-mer thesis variant). Legacy hardcoded 10
    # was wrong on every flank5 table (docs/r_pipeline_flank_flag_plan.md).
    _flank_w = 5
    if "full_context" in df_split.columns:
        _ctx_len = int(df_split["full_context"].astype(str).str.len().median())
        if _ctx_len >= 9 and (_ctx_len - 9) % 2 == 0:
            _flank_w = (_ctx_len - 9) // 2
    if "start" in df_split.columns and "n_pad" not in df_split.columns:
        df_split["n_pad"] = _flank_w - np.minimum(
            _flank_w, df_split["start"].astype(int) - 1)
    if ("protein_length" in df_split.columns and "end" in df_split.columns
            and "c_pad" not in df_split.columns):
        df_split["c_pad"] = _flank_w - np.minimum(
            _flank_w, df_split["protein_length"].astype(int)
            - df_split["end"].astype(int))

    feat_cfg = get_feature_set_config(features_key)
    csv_components, emb_components = mod04.resolve_components(feat_cfg)
    folds = df_split[FOLD_COL].to_numpy()
    y = df_split[LABEL_COL].to_numpy(dtype=np.int32)
    buckets = sorted(df_split[FOLD_COL].unique())
    pca_mode = getattr(args, "pca_mode", "flat") if args else "flat"

    if not emb_components:
        if pca_mode != "flat":
            raise ValueError(
                f"--pca-mode {pca_mode} needs an embedding component "
                f"('{features_key}' is CSV-only; use flat)")
        df, csv_cols, emb, _ = mod04.load_all_components(
            df_split, feat_cfg, "flat")
        assert not emb, f"unexpected embedding components: {list(emb)}"
        X = df[csv_cols].to_numpy(dtype=np.float64)
        X[np.isinf(X)] = np.nan          # XGBoost treats NaN as missing
        print(f"Features: {X.shape[1]}  |  CV buckets: {buckets}")

        def provider(bucket, tr_idx, te_idx, _X=X):
            return _X[tr_idx], _X[te_idx]
        return provider, folds, y, buckets

    # ── embedding arm ──
    if len(emb_components) != 1:
        raise ValueError(f"tuner supports exactly one embedding component, "
                         f"got {[c['_key'] for c in emb_components]}")
    comp = emb_components[0]
    if pca_mode not in ("dimselect", "flat_raw"):
        raise ValueError(
            f"embedding arms need --pca-mode dimselect|flat_raw, "
            f"got '{pca_mode}'")
    emb_data = mod04.load_embedding_data(comp["embedding_key"])
    if emb_data["n_samples"] != len(df_split):
        raise ValueError(
            f"Embedding '{comp['embedding_key']}' has "
            f"{emb_data['n_samples']} samples but split has "
            f"{len(df_split)} rows — wrong THESIS_VARIANT/split pairing?")
    window, D = emb_data["window"], emb_data["emb_dim"]

    if pca_mode == "flat_raw":
        n_feats = window * D
        print(f"Features: {n_feats} (flat_raw {window}x{D})  |  "
              f"CV buckets: {buckets}")

        def provider(bucket, tr_idx, te_idx):
            return (mod04.concat_window_slots(emb_data, tr_idx),
                    mod04.concat_window_slots(emb_data, te_idx))
        return provider, folds, y, buckets

    # dimselect: fold-nested screening per bucket (train rows only),
    # cached — mirrors 04's own cache_key scheme, but per OUTER bucket
    # (train = folds != bucket, scored on the bucket itself).
    top_n = int(args.top_n)
    if top_n > D:
        raise ValueError(f"--top-n {top_n} > D={D}")
    run_dir, _ = arm_paths(features_key)
    cache_dir = (Path(args.screen_cache_dir) if args.screen_cache_dir
                 else run_dir / "screening")
    print(f"Features: {window}x{top_n} (dimselect, screen="
          f"{args.screen_model}, cache={cache_dir})  |  "
          f"CV buckets: {buckets}")
    dims_map = {}

    def _dims_for(bucket):
        if bucket not in dims_map:
            tr_idx = np.where(folds != bucket)[0]
            dimscreen = importlib.import_module("12_dim_screening")
            ranking = dimscreen.screen_dims(
                emb_data["prepared_path"], tr_idx, y[tr_idx],
                folds[tr_idx], args.screen_model,
                cache_dir=cache_dir,
                cache_key=(f"{comp['_key']}__excl{bucket}__test{bucket}"
                           f"__{args.screen_model}"),
                n_jobs=args.screen_jobs,
                tag=f"{comp['_key']} excl={bucket} test={bucket}",
            )
            # rank by discriminative AUC; keep original ascending dim
            # order for the gathered block (04 convention)
            dims_map[bucket] = (ranking.nlargest(top_n, "auc_disc")
                                ["dim"].sort_values().tolist())
            print(f"  bucket {bucket}: screened top-{top_n} dims "
                  f"(cache miss -> computed)")
        return dims_map[bucket]

    def provider(bucket, tr_idx, te_idx):
        dims = _dims_for(bucket)
        return (mod04.concat_window_slots(emb_data, tr_idx, dims=dims),
                mod04.concat_window_slots(emb_data, te_idx, dims=dims))
    return provider, folds, y, buckets


def make_model_cfg(trial_params: dict) -> dict:
    """MODEL_REGISTRY['xgb'] + trial overrides (scale_pos_weight stays auto)."""
    cfg = copy.deepcopy(mod04.get_model_config("xgb"))
    cfg["params"].update(trial_params)
    return cfg


def eval_params(params: dict, provider, folds, y, buckets, tag="trial") -> dict:
    """6-bucket CV: train on fold != bucket, eval on bucket."""
    aucs, lls = [], []
    for bucket in buckets:
        tr_idx = np.where(folds != bucket)[0]
        te_idx = np.where(folds == bucket)[0]
        X_tr, X_te = provider(bucket, tr_idx, te_idx)
        model, metrics, y_prob = mod04.train_one_fold(
            make_model_cfg(params), X_tr, y[tr_idx], X_te, y[te_idx], bucket)
        aucs.append(metrics["auc_roc"])
        lls.append(log_loss(y[te_idx], y_prob, labels=[0, 1]))
        del model, X_tr, X_te      # emb arms: free the bucket block early
    res = {
        "auc_mean": float(np.mean(aucs)),
        "auc_std": float(np.std(aucs)),
        "logloss_mean": float(np.mean(lls)),
        "auc_folds": [float(a) for a in aucs],
        "logloss_folds": [float(l) for l in lls],
    }
    print(f"  [{tag}] AUC={res['auc_mean']:.4f}±{res['auc_std']:.4f} "
          f"logloss={res['logloss_mean']:.4f}")
    return res


def suggest(trial, full_space: bool = False, n_cap: int | None = None) -> dict:
    params = {
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 30.0,
                                                log=True),
        "gamma": trial.suggest_float("gamma", 1e-8, 5.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 100.0, log=True),
    }
    if full_space:
        # joint search: budget params inside the study (vs the two-phase
        # design where lr/n are held fixed here and re-scaled in --polish)
        params["learning_rate"] = trial.suggest_float(
            "learning_rate", 0.01, 0.3, log=True)
        # n_cap: emb arms cap the tree budget for wall-clock (a 6-bucket
        # trial at n=1000 costs ~7.5 h on the 6B dimselect matrix); the
        # cap used is recorded in best_params.json via payload_meta.
        n_hi = int(n_cap or 5000)
        params["n_estimators"] = trial.suggest_int(
            "n_estimators", 200, n_hi, log=True)
    return params


def open_study(db_name: str, run_dir: Path, study_name: str,
               seed: int = RANDOM_STATE) -> optuna.Study:
    """Open (or create) the arm's study, retrying on creation races.

    Two parallel workers calling create_study on a fresh db can collide
    on schema creation ('table studies already exists', bit job B of the
    first campaign). load_if_exists is not atomic over the shared FS, so
    we retry: the loser of the race just reopens the winner's schema.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    storage = f"sqlite:///{run_dir / db_name}"
    last: Exception | None = None
    for attempt in range(5):
        try:
            return optuna.create_study(
                study_name=study_name, storage=storage, load_if_exists=True,
                direction="maximize",
                sampler=TPESampler(seed=seed, multivariate=True),
            )
        except (SQLOperationalError, optuna.exceptions.StorageInternalError,
                RuntimeError) as e:
            last = e
            print(f"  [study race/lock {attempt + 1}/5] {e}; retry in 30s")
            time.sleep(30)
    raise last


def dump_trials(study: optuna.Study, path: Path) -> None:
    df_t = study.trials_dataframe()
    df_t.to_csv(path, index=False)
    print(f"Trials table -> {path}")


def run_tune(args) -> None:
    features = args.features
    if args.pca_mode == "dimselect" and not args.top_n:
        raise ValueError("--pca-mode dimselect requires --top-n N")
    run_dir, study_name = arm_paths(features)
    provider, folds, y, buckets = load_matrix(features, args)
    # smoke always stays light (100 trees, 2 buckets) even with --full-space;
    # real full-space runs search lr/n inside the study instead of the base
    full = bool(getattr(args, "full_space", False)) and not args.smoke
    sfx = "_full" if full else ""
    n_est = 100 if args.smoke else 1000
    base = {} if full else {"n_estimators": n_est}

    if args.smoke:
        study = open_study(f"study_smoke{sfx}.db", run_dir, study_name)
        buckets = buckets[:2]          # 2 fits only — wiring check
        n_trials = args.trials or 2
    else:
        study = open_study(f"study{sfx}.db", run_dir, study_name,
                           seed=args.seed)
        n_trials = args.trials or 50

    def objective(trial):
        params = {**base, **suggest(trial, full_space=full,
                                     n_cap=args.max_n_estimators)}
        res = eval_params(params, provider, folds, y, buckets)
        trial.set_user_attr("logloss_mean", res["logloss_mean"])
        trial.set_user_attr("auc_folds", res["auc_folds"])
        trial.set_user_attr("logloss_folds", res["logloss_folds"])
        return res["auc_mean"]

    study.optimize(objective, n_trials=n_trials)

    tag = ("smoke" if args.smoke else ("full" if full else "tuned"))
    out = run_dir / (f"best_params_{tag}.json")
    best = study.best_trial
    payload = {**base, **best.params}
    payload_meta = {
        "params": payload,
        "auc_mean": best.value,
        "logloss_mean": best.user_attrs.get("logloss_mean"),
        "auc_folds": best.user_attrs.get("auc_folds"),
        "study_name": study_name,
        "features": features,
        "split": str(Path(args.split) if args.split else DEFAULT_SPLIT_PATH),
        "pca_mode": args.pca_mode,
        "top_n": (int(args.top_n) if args.pca_mode == "dimselect"
                  and args.top_n else None),
        "screen_model": (args.screen_model if args.pca_mode == "dimselect"
                         else None),
        "n_estimators_cap": (int(args.max_n_estimators)
                              if args.max_n_estimators else None),
        "mode": tag,
        "search_space": ("full (lr, n_estimators included)"
                         if full else "two-phase (fixed lr=0.1, n=1000)"),
    }
    out.write_text(json.dumps(payload_meta, indent=2))
    dump_trials(study, run_dir / f"trials_{tag}.csv")
    print(f"\nBest {tag} AUC={best.value:.4f}  params={best.params}")
    print(f"Best params -> {out}")


def run_polish(args) -> None:
    """Low-LR phase 6: winner's structural params, lr x n_estimators grid.

    two-phase: winner searched the 7 structural params at fixed lr=0.1/n=1000
    -> combos try 4 (lr, n) budgets around them.
    full_space: winner already searched lr/n too -> combos swap ONLY the
    budget; the search winner competes with its own searched lr/n.
    """
    features = args.features
    full_space = bool(getattr(args, "full_space", False))
    run_dir, study_name = arm_paths(features)
    provider, folds, y, buckets = load_matrix(features, args)
    sfx = "_full" if full_space else ""
    study = open_study(f"study{sfx}.db", run_dir, study_name)
    n_trials = len(study.trials)
    assert n_trials > 0, "no trials in study — run tuning first"
    best_params = dict(study.best_trial.params)
    if full_space:
        structural = {k: v for k, v in best_params.items()
                      if k not in ("learning_rate", "n_estimators")}
        winner_params = best_params
    else:
        structural = best_params
        winner_params = {"n_estimators": 1000, **best_params}
    tuned_auc = study.best_trial.value
    tuned_logloss = study.best_trial.user_attrs.get("logloss_mean")
    print(f"Study winner: AUC={tuned_auc:.4f}  {winner_params}")

    candidates = []
    for lr in (0.01, 0.02):
        for n_est in (3000, 5000):
            candidates.append({**structural,
                               "learning_rate": lr, "n_estimators": n_est})

    results = []
    for params in candidates:
        res = eval_params(params, provider, folds, y, buckets, tag="polish")
        results.append({"params": params, **res})

    best = max(results, key=lambda r: r["auc_mean"])
    fixed = {"params": winner_params,
             "auc_mean": tuned_auc, "logloss_mean": tuned_logloss,
             "auc_std": study.best_trial.user_attrs.get("auc_folds") and
             float(np.std(study.best_trial.user_attrs["auc_folds"])) or None,
             "source": ("full-space search winner (lr, n searched)"
                        if full_space else
                        "tune winner (lr=0.1, n=1000)")}
    final = fixed if fixed["auc_mean"] >= best["auc_mean"] else {
        **best, "source": "low-LR polish"}
    out = run_dir / f"polish_results{sfx}.json"
    out.write_text(json.dumps({
        "tuned_winner": fixed, "polish_candidates": results,
        "final": final}, indent=2))
    # final model-ready params (for 04_modelling --xgb-params)
    (run_dir / f"best_params{'_full' if full_space else ''}.json").write_text(
        json.dumps({"params": final["params"], "auc_mean": final["auc_mean"],
                    "source": final["source"]}, indent=2))
    print(f"\nFINAL AUC={final['auc_mean']:.4f}  ({final['source']})")
    print(f"  params: {final['params']}")
    print(f"  -> {out} + best_params.json")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--trials", type=int, default=None,
                   help="trials this job contributes (default: 50, or 2 "
                        "for --smoke)")
    p.add_argument("--features", type=str, default="blosum50",
                   help="feature-set key from FEATURE_SETS (default "
                        "blosum50; e.g. handcrafted_blosum50). Each arm "
                        "gets its own study and runs/xgb_optuna_<features>/ "
                        "dir, so trials never mix across arms.")
    p.add_argument("--seed", type=int, default=RANDOM_STATE,
                   help="TPE sampler seed; give each parallel job a "
                        "different seed (e.g. 42 / 143) so their random "
                        "startup trials don't duplicate")
    p.add_argument("--polish", action="store_true",
                   help="run low-LR polish on finished study")
    p.add_argument("--full-space", action="store_true", dest="full_space",
                   help="search learning_rate (0.01-0.3, log) and "
                        "n_estimators (200-5000, log) INSIDE the study "
                        "(9 params, one search) instead of the two-phase "
                        "fixed-budget design. Uses study_full.db and "
                        "best_params_full.json; existing two-phase "
                        "artifacts untouched.")
    p.add_argument("--pca-mode", type=str, default="flat",
                   choices=["flat", "flat_raw", "dimselect"],
                   help="featurization. flat = CSV feature arms (historic "
                        "default). flat_raw / dimselect = single "
                        "embedding_windows component arms, mirroring "
                        "04_modelling's modes (raw window slots / "
                        "fold-nested screened top-N dims).")
    p.add_argument("--top-n", type=int, default=None, dest="top_n",
                   help="dims to keep for --pca-mode dimselect "
                        "(required with that mode)")
    p.add_argument("--screen-model", type=str, default="xgb",
                   choices=["xgb", "lr_l2"],
                   help="per-dim screener for dimselect (house default "
                        "xgb, same as the dimselect campaigns)")
    p.add_argument("--screen-jobs", type=int, default=12,
                   help="joblib workers for the per-dim screening loop")
    p.add_argument("--screen-cache-dir", type=str, default=None,
                   dest="screen_cache_dir",
                   help="screening cache dir (default: the arm's "
                        "runs/xgb_optuna_<features>/screening). Sharing "
                        "an existing campaign's screening/ is safe: "
                        "tuner cache keys (excl=b, test=b) never collide "
                        "with nested-CV keys (excl=k, test=j).")
    p.add_argument("--split", type=str, default=None,
                   help="split CSV override (default: config "
                        "DEFAULT_SPLIT_PATH; honors env THESIS_SPLIT). "
                        "Pin this for emb arms so the fold source is "
                        "explicit even if config defaults flip.")
    p.add_argument("--max-n-estimators", type=int, default=None,
                   dest="max_n_estimators",
                   help="cap the --full-space n_estimators upper bound "
                        "(house 5000). Emb arms: cap for wall-clock — "
                        "trials are SQLite-atomic, a timeout only loses "
                        "the in-flight trial.")
    p.add_argument("--smoke", action="store_true",
                   help="wiring check: 100 trees, 2 buckets, smoke study")
    return p.parse_args()


if __name__ == "__main__":
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    args = parse_args()
    if args.polish:
        run_polish(args)
    else:
        run_tune(args)
