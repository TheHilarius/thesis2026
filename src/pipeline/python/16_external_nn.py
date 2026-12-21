"""
16_external_nn.py
Score the Assarsson 9-mer external set with the LOCKED CNN / FFNN
champions — state_dict replay, NO retraining.

Scope (approved for this campaign): the two DL winners of the
embedding-compare campaign consume session 1's prepared windows
directly — RAW 19x2560, NO scaler, because the emb-only training path
never normalizes inputs (verified against 05a/06a: WindowDataset feeds
h5 rows `.T` to the CNN, FlatWindowDataset feeds `reshape(-1)` to the
FFNN). The architectures are rebuilt via the existing classes
(05c_cnn_models.build_cnn / 06c_ffnn_models.build_ffnn) with the LOCKED
configs, cross-checked against the params echo in the run's
cv_results JSON (hard-fail on any mismatch — wrong run detection),
each of the 30 nested state_dicts
(<run_tag>_outer<o>_inner<p>.pt) predicts all rows and the
probabilities are averaged — same ensemble logic as 05a/06a inner
averaging and 14's all-inner averaging.

LOCKED runs (this campaign):
  CNN : runs/embedding_compare_6b/cnn_6b_r2/models/cnn
        run-tag cnn_simple_k19_c128_emb_esmc6b_win_padtoken_cnn
        (cnn_simple_k19, channels 128, dropout 0.2, pool meanmax)
  FFNN: runs/embedding_compare_6b/ffnn_6b/models/ffnn
        run-tag ffnn_simple_w512_emb_esmc6b_win_padtoken_ffnn
        (ffnn_simple, width 512, dropout 0.5)

Inputs:
  data/processed/df_assarsson.csv (meta; LOCKED 9-mer policy filter —
    73 rows, 47 pos / 26 neg, hard-asserted; the 31 10-mers stay
    parked in the base tables)
  data/processed/embeddings_prepared/assarsson/
      esmc6b_win_padtoken_prepared_assarsson9mer.h5  (73, 19, 2560)

Outputs (same layout as 14 --dataset assarsson; timestamped, nothing
clobbered):
  results/external/assarsson_<run_tag>_predictions_<ts>.csv
  results/external/assarsson_<run_tag>_metrics_<ts>.json

Usage (env_esmc_server carries torch + h5py + sklearn):
  env_esmc_server/bin/python src/pipeline/python/16_external_nn.py \\
      --family cnn \\
      --model-dir runs/embedding_compare_6b/cnn_6b_r2/models/cnn \\
      --run-tag cnn_simple_k19_c128_emb_esmc6b_win_padtoken_cnn
  env_esmc_server/bin/python src/pipeline/python/16_external_nn.py \\
      --family ffnn \\
      --model-dir runs/embedding_compare_6b/ffnn_6b/models/ffnn \\
      --run-tag ffnn_simple_w512_emb_esmc6b_win_padtoken_ffnn
"""

import sys
import os
import argparse
import glob
import importlib.util
import json
import time
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

# ── Config: same folder's config.py ────────────────────────────────────────
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import config  # noqa: E402


def _load_module(name, filename):
    """Import a numbered pipeline module (05c/06c/14) by file path."""
    spec = importlib.util.spec_from_file_location(
        name, Path(SRC_DIR) / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


# Re-use 14's helpers (confusion_block, youden_threshold, per_model_auc_
# stats, score_summary, classification_block, print_*). Module-level code
# only binds config + 04_modelling; main() is guarded and never runs.
P14 = _load_module("predict_external_mod", "14_predict_external.py")
M = P14.M                       # 04_modelling (compute_metrics etc.)
CNN_MOD = _load_module("cnn_models_mod", "05c_cnn_models.py")
FFNN_MOD = _load_module("ffnn_models_mod", "06c_ffnn_models.py")

# LOCKED training echoes (champion-test certificates) — the run is only
# accepted if its cv_results params echo matches these exactly.
LOCKED_ECHO = {
    "cnn": {"lr": 3e-4, "batch_size": 256},
    "ffnn": {"lr": 1e-4, "batch_size": 512},
}
DEFAULT_MODEL_KEY = {"cnn": "cnn_simple_k19", "ffnn": "ffnn_simple"}
DEFAULT_FEATURES = "emb_esmc6b_win_padtoken"
DEFAULT_EMB_KEY = "esmc6b_win_padtoken"


def parse_args():
    p = argparse.ArgumentParser(
        description="16_external_nn: score the Assarsson 9-mer set with "
                    "the locked CNN/FFNN champions (state_dict replay, "
                    "no retraining)")
    p.add_argument("--family", required=True, choices=["cnn", "ffnn"],
                   help="Model family (locks the rebuild path + defaults)")
    p.add_argument("--model-dir", required=True,
                   help="Directory holding the 30 state_dicts + "
                        "cv_results JSON")
    p.add_argument("--run-tag", required=True,
                   help="Exact on-disk prefix INCLUDING the family suffix, "
                        "e.g. cnn_simple_k19_c128_emb_esmc6b_win_padtoken_"
                        "cnn — files <run_tag>_outer<i>_inner<j>.pt")
    p.add_argument("--model", default=None,
                   help="Registry key (default per family: "
                        "cnn_simple_k19 / ffnn_simple)")
    p.add_argument("--features", default=DEFAULT_FEATURES,
                   help=f"Feature-set key (default: {DEFAULT_FEATURES} — "
                        "must match the training echo)")
    p.add_argument("--channels", type=int, default=None,
                   help="CNN channels override (LOCKED champion: 128)")
    p.add_argument("--width", type=int, default=None,
                   help="FFNN width override (LOCKED champion: 512)")
    p.add_argument("--dropout", type=float, default=None,
                   help="Dropout (LOCKED champions: cnn 0.2 / ffnn 0.5)")
    p.add_argument("--pool", default=None,
                   help="CNN pooling mode (LOCKED champion: meanmax)")
    p.add_argument("--emb-h5", default=None,
                   help="Prepared-H5 path (default: session 1's manifest "
                        "naming under data/processed/embeddings_prepared/"
                        "assarsson/)")
    p.add_argument("--out-dir", default=None,
                   help="Output dir (default: results/external)")
    p.add_argument("--device", default="cpu",
                   help="Inference device (default: cpu — 73 rows)")
    return p.parse_args()


def resolve_defaults(args):
    """Fill family defaults from the LOCKED champion configs."""
    if args.model is None:
        args.model = DEFAULT_MODEL_KEY[args.family]
    if args.family == "cnn":
        if args.channels is None:
            args.channels = 128
        if args.dropout is None:
            args.dropout = 0.2
        if args.pool is None:
            args.pool = "meanmax"
    else:
        if args.width is None:
            args.width = 512
        if args.dropout is None:
            args.dropout = 0.5
    return args


def resolve_model_dir(arg_model_dir):
    model_dir = Path(arg_model_dir)
    if not model_dir.is_absolute():
        model_dir = config.PROJECT_ROOT / model_dir
    return model_dir


def discover_state_dicts(model_dir, run_tag):
    """Find (outer, inner, path) state_dict triples for a run-tag."""
    pairs = []
    outer = 0
    while True:
        found_any = False
        inner = 0
        while True:
            m = model_dir / f"{run_tag}_outer{outer}_inner{inner}.pt"
            if m.exists():
                found_any = True
                pairs.append((outer, inner, m))
                inner += 1
            else:
                break
        if not found_any:
            break
        outer += 1
    if not pairs:
        raise FileNotFoundError(
            f"No state_dicts found for run-tag '{run_tag}' in {model_dir} "
            f"(pattern: {run_tag}_outer<i>_inner<j>.pt)")
    return pairs


def load_cv_echo(model_dir, run_tag):
    """Latest cv_results JSON for the run-tag (the params echo)."""
    cands = sorted(glob.glob(str(model_dir / f"cv_results_{run_tag}_*.json")))
    if not cands:
        raise FileNotFoundError(
            f"No cv_results_{run_tag}_*.json in {model_dir} — the params "
            f"echo is required to cross-check the rebuilt architecture.")
    path = Path(cands[-1])          # latest timestamp wins
    with open(path) as f:
        return json.load(f), path


def cross_check_echo(echo, echo_path, args, window, emb_dim):
    """Hard-fail unless the echo matches the LOCKED champion config."""
    problems = []
    cfg = echo.get("config", {})
    if echo.get("features_key") != args.features:
        problems.append(f"features_key {echo.get('features_key')!r} != "
                        f"{args.features!r}")
    if echo.get("model_key") != args.model:
        problems.append(f"model_key {echo.get('model_key')!r} != "
                        f"{args.model!r}")
    if cfg.get("cv_mode") != "nested":
        problems.append(f"cv_mode {cfg.get('cv_mode')!r} != 'nested'")
    if cfg.get("total_models") != 30:
        problems.append(f"total_models {cfg.get('total_models')!r} != 30")
    if int(cfg.get("emb_dim", -1)) != int(emb_dim):
        problems.append(f"emb_dim {cfg.get('emb_dim')!r} != {emb_dim}")
    if int(cfg.get("window", -1)) != int(window):
        problems.append(f"window {cfg.get('window')!r} != {window}")
    locked = LOCKED_ECHO[args.family]
    if abs(float(cfg.get("lr", -1)) - locked["lr"]) > 1e-12:
        problems.append(f"lr {cfg.get('lr')!r} != {locked['lr']}")
    if int(cfg.get("batch_size", -1)) != locked["batch_size"]:
        problems.append(f"batch_size {cfg.get('batch_size')!r} != "
                        f"{locked['batch_size']}")
    hp = cfg.get("hyperparameters", {})
    if args.family == "cnn":
        if int(hp.get("channels", -1)) != int(args.channels):
            problems.append(f"channels {hp.get('channels')!r} != "
                            f"{args.channels}")
        if int(hp.get("kernel", -1)) != 19:
            problems.append(f"kernel {hp.get('kernel')!r} != 19")
        if hp.get("pool") != args.pool:
            problems.append(f"pool {hp.get('pool')!r} != {args.pool!r}")
        if abs(float(hp.get("dropout", -1)) - float(args.dropout)) > 1e-12:
            problems.append(f"dropout {hp.get('dropout')!r} != "
                            f"{args.dropout}")
    else:
        if int(hp.get("width", -1)) != int(args.width):
            problems.append(f"width {hp.get('width')!r} != {args.width}")
        if int(hp.get("layers", -1)) != 1:
            problems.append(f"layers {hp.get('layers')!r} != 1")
        if abs(float(hp.get("dropout", -1)) - float(args.dropout)) > 1e-12:
            problems.append(f"dropout {hp.get('dropout')!r} != "
                            f"{args.dropout}")
        if int(cfg.get("in_dim", -1)) != int(window * emb_dim):
            problems.append(f"in_dim {cfg.get('in_dim')!r} != "
                            f"{window * emb_dim}")
    if problems:
        sys.exit("FATAL: cv_results echo does not match the LOCKED "
                 f"{args.family} champion config ({echo_path.name}):\n  - "
                 + "\n  - ".join(problems))


def build_net(args, emb_dim, window):
    """Rebuild the architecture via the existing model classes."""
    if args.family == "cnn":
        net = CNN_MOD.build_cnn(args.model, emb_dim, window=window,
                                channels_override=args.channels,
                                dropout_override=args.dropout,
                                pool_override=args.pool)
    else:
        net = FFNN_MOD.build_ffnn(args.model, window * emb_dim,
                                   width_override=args.width,
                                   dropout_override=args.dropout)
    return net


def load_data(args):
    """Meta table (9-mer policy) + prepared windows, aligned + asserted."""
    emb_h5 = (Path(args.emb_h5) if args.emb_h5 else
              config.DATA_DIR / "embeddings_prepared" / "assarsson"
              / f"{DEFAULT_EMB_KEY}_prepared_assarsson9mer.h5")
    if not emb_h5.exists():
        sys.exit(f"FATAL: prepared Assarsson H5 not found: {emb_h5}")

    meta_path = config.DATA_DIR / "df_assarsson.csv"
    meta_cols = ["peptide", "classification", "pep_length", config.LABEL_COL,
                 "true_label", "rank", "ba_rank"]
    df = pd.read_csv(meta_path)
    absent = [c for c in meta_cols if c not in df.columns]
    if absent:
        sys.exit(f"FATAL: meta table {meta_path} lacks columns: {absent}")
    df = df[df["pep_length"] == 9].reset_index(drop=True)
    n_rows, n_pos = len(df), int((df[config.LABEL_COL] == 1).sum())
    n_neg = int((df[config.LABEL_COL] == 0).sum())
    if (n_rows, n_pos, n_neg) != (73, 47, 26):
        sys.exit(f"FATAL: 9-mer subset is ({n_rows}, {n_pos}, {n_neg}) — "
                 f"locked policy expects (73, 47, 26); table changed.")

    with h5py.File(emb_h5, "r") as f:
        Xw = f["windows"][:]                    # (73, 19, 2560) f32
        h5_labels = f["labels"][:]
        h5_peps = [p.decode() if isinstance(p, bytes) else str(p)
                   for p in f["peptide_seqs"][:]]
        emb_dim = int(f.attrs.get("emb_dim", 0))
        window = int(f.attrs.get("window", 29))
    if len(Xw) != len(df):
        sys.exit(f"FATAL: prepared H5 has {len(Xw)} rows but the 9-mer "
                 f"table has {len(df)}.")
    if h5_peps != df["peptide"].tolist():
        sys.exit("FATAL: prepared-H5 peptide order != 9-mer meta order "
                 "(bidirectional check failed).")
    if not np.array_equal(np.asarray(h5_labels).astype(int),
                          df[config.LABEL_COL].to_numpy().astype(int)):
        sys.exit("FATAL: prepared-H5 labels != meta labels.")
    return df, Xw, emb_dim, window, emb_h5


def main():
    args = resolve_defaults(parse_args())
    t0 = time.time()

    model_dir = resolve_model_dir(args.model_dir)
    echo, echo_path = load_cv_echo(model_dir, args.run_tag)

    print("=" * 80)
    print(f"  16_EXTERNAL_NN — ASSARSSON 9-MER EXTERNAL VALIDATION")
    print("=" * 80)
    print(f"  Timestamp:    {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Family:       {args.family}")
    print(f"  Run tag:      {args.run_tag}")
    print(f"  Model dir:    {model_dir}")
    print(f"  Model key:    {args.model}")
    print(f"  Features:     {args.features}")
    if args.family == "cnn":
        print(f"  Channels:     {args.channels}  dropout {args.dropout}  "
              f"pool {args.pool}")
    else:
        print(f"  Width:        {args.width}  dropout {args.dropout}")
    print(f"  Echo file:    {echo_path.name}")
    print("=" * 80)

    df, Xw, emb_dim, window, emb_h5 = load_data(args)
    print(f"\n  Emb H5: {emb_h5}")
    print(f"  Windows: {Xw.shape[0]} x {Xw.shape[1]} x {Xw.shape[2]} "
          f"(raw, no scaler — 05a/06a convention)")

    # LOCKED-config cross-check BEFORE any prediction
    cross_check_echo(echo, echo_path, args, window, emb_dim)
    print(f"  [OK] cv_results echo matches the locked champion config")

    # Rebuild the architecture + param-count guard vs the echo
    net = build_net(args, emb_dim, window)
    n_params = sum(p.numel() for p in net.parameters())
    echo_params = int(echo["config"].get("n_params", -1))
    if echo_params != n_params:
        sys.exit(f"FATAL: rebuilt {args.family} has {n_params} params but "
                 f"the echo says {echo_params} — architecture mismatch.")
    print(f"  [OK] rebuilt net params {n_params} == echo n_params")

    # Discover the 30 nested state_dicts
    pairs = discover_state_dicts(model_dir, args.run_tag)
    if len(pairs) != 30:
        sys.exit(f"FATAL: expected 30 nested state_dicts "
                 f"(6 outer x 5 inner), found {len(pairs)}.")
    print(f"\nState dicts found: {len(pairs)} "
          f"(outer 0..{pairs[-1][0]}, inner 0..{pairs[-1][1]})")

    # Raw input tensor — exact 05a/06a feeding convention
    if args.family == "cnn":
        # WindowDataset: h5 row (L, D) -> .T -> (D, L); batched here.
        X = torch.from_numpy(
            np.ascontiguousarray(Xw.transpose(0, 2, 1))).float()
    else:
        # FlatWindowDataset: h5 row (L, D) -> reshape(-1) slot-major.
        X = torch.from_numpy(
            np.ascontiguousarray(Xw.reshape(len(Xw), -1))).float()
    device = torch.device(args.device)

    y_true = df[config.LABEL_COL].to_numpy().astype(np.int32)
    all_probs = []
    per_model = {}
    for outer, inner, sd_path in pairs:
        net = build_net(args, emb_dim, window).to(device)
        state = torch.load(sd_path, map_location=device)
        net.load_state_dict(state)          # strict: layout must match
        net.eval()
        with torch.no_grad():
            probs = torch.sigmoid(net(X.to(device))).cpu().numpy()
        all_probs.append(probs)
        per_model[f"prob_outer{outer}_inner{inner}"] = probs
        print(f"  [{outer}/{inner}] predicted {len(probs)} rows "
              f"(pos_frac={probs.mean():.3f})")

    avg_probs = np.mean(all_probs, axis=0)

    # ── Metrics: 14-parity (fixed 0.5 threshold, Youden reported) ──
    THR = 0.5
    metrics = M.compute_metrics(y_true, avg_probs, threshold=THR)
    cm = P14.confusion_block(y_true, avg_probs, THR)
    j_thr = P14.youden_threshold(y_true, avg_probs)
    j_metrics = M.compute_metrics(y_true, avg_probs, threshold=j_thr)
    j_cm = P14.confusion_block(y_true, avg_probs, j_thr)
    spread = P14.per_model_auc_stats(y_true, per_model)
    ssum = P14.score_summary(y_true, avg_probs)
    by_class = P14.classification_block(df, y_true, avg_probs, THR)

    print(f"\n{'=' * 80}")
    print(f"EXTERNAL VALIDATION (assarsson, {args.family}) — ensemble of "
          f"{len(all_probs)} state_dicts")
    print("=" * 80)
    print(f"  Rows: {len(y_true)}  (pos={int(y_true.sum())}, "
          f"neg={int(len(y_true) - y_true.sum())})")
    print(f"\n  Ensemble metrics (threshold {THR}):")
    M.print_metrics(metrics, prefix="  ")
    P14.print_confusion(cm, prefix="  ", label=f"threshold {THR}")
    print(f"\n  Youden-optimal threshold: {j_thr:.4f}")
    print(f"  AUROC {j_metrics['auc_roc']:.4f}  |  Acc "
          f"{j_metrics['accuracy']:.4f}  |  MCC {j_metrics['mcc']:.4f}  "
          f"|  F1 {j_metrics['f1']:.4f}")
    print(f"\n  Score summary (ensemble prob_avg):")
    print(f"    true pos: mean={ssum['pos_mean']:.3f} "
          f"(std {ssum['pos_std']:.3f})")
    print(f"    true neg: mean={ssum['neg_mean']:.3f} "
          f"(std {ssum['neg_std']:.3f})")
    if spread is not None:
        print(f"\n  Per-fold-model AUC: mean={spread['mean']:.4f} "
              f"± {spread['std']:.4f}  (min {spread['min']:.4f}, "
              f"max {spread['max']:.4f}, n={spread['n_models']})")
    P14.print_classification(by_class)

    # ── Save (timestamped — never clobbers earlier runs) ──
    out_dir = (Path(args.out_dir) if args.out_dir else
               config.PROJECT_ROOT / "results" / "external")
    if not out_dir.is_absolute():
        out_dir = config.PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    out = df[["peptide", "classification", "pep_length",
              config.LABEL_COL, "true_label", "rank", "ba_rank"]].copy()
    out["prob_avg"] = avg_probs
    for name, probs in per_model.items():
        out[name] = probs
    pred_path = out_dir / (
        f"assarsson_{args.run_tag}_predictions_{timestamp}.csv")
    out.to_csv(pred_path, index=False)
    print(f"\nPredictions saved: {pred_path}")

    cv_auc = echo.get("cv_summary", {}).get("auc_roc", {})
    payload = {
        "dataset": "assarsson",
        "edition": config.ALLELE,
        "family": args.family,
        "run_tag": args.run_tag,
        "model_dir": str(model_dir),
        "model": args.model,
        "features": args.features,
        "emb_h5": str(emb_h5),
        "cv_results_echo": str(echo_path),
        "arch": {
            "channels": args.channels if args.family == "cnn" else None,
            "width": args.width if args.family == "ffnn" else None,
            "dropout": args.dropout,
            "pool": args.pool if args.family == "cnn" else None,
            "lr": LOCKED_ECHO[args.family]["lr"],
            "batch_size": LOCKED_ECHO[args.family]["batch_size"],
            "emb_dim": emb_dim,
            "window": window,
            "in_dim": (window * emb_dim if args.family == "ffnn"
                       else None),
            "n_params": n_params,
        },
        "input": "raw prepared windows (no scaler — 05a/06a convention)",
        "n_models": len(all_probs),
        "n_rows": int(len(y_true)),
        "n_pos": int(y_true.sum()),
        "n_neg": int(len(y_true) - y_true.sum()),
        "timestamp": timestamp,
        "policy": ("9mer_only (pep_length==9, 73 rows — locked campaign "
                   "policy; the 31 10-mers stay parked in the base tables)"),
        "cv_reference": {
            "pooled_auc_roc_mean": cv_auc.get("mean"),
            "pooled_auc_roc_std": cv_auc.get("std"),
        },
        "metrics": metrics,
        "confusion": cm,
        "youden": {"threshold": j_thr, "metrics": j_metrics,
                   "confusion": j_cm},
        "score_summary": ssum,
        "per_model_auc": spread,
        "by_classification": by_class,
    }
    metrics_path = out_dir / (
        f"assarsson_{args.run_tag}_metrics_{timestamp}.json")
    with open(metrics_path, "w") as f:
        json.dump(payload, f, indent=2, default=str)
    print(f"Metrics saved:     {metrics_path}")

    print(f"\nDone in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
