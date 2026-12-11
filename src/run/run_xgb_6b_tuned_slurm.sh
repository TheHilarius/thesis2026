#!/bin/bash
# run_xgb_6b_tuned_slurm.sh — XGB 6B dimselect TUNED nested-CV run.
#
# The tuned arm of the 6B chapter: the optuna full-space winner from
# runs/xgb_optuna_emb_esmc6b_win_padtoken/best_params_full.json
# (job 343869, 15 trials, flat-protocol trial AUC 0.6967 — BELOW the
# default 0.7189; the bar is wanted anyway for the tuning figure).
# Featurization replicates the untuned ladder arm EXACTLY (variant
# flank5_rmdup prepared H5 + --split h6_pepcut1 fold CSV + the shared
# screening cache runs/dimselect_flank5_6b_rmdup_h6/screening — cache
# hits, per-dim screening is NOT recomputed); ONLY --xgb-params differs
# from the untuned n1437 arm. Row set verified row-identical to the canon
# (45,278 rows, same folds) on Dec 10, so the untuned-vs-tuned pair is
# paired-DeLong compatible.
#
# Protocol: nested 6 outer x 5 inner = 30 models (04_modelling default),
# outer-test = 5-inner average, XGB scale_pos_weight auto per fold,
# eval_metric logloss + random_state 42 kept from the registry (merged,
# not overridden).
#
# Sizing (padded on purpose): the untuned 1000-tree n1437 arm took 29 h at
# 12 cpus (job 256953); this run is 419/1000 trees -> est. ~12 h at 12
# cpus. --time=24:00:00 leaves ~2x margin. Peak RSS of the untuned arm was
# 18 GB -> --mem=48G keeps the proven headroom.
# CPU NODE TOPOLOGY (learned the hard way, 2026-12-11): cpu nodes are 8-12
# cores (node07 28, node12 32) and the largest idle capacity seen is 16 --
# a --cpus-per-task=24 job can NEVER schedule there (job 369497 starved
# >27 h). Never request more than 12 for this campaign.
#
# Results: runs/xgb_6b_dimselect1437_tuned_nested/models/dimselect/
#   cv_results_xgb_emb_esmc6b_win_padtoken_dimselect_top1437_xgb_<ts>.json
# (outer_val_predictions included -> pooled DeLong for the 55 analysis).
#
# Submit (repo root on hub1; sbatch does not create log dirs):
#   bash src/run/run_xgb_6b_tuned_slurm.sh --submit
# Smoke (2 inner folds? no — 04 has no cheap mode; verify params in the
#   log header instead: the first OUTER block appears within ~30 min):
#   tail -n 40 runs/xgb_6b_dimselect1437_tuned_nested/logs/slurm/xgb6b_tuned_<jobid>.out
#SBATCH --job-name=xgb6b_tuned
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail

OUT="runs/xgb_6b_dimselect1437_tuned_nested"
VARIANT="flank5_rmdup"   # ladder convention: prepared H5 flank5_rmdup ...
SPLIT="data/processed/df_all_with_folds_flank5_rmdup_updated_h6_pepcut1.csv"  # ... + h6_pepcut1 fold CSV (row-identical to canon)
SCREEN_CACHE="runs/dimselect_flank5_6b_rmdup_h6/screening"
XGB_PARAMS='{"max_depth": 5, "min_child_weight": 25.938677307701816, "gamma": 0.13513359714093906, "subsample": 0.5730107537575806, "colsample_bytree": 0.562990558816373, "reg_alpha": 0.0006496592585667571, "reg_lambda": 36.41176870527364, "learning_rate": 0.05418608884640093, "n_estimators": 419}'

# ── submitter mode ──
if [[ "${1:-}" == "--submit" ]]; then
    shift
    HOURS="24"
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --hours) HOURS="$2"; shift 2 ;;
            *) echo "unknown arg $1" >&2; exit 1 ;;
        esac
    done
    mkdir -p "$OUT/logs/slurm"   # sbatch does not create log dirs
    JOB=$(sbatch --job-name="xgb6b_tuned" --time="${HOURS}:00:00" \
        --output="$OUT/logs/slurm/xgb6b_tuned_%j.out" \
        --error="$OUT/logs/slurm/xgb6b_tuned_%j.err" \
        --export=ALL "$0" | awk '{print $4}')
    echo "submitted xgb 6B tuned nested (job ${JOB}, ${HOURS}h) -> $OUT/models/dimselect/"
    exit 0
fi

# ── worker mode (under SLURM) ──
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"

if [ -f "env_esmc_server/bin/activate" ]; then
    source env_esmc_server/bin/activate
    echo "Activated env_esmc_server"
else
    echo "ERROR: No venv at env_esmc_server/bin/activate"
    exit 1
fi

export PYTHONUNBUFFERED=1
export THESIS_VARIANT="$VARIANT"

# Fail fast if the fold CSV or the shared screening cache is missing
if [ ! -f "$SPLIT" ]; then
    echo "FATAL: split CSV $SPLIT missing" >&2; exit 1
fi
if [ ! -d "$SCREEN_CACHE" ]; then
    echo "FATAL: screening cache $SCREEN_CACHE missing (per-dim screening would recompute, ~hours)" >&2; exit 1
fi

# 04 never mkdir: pre-create the full tree
mkdir -p "$OUT/models/dimselect" "$OUT/logs" "$OUT/results" "$OUT/plots"

echo "xgb 6B TUNED nested: features=emb_esmc6b_win_padtoken pca_mode=dimselect top_n=1437"
echo "  variant='${VARIANT}' split=${SPLIT}"
echo "  screen_cache=${SCREEN_CACHE} (shared with the untuned ladder arm)"
echo "  xgb_params=${XGB_PARAMS}"
echo "  out=${OUT}  ($(date))"

python src/pipeline/python/04_modelling.py \
    --model xgb \
    --features emb_esmc6b_win_padtoken \
    --pca-mode dimselect \
    --top-n 1437 \
    --screen-model xgb \
    --screen-cache-dir "$SCREEN_CACHE" \
    --screen-jobs "${SLURM_CPUS_PER_TASK:-12}" \
    --split "$SPLIT" \
    --xgb-params "$XGB_PARAMS" \
    --out-root "$OUT"

echo "--- xgb 6B tuned nested done ($(date)) ---"
echo "Results: $OUT/models/dimselect/cv_results_*.json"
