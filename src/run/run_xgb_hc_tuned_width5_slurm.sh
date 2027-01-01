#!/bin/bash
# run_xgb_hc_tuned_width5_slurm.sh — XGB handcrafted+blosum50 TUNED
# nested-CV validation run on the WIDTH-5 spliced h6 table (Phase-2 B3
# of the flank-aggregate-width rebuild).
#
# Champion params: the low-LR polish winner of the width-5 Optuna redo
# (jobs 508422/508423/508424, Dec 30-31 2026; 100 full-space trials,
# tune AUC 0.7738 +/- 0.0051) —
# runs/xgb_optuna_handcrafted_blosum50/best_params_full.json.
# Supersedes the OLD 10-wide champion (lr 0.010746/n 4797, tuning AUC
# 0.7760), whose model dir runs/xgb_optuna_validation_full_hc/ stays
# intact (locked M6) and whose study lives in
# runs/xgb_optuna_handcrafted_blosum50/archive_10wide_20261130/.
#
# Featurization pins mirror the tune campaign exactly: variant
# flank5_rmdup (row set + df_blosum50_flank5_rmdup.csv component) +
# --split h6_pepcut1 fold CSV (the SPLICED table, md5 43358e3b —
# width-5 structural aggregates + 04's width-inferred n_pad/c_pad).
# n_pad/c_pad synthesis: 04_modelling infers flank width from
# full_context (19 -> 5); the tuner (46) carries the same revision.
#
# Protocol: nested 6 outer x 5 inner = 30 models (04 default), XGB
# scale_pos_weight auto per fold, eval_metric logloss, random_state 42.
# Expected run-tag: xgb_handcrafted_blosum50_flat_xgblr0p02n5000.
#
# Sizing: the OLD hc validation (4797 trees) ran ~1 h at 8 cpus (Nov 30
# 18:47 -> 19:47); this run is 5000 trees -> --time=04:00:00 is ~4x
# margin. CPU NODE TOPOLOGY (never request more than 12; see
# run_xgb_6b_tuned_slurm.sh for the job-369497 starvation story).
#
# Results: runs/xgb_optuna_validation_full_hc_width5/models/flat/
#   cv_results_xgb_handcrafted_blosum50_flat_xgblr0p02n5000_<ts>.json
#   (outer_val_predictions included -> pooled DeLong) +
#   <run_tag>_feature_names.json = the NEW contract for the Assarsson
#   session-2 handcrafted table.
#
# Submit (repo root on hub2):
#   bash src/run/run_xgb_hc_tuned_width5_slurm.sh --submit
# Verify the log header within ~1 min (CLI OVERRIDE params + data path
# must show the spliced h6), first OUTER block within ~30 min:
#   tail -n 40 runs/xgb_optuna_validation_full_hc_width5/slurm_<jobid>.out
#SBATCH --job-name=xgb_hc_tuned_w5
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail

OUT="runs/xgb_optuna_validation_full_hc_width5"
VARIANT="flank5_rmdup"   # tune-campaign pin: row set + blosum50 component CSV suffix
SPLIT="data/processed/df_all_with_folds_flank5_rmdup_updated_h6_pepcut1.csv"  # the SPLICED h6 canon
XGB_PARAMS='{"max_depth": 10, "min_child_weight": 1.5890696081524909, "gamma": 0.004121921833051638, "subsample": 0.875934327913553, "colsample_bytree": 0.5570753240732114, "reg_alpha": 0.009536159785763906, "reg_lambda": 0.004528781853795489, "learning_rate": 0.02, "n_estimators": 5000}'

# ── submitter mode ──
if [[ "${1:-}" == "--submit" ]]; then
    shift
    HOURS="4"
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --hours) HOURS="$2"; shift 2 ;;
            *) echo "unknown arg $1" >&2; exit 1 ;;
        esac
    done
    mkdir -p "$OUT/logs/slurm"   # sbatch does not create log dirs
    JOB=$(sbatch --job-name="xgb_hc_tuned_w5" --time="${HOURS}:00:00" \
        --output="$OUT/slurm_%j.out" \
        --error="$OUT/slurm_%j.err" \
        --export=ALL "$0" | awk '{print $4}')
    echo "submitted xgb hc TUNED width-5 nested (job ${JOB}, ${HOURS}h) -> $OUT/models/flat/"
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
export THESIS_SPLIT="$SPLIT"

# Fail fast if the fold CSV is missing
if [ ! -f "$SPLIT" ]; then
    echo "FATAL: split CSV $SPLIT missing" >&2; exit 1
fi

# 04 never mkdir: pre-create the full tree
mkdir -p "$OUT/models/flat" "$OUT/logs" "$OUT/results" "$OUT/plots"

echo "xgb hc TUNED width-5 nested: features=handcrafted_blosum50 pca_mode=flat"
echo "  variant='${VARIANT}' split=${SPLIT}"
echo "  xgb_params=${XGB_PARAMS}"
echo "  out=${OUT}  ($(date))"

python src/pipeline/python/04_modelling.py \
    --model xgb \
    --features handcrafted_blosum50 \
    --split "$SPLIT" \
    --xgb-params "$XGB_PARAMS" \
    --out-root "$OUT"

echo "--- xgb hc tuned width-5 nested done ($(date)) ---"
echo "Results: $OUT/models/flat/cv_results_*.json"
