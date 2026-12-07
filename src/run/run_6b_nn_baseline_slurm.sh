#!/bin/bash
# run_6b_nn_baseline_slurm.sh — DEFAULT (untuned) FFNN + CNN nested-CV
# baselines on ESM-C 6B RAW windows, canon h6_pepcut1 folds.
#
# NN arms are raw-only BY DESIGN (Oliver, 2026-12-07): the FFNN/CNN
# purpose is to interpolate the raw embeddings; dimselect exists because
# XGBoost struggles on the raw width. in_dim = 19 x 2560 = 48,640.
# 06a/05a read labels+folds from the prepared H5 (never the CSV), so the
# h6-fold H5 must exist first (rewrite_h5_folds.py, see below).
#
# Prerequisite (once, repo root):
#   python src/pipeline/python/rewrite_h5_folds.py \
#     --src esmc6b_win_padtoken_prepared_flank5_rmdup.h5 \
#     --folds-csv data/processed/df_all_with_folds_flank5_rmdup_updated_h6_pepcut1.csv
# -> data/processed/embeddings_prepared/
#    esmc6b_win_padtoken_prepared_flank5_rmdup_updated_h6_pepcut1.h5
#
# Submit (repo root on the server):
#   bash src/run/run_6b_nn_baseline_slurm.sh --submit                # both
#   bash src/run/run_6b_nn_baseline_slurm.sh --submit --model ffnn --hours 36
#   bash src/run/run_6b_nn_baseline_slurm.sh --submit --model cnn  --hours 48
# Options: --model ffnn|cnn|both (default both)  --hours H (both)
#          --ffnn-hours H  --cnn-hours H   (defaults 36 / 48 — resize from
#          the first fold-log rate x 1.5, never feature-count extrapolation)
# Monitor: squeue -u $USER -n ffnn6b_base -n cnn6b_base
#
# Results: runs/<model>_6b_h6pepcut1_nested/models/<model>/cv_results_*.json
# (nested CV, DeLong-compatible: outer_val_predictions included).
#SBATCH --job-name=nn6b_base
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=36:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail

REPO=/home/projects/thesis_s204692_s204581/thesis2026
VARIANT="flank5_rmdup_updated_h6_pepcut1"
H5=data/processed/embeddings_prepared/esmc6b_win_padtoken_prepared_${VARIANT}.h5

# ── submitter mode ──
if [[ "${1:-}" == "--submit" ]]; then
    shift
    MODEL="both"
    FFNN_HOURS="36"
    CNN_HOURS="48"
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --model)      MODEL="$2"; shift 2 ;;
            --hours)      FFNN_HOURS="$2"; CNN_HOURS="$2"; shift 2 ;;
            --ffnn-hours) FFNN_HOURS="$2"; shift 2 ;;
            --cnn-hours)  CNN_HOURS="$2"; shift 2 ;;
            *) echo "unknown arg $1" >&2; exit 1 ;;
        esac
    done
    if [[ ! -f "$H5" ]]; then
        echo "FATAL: $H5 missing — run rewrite_h5_folds.py first (header)" >&2
        exit 1
    fi
    for m in ffnn cnn; do
        if [[ "$MODEL" != "both" && "$MODEL" != "$m" ]]; then continue; fi
        H="$FFNN_HOURS"
        [[ "$m" == "cnn" ]] && H="$CNN_HOURS"
        OUT="runs/${m}_6b_h6pepcut1_nested"
        # 06a/05a never mkdir: full tree must pre-exist
        mkdir -p "$OUT/logs/slurm" "$OUT/logs/$m" "$OUT/models/$m" "$OUT/plots"
        JOB=$(sbatch --job-name="${m}6b_base" --time="${H}:00:00" \
            --output="$OUT/logs/slurm/${m}_6b_%j.out" \
            --error="$OUT/logs/slurm/${m}_6b_%j.err" \
            --export=ALL,MODEL="$m" "$0" | awk '{print $4}')
        echo "submitted ${m} default baseline (job $JOB, ${H}h) -> $OUT"
    done
    exit 0
fi

# ── worker mode (under SLURM) ──
: "${MODEL:?MODEL env missing}"   # ffnn | cnn
cd "$REPO"
if [ -f "env_esmc_server/bin/activate" ]; then
    . env_esmc_server/bin/activate
else
    echo "ERROR: no venv at env_esmc_server/bin/activate"; exit 1
fi
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export THESIS_VARIANT="$VARIANT"

python -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print('torch', torch.__version__, 'cuda ok')"

echo "${MODEL} 6B default baseline: model=${MODEL}_simple variant=${VARIANT}"
echo "  h5=${H5}  ($(date))"
if [[ "$MODEL" == "ffnn" ]]; then
    python src/pipeline/python/06a_ffnn_modelling.py \
        --model ffnn_simple --features emb_esmc6b_win_padtoken \
        --out-root runs/ffnn_6b_h6pepcut1_nested
elif [[ "$MODEL" == "cnn" ]]; then
    python src/pipeline/python/05a_cnn_modelling.py \
        --model cnn_simple --features emb_esmc6b_win_padtoken \
        --out-root runs/cnn_6b_h6pepcut1_nested
else
    echo "ERROR: MODEL must be ffnn|cnn" >&2; exit 1
fi
echo "DONE $(date)"
