#!/bin/bash
# run_6b_refit_dump_slurm.sh — rerun the 6B FFNN/CNN optuna REFITs with the
# patched tuners (2026-12-10) that dump refit_predictions.json.
#
# Why: run_refit (06e/05e) computed per-seed outer probs and discarded them
# — nested_summary.json has only AUCs, so the tuned-vs-untuned paired
# pooled DeLong (55 analysis, figure 2) has nothing to test. The patch dumps
# the 3-seed-AVERAGED outer predictions per bucket (predict_with_averaging
# convention) next to nested_summary.json.
#
# What is rerun: --refit reads the EXISTING winner studies
# (runs/<arm>/study.db, per-outer best_params_outer<k>_tuned.json era) — NO
# new tuning, no trials. Env replicates the original Dec-7 refit exactly
# (THESIS_VARIANT=flank5_rmdup_updated_h6_pepcut1, --refit --features
# emb_esmc6b_win_padtoken, GPU) -> same seeds, AUCs should reproduce within
# GPU nondeterminism (~1e-3); the ensemble pooled AUC is cross-checked
# against the Dec nested_summary values by the 55 script.
#
# Safety: --refit rewrites nested_summary.json / winner_stability.csv /
# best_params.json — the worker backs them up first (timestamped copies in
# the arm dir) so the Dec-7 originals stay in the audit trail.
#
# Sizing: original refit took 58 min (job 343865_0, 8 cpus 32G) -> 6h limit
# is ~6x padding.
#
# Submit (repo root on hub1):
#   bash src/run/run_6b_refit_dump_slurm.sh --submit            # ffnn + cnn
#   bash src/run/run_6b_refit_dump_slurm.sh --submit --model ffnn
# Monitor: squeue -u $USER -h -o '%.10i %.14j %.2t %.10M %R' | grep refitdump
#SBATCH --job-name=refitdump
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail

VARIANT="flank5_rmdup_updated_h6_pepcut1"
FEATURES="emb_esmc6b_win_padtoken"

# ── submitter mode ──
if [[ "${1:-}" == "--submit" ]]; then
    shift
    MODELS="both"
    HOURS="6"
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --model) MODELS="$2"; shift 2 ;;
            --hours) HOURS="$2"; shift 2 ;;
            *) echo "unknown arg $1" >&2; exit 1 ;;
        esac
    done
    for M in ffnn cnn; do
        if [[ "$MODELS" != "both" && "$MODELS" != "$M" ]]; then continue; fi
        ARM="runs/${M}_optuna_${FEATURES}"
        mkdir -p "$ARM/logs/slurm"
        JOB=$(sbatch --job-name="${M}6b_refitdump" --time="${HOURS}:00:00" \
            --output="$ARM/logs/slurm/refitdump_%j.out" \
            --error="$ARM/logs/slurm/refitdump_%j.err" \
            --export=ALL,MODEL="$M",VARIANT="$VARIANT",FEATURES="$FEATURES" \
            "$0" | awk '{print $4}')
        echo "submitted ${M} refit dump (job ${JOB}, ${HOURS}h) -> $ARM/refit_predictions.json"
    done
    exit 0
fi

# ── worker mode (under SLURM) ──
: "${MODEL:?MODEL env missing (ffnn|cnn)}"
: "${FEATURES:?FEATURES env missing}"
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"

if [ -f "env_esmc_server/bin/activate" ]; then
    source env_esmc_server/bin/activate
    echo "Activated env_esmc_server"
else
    echo "ERROR: No venv at env_esmc_server/bin/activate"
    exit 1
fi

python -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print('torch', torch.__version__, 'cuda ok')"
nvidia-smi || true  # NVML noise tolerated

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export THESIS_VARIANT="$VARIANT"

ARM="runs/${MODEL}_optuna_${FEATURES}"
if [ "$MODEL" = "ffnn" ]; then
    TUNER="src/pipeline/python/06e_ffnn_optuna_tune.py"
elif [ "$MODEL" = "cnn" ]; then
    TUNER="src/pipeline/python/05e_cnn_optuna_tune.py"
else
    echo "ERROR: MODEL must be ffnn|cnn" >&2; exit 1
fi
if [ ! -f "$ARM/study.db" ]; then
    echo "FATAL: $ARM/study.db missing — refit needs the winner studies" >&2; exit 1
fi

# Backup the Dec-7 refit outputs before --refit rewrites them
TS=$(date +%Y%m%d_%H%M%S)
for F in nested_summary.json winner_stability.csv best_params.json; do
    if [ -f "$ARM/$F" ]; then
        cp "$ARM/$F" "$ARM/${F}.pre_refitdump_${TS}"
        echo "  backup: $ARM/${F}.pre_refitdump_${TS}"
    fi
done

echo "${MODEL} refit dump: variant='${VARIANT}' features=${FEATURES} arm=${ARM} tuner=${TUNER}  ($(date))"
python "$TUNER" --refit --features "$FEATURES"
echo "--- ${MODEL} refit dump done ($(date)) ---"
echo "New artifact: $ARM/refit_predictions.json (3-seed-averaged outer preds)"
