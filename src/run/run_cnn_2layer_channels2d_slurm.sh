#!/bin/bash
#SBATCH --job-name=cnn_2dchan
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --array=0-15
#SBATCH --output=runs/cnn_sweep/layer2_channels/logs/slurm/%A_%a.out
#SBATCH --error=runs/cnn_sweep/layer2_channels/logs/slurm/%A_%a.err

# 2D per-layer channel grid at the winning 2-layer kernel pair
# (k1=19, k2=13, from the runs/cnn_sweep/layer2_k2 sweep): (c1, c2) in
# {8, 16, 32, 64}^2 = 16 combos, one pair per array task. The diagonal
# (c1=c2) covers the same-size case, so this single campaign replaces any
# separate same-size sweep; 32x32 duplicates the kernel-sweep point under
# the same protocol (folder stays self-contained).
#
# Per-layer widths go through 05a --channels "C1xC2" (registry key fixed
# to cnn_2layer_k19_k13 via MODEL). run_tag embeds _cC1xC2 so all 16
# tasks write unique .pt / cv_results / logs / plots files -- no
# per-task subdir needed (the pair IS in the tag).
#
# Grid discipline: one parameter family at a time -- k1=19, k2=13 fixed.
# Unified protocol: 30 epochs / patience 5 / per-fold seeds.
#
# Submit (make the slurm log dir first -- sbatch will not make it for you):
#   OUT="runs/cnn_sweep/layer2_channels"; mkdir -p "$OUT/logs/slurm" && sbatch --array=0-15 --output="$OUT/logs/slurm/%A_%a.out" --error="$OUT/logs/slurm/%A_%a.err" --export=RUN="$OUT",CV_MODE=flat,ALL src/run/run_cnn_2layer_channels2d_slurm.sh
# Custom pair subset (array size must match count; e.g. 3 pairs -> --array=0-2):
#   OUT="runs/cnn_sweep/layer2_channels"; mkdir -p "$OUT/logs/slurm" && sbatch --array=0-2 --output="$OUT/logs/slurm/%A_%a.out" --error="$OUT/logs/slurm/%A_%a.err" --export=RUN="$OUT",PAIRS="8x8 16x32 32x64",ALL src/run/run_cnn_2layer_channels2d_slurm.sh
# Smoke test (2 epochs, single task):
#   OUT="runs/cnn_sweep/layer2_channels_smoke"; mkdir -p "$OUT/logs/slurm" && sbatch --array=0 --output="$OUT/logs/slurm/%A_%a.out" --error="$OUT/logs/slurm/%A_%a.err" --export=RUN="$OUT",EPOCHS=2,ALL src/run/run_cnn_2layer_channels2d_slurm.sh

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/../..}"

if [ -f "env_esmc_server/bin/activate" ]; then
    source env_esmc_server/bin/activate
    echo "Activated env_esmc_server"
else
    echo "ERROR: No venv at env_esmc_server/bin/activate"
    exit 1
fi

# Hard fail without GPU (login node has no CUDA; GPU node must)
python -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print('torch', torch.__version__, 'cuda ok')"
nvidia-smi || true  # memory baseline; non-fatal (NVML breaks mid driver-upgrade)

mkdir -p logs
export PYTHONUNBUFFERED=1
# Reduce CUDA fragmentation across sequential runs; each python proc frees on exit
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

EPOCHS="${EPOCHS:-30}"
PATIENCE="${PATIENCE:-5}"
SEED_MODE="${SEED_MODE:-perfold}"
CV_MODE="${CV_MODE:-nested}"
VARIANT="${VARIANT:-flank5_rmdup_updated_h6_pepcut1}"
FEAT="${FEAT:-emb_esmc300m_win_padtoken}"
OUT="${RUN:-runs/cnn_sweep/layer2_channels}"
MODEL="${MODEL:-cnn_2layer_k19_k13}"

mkdir -p "$OUT/models" "$OUT/logs/slurm" "$OUT/plots" "$OUT/results"

echo "out=${OUT} model=${MODEL} features=${FEAT} epochs=${EPOCHS} patience=${PATIENCE} seed_mode=${SEED_MODE} variant='${VARIANT}'"
if [ -n "$VARIANT" ]; then
    export THESIS_VARIANT="$VARIANT"
fi
# Log resolved data paths (variant redirect visible here)
python -c "
import sys; sys.path.insert(0,'src/pipeline/python')
from config import get_feature_set_config, get_feature_component, get_embedding_source
feat = get_feature_set_config('$FEAT')
emb = [c for c in feat['components'] if get_feature_component(c)['type'] == 'embedding_windows'][0]
src = get_embedding_source(get_feature_component(emb)['embedding_key'])
print('h5   :', src['prepared_path'])
"

# Parallel array: one (c1, c2) pair per task, one GPU each. Safe to share OUT:
# run_tag embeds _cC1xC2 so .pt / cv_results / logs / plots split per pair,
# no overwrite.
# shellcheck disable=SC2206
PAIRS_LIST=(${PAIRS:-8x8 8x16 8x32 8x64 16x8 16x16 16x32 16x64 32x8 32x16 32x32 32x64 64x8 64x16 64x32 64x64})

if [ -z "${SLURM_ARRAY_TASK_ID:-}" ]; then
    # Local / non-array fallback: run all sequentially in one proc chain
    for PAIR in "${PAIRS_LIST[@]}"; do
        echo "=== ${MODEL} C=${PAIR} x ${FEAT} (epochs=${EPOCHS} patience=${PATIENCE} seed_mode=${SEED_MODE}) ==="
        nvidia-smi --query-gpu=memory.used,memory.free --format=csv || true
        python src/pipeline/python/05a_cnn_modelling.py \
            --model "$MODEL" \
            --features "$FEAT" \
            --channels "$PAIR" \
            --epochs "$EPOCHS" \
            --patience "$PATIENCE" \
            --seed-mode "$SEED_MODE" \
            --cv-mode "$CV_MODE" \
            --out-root "$OUT"
        echo "--- ${MODEL} C=${PAIR} done ---"
    done
else
    IDX="${SLURM_ARRAY_TASK_ID}"
    if [ "$IDX" -ge "${#PAIRS_LIST[@]}" ]; then
        echo "ERROR: SLURM_ARRAY_TASK_ID=$IDX out of range for ${#PAIRS_LIST[@]} pairs (${PAIRS_LIST[*]})"
        exit 1
    fi
    PAIR="${PAIRS_LIST[$IDX]}"
    echo "Array task ${IDX}: model=${MODEL} pair=${PAIR} features=${FEAT} epochs=${EPOCHS} patience=${PATIENCE} seed_mode=${SEED_MODE} variant='${VARIANT}' out=${OUT}"
    nvidia-smi --query-gpu=memory.used,memory.free --format=csv || true
    python src/pipeline/python/05a_cnn_modelling.py \
        --model "$MODEL" \
        --features "$FEAT" \
        --channels "$PAIR" \
        --epochs "$EPOCHS" \
        --patience "$PATIENCE" \
        --seed-mode "$SEED_MODE" \
        --cv-mode "$CV_MODE" \
        --out-root "$OUT"
    echo "--- ${MODEL} C=${PAIR} done ---"
    nvidia-smi --query-gpu=memory.used,memory.free --format=csv || true
fi

echo "CNN 2D per-layer channel grid task completed."
