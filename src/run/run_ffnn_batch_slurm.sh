#!/bin/bash
#SBATCH --job-name=ffnn_batch
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --array=0-2
#SBATCH --output=runs/ffnn_sweep/batch_size/logs/slurm/%A_%a.out
#SBATCH --error=runs/ffnn_sweep/batch_size/logs/slurm/%A_%a.err

# FFNN batch-size sweep: clone of run_ffnn_dropout_slurm.sh. One batch size
# per array task, anchored at the accumulated simple-grid winner config:
# MODEL=ffnn_simple (1-layer, depth verdict) and WIDTH=512 (width verdict).
# LR/DROPOUT are OPTIONAL pass-throughs: unset/empty (default) -> --lr and
# --dropout flags are omitted and 06a defaults apply (lr 1e-3, registry
# dropout 0.0), preserving the original default-anchor behavior exactly;
# set them to sweep at a carried anchor config (new-anchor example below).
# Same data/protocol as the width/lr/dropout sweeps: emb_esmc300m_win_padtoken
# windows, flattened (L,D)->(L*D) per row, 30 epochs / patience 5 /
# per-fold seeds, VARIANT=flank5_rmdup_updated_h6_pepcut1 (GO-FORWARD h6
# homology-split data).
#
# NOTE (collision safety, same as the lr/dropout sweeps): 06a's run_tag
# embeds model + width ONLY, NOT batch size. Concurrent tasks sharing one
# out-root would collide on cv_results_<run_tag>_<ts>.json (same tag, same
# start second) and clobber <run_tag>_val<vb>.pt checkpoints. Therefore each
# task runs with its own --out-root "$OUT/bs${BS}": every batch size gets a
# self-contained subtree (models/ logs/ plots/, created by 06a) and the
# value lives in the SUBDIR name. Read results as:
# $OUT/bs*/models/ffnn/cv_results_*.json (one JSON per bs; batch_size also
# recorded inside the JSON config).
#
# Submit (make the slurm log dir first -- sbatch will not make it for you):
#   OUT="runs/ffnn_sweep/batch_size"; mkdir -p "$OUT/logs/slurm" && sbatch --array=0-2 --output="$OUT/logs/slurm/%A_%a.out" --error="$OUT/logs/slurm/%A_%a.err" --export=RUN="$OUT",CV_MODE=flat,ALL src/run/run_ffnn_batch_slurm.sh
# Smoke test (2 epochs, single task):
#   OUT="runs/ffnn_sweep/batch_size"; mkdir -p "$OUT/logs/slurm" && sbatch --array=0 --output="$OUT/logs/slurm/%A_%a.out" --error="$OUT/logs/slurm/%A_%a.err" --export=RUN="$OUT",EPOCHS=2,CV_MODE=flat,ALL src/run/run_ffnn_batch_slurm.sh
# Custom bs grid (array size must match count; e.g. 2 values -> --array=0-1):
#   OUT="runs/ffnn_sweep/batch_size"; mkdir -p "$OUT/logs/slurm" && sbatch --array=0-1 --output="$OUT/logs/slurm/%A_%a.out" --error="$OUT/logs/slurm/%A_%a.err" --export=RUN="$OUT",BATCHES="64 512",CV_MODE=flat,ALL src/run/run_ffnn_batch_slurm.sh
# New-anchor re-run (carried lr/dropout verdicts; own campaign dir so the
# old-anchor record runs/ffnn_sweep/batch_size stays untouched):
#   OUT="runs/ffnn_sweep/batch_size_lr1e-4_dp0.5"; mkdir -p "$OUT/logs/slurm" && sbatch --array=0-2 --output="$OUT/logs/slurm/%A_%a.out" --error="$OUT/logs/slurm/%A_%a.err" --export=RUN="$OUT",LR=1e-4,DROPOUT=0.5,CV_MODE=flat,ALL src/run/run_ffnn_batch_slurm.sh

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
# NVML driver/library mismatch noise is tolerated (cluster mid-driver-upgrade
# 2026-12): keep the sweep alive when nvidia-smi fails but CUDA works.
nvidia-smi || true  # memory baseline in log for right-sizing --mem later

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
OUT="${RUN:-runs/ffnn_sweep/batch_size}"
MODEL="${MODEL:-ffnn_simple}"
WIDTH="${WIDTH:-512}"
# Optional LR/DROPOUT pass-throughs: empty (default) -> flags omitted ->
# 06a defaults apply (lr 1e-3, registry dropout 0.0). MODEL_ARGS is built
# once here so both branches (local fallback + array) use identical logic;
# the call sites expand it with the portable set -u safe idiom (no-op when
# empty on any bash version).
LR="${LR:-}"
DROPOUT="${DROPOUT:-}"
MODEL_ARGS=()
if [ -n "$LR" ]; then MODEL_ARGS+=(--lr "$LR"); fi
if [ -n "$DROPOUT" ]; then MODEL_ARGS+=(--dropout "$DROPOUT"); fi

# Slurm task logs land under OUT/logs/slurm (sbatch does not create it);
# session-D analysis outputs go into OUT/results.
mkdir -p "$OUT/logs/slurm" "$OUT/results"

echo "out=${OUT} model=${MODEL} width=${WIDTH} features=${FEAT} epochs=${EPOCHS} patience=${PATIENCE} seed_mode=${SEED_MODE} variant='${VARIANT}'"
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

# Parallel array: one batch size per task, one GPU each. Each task writes
# its own out-root subtree (value in the SUBDIR name; 06a's run_tag does NOT
# embed bs -- see NOTE above, that is why we do NOT share OUT).
# shellcheck disable=SC2206
BATCHES_LIST=(${BATCHES:-64 256 512})

if [ -z "${SLURM_ARRAY_TASK_ID:-}" ]; then
    # Local / non-array fallback: run all sequentially in one proc chain
    for BS in "${BATCHES_LIST[@]}"; do
        SUBOUT="$OUT/bs${BS}"
        echo "=== ${MODEL} w=${WIDTH} bs=${BS} x ${FEAT} (epochs=${EPOCHS} patience=${PATIENCE} seed_mode=${SEED_MODE}) out=${SUBOUT} ==="
        nvidia-smi --query-gpu=memory.used,memory.free --format=csv || true
        python src/pipeline/python/06a_ffnn_modelling.py \
            --model "$MODEL" \
            --features "$FEAT" \
            --width "$WIDTH" \
            "${MODEL_ARGS[@]+"${MODEL_ARGS[@]}"}" \
            --batch-size "$BS" \
            --epochs "$EPOCHS" \
            --patience "$PATIENCE" \
            --seed-mode "$SEED_MODE" \
            --cv-mode "$CV_MODE" \
            --out-root "$SUBOUT"
        echo "--- ${MODEL} w=${WIDTH} bs=${BS} done ---"
    done
else
    IDX="${SLURM_ARRAY_TASK_ID}"
    if [ "$IDX" -ge "${#BATCHES_LIST[@]}" ]; then
        echo "ERROR: SLURM_ARRAY_TASK_ID=$IDX out of range for ${#BATCHES_LIST[@]} batch sizes (${BATCHES_LIST[*]})"
        exit 1
    fi
    BS="${BATCHES_LIST[$IDX]}"
    SUBOUT="$OUT/bs${BS}"
    echo "Array task ${IDX}: model=${MODEL} width=${WIDTH} bs=${BS} features=${FEAT} epochs=${EPOCHS} patience=${PATIENCE} seed_mode=${SEED_MODE} variant='${VARIANT}' out=${SUBOUT}"
    nvidia-smi --query-gpu=memory.used,memory.free --format=csv || true
    python src/pipeline/python/06a_ffnn_modelling.py \
        --model "$MODEL" \
        --features "$FEAT" \
        --width "$WIDTH" \
        "${MODEL_ARGS[@]+"${MODEL_ARGS[@]}"}" \
        --batch-size "$BS" \
        --epochs "$EPOCHS" \
        --patience "$PATIENCE" \
        --seed-mode "$SEED_MODE" \
        --cv-mode "$CV_MODE" \
        --out-root "$SUBOUT"
    echo "--- ${MODEL} w=${WIDTH} bs=${BS} done ---"
    nvidia-smi --query-gpu=memory.used,memory.free --format=csv || true
fi

echo "FFNN batch-size sweep task completed."
