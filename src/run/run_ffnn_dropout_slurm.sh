#!/bin/bash
#SBATCH --job-name=ffnn_dropout
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --array=0-2
#SBATCH --output=runs/ffnn_sweep/dropout/logs/slurm/%A_%a.out
#SBATCH --error=runs/ffnn_sweep/dropout/logs/slurm/%A_%a.err

# FFNN dropout sweep: clone of run_ffnn_lr_slurm.sh. One dropout per array
# task, anchored at the accumulated simple-grid winner: MODEL=ffnn_simple
# (1-layer, depth verdict) and WIDTH=512 (width verdict). LR is an
# OPTIONAL pass-through: unset/empty (default) -> --lr omitted -> 06a
# default (lr 1e-3) applies, preserving the original default-lr behavior
# exactly; set it for carried-anchor grids (new-anchor example below).
# Same data/protocol as the width/lr sweeps: emb_esmc300m_win_padtoken
# windows, flattened (L,D)->(L*D) per row, 30 epochs / patience 5 /
# per-fold seeds, VARIANT=flank5_rmdup_updated_h6_pepcut1 (GO-FORWARD h6
# homology-split data).
#
# 06a's --dropout override mirrors --width: merged into eff params (printed
# in the header, recorded in the results JSON hyperparameters) and passed to
# build_ffnn as dropout_override. run_tag is NOT touched by dropout.
#
# NOTE (collision safety, same as the lr sweep): 06a's run_tag embeds model
# + width ONLY, NOT dropout. Concurrent tasks sharing one out-root would
# collide on cv_results_<run_tag>_<ts>.json (same tag, same start second)
# and clobber <run_tag>_val<vb>.pt checkpoints. Therefore each task runs
# with its own --out-root "$OUT/dp${DP}": every dropout gets a
# self-contained subtree (models/ logs/ plots/, created by 06a) and the
# value lives in the SUBDIR name. Read results as:
# $OUT/dp*/models/ffnn/cv_results_*.json (one JSON per dropout; dropout
# also recorded inside the JSON hyperparameters).
#
# Submit (make the slurm log dir first -- sbatch will not make it for you):
#   OUT="runs/ffnn_sweep/dropout"; mkdir -p "$OUT/logs/slurm" && sbatch --output="$OUT/logs/slurm/%A_%a.out" --error="$OUT/logs/slurm/%A_%a.err" --export=RUN="$OUT",CV_MODE=flat,ALL src/run/run_ffnn_dropout_slurm.sh
# Smoke test (2 epochs, single task):
#   OUT="runs/ffnn_sweep/dropout"; mkdir -p "$OUT/logs/slurm" && sbatch --array=0 --output="$OUT/logs/slurm/%A_%a.out" --error="$OUT/logs/slurm/%A_%a.err" --export=RUN="$OUT",EPOCHS=2,CV_MODE=flat,ALL src/run/run_ffnn_dropout_slurm.sh
# Custom dropout grid (array size must match count; e.g. 2 values -> --array=0-1):
#   OUT="runs/ffnn_sweep/dropout"; mkdir -p "$OUT/logs/slurm" && sbatch --array=0-1 --output="$OUT/logs/slurm/%A_%a.out" --error="$OUT/logs/slurm/%A_%a.err" --export=RUN="$OUT",DROPOUTS="0.0 0.5",CV_MODE=flat,ALL src/run/run_ffnn_dropout_slurm.sh
# New-anchor grid at a carried lr (own campaign dir so the default-lr
# record runs/ffnn_sweep/dropout stays untouched):
#   OUT="runs/ffnn_sweep/dropout_lr1e-4"; mkdir -p "$OUT/logs/slurm" && sbatch --array=0-2 --output="$OUT/logs/slurm/%A_%a.out" --error="$OUT/logs/slurm/%A_%a.err" --export=RUN="$OUT",MODEL=ffnn_simple,WIDTH=512,LR=1e-4,CV_MODE=flat,ALL src/run/run_ffnn_dropout_slurm.sh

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
OUT="${RUN:-runs/ffnn_sweep/dropout}"
MODEL="${MODEL:-ffnn_simple}"
WIDTH="${WIDTH:-512}"
# Optional LR pass-through: empty (default) -> --lr omitted -> 06a default
# (lr 1e-3) applies. MODEL_ARGS is built once here so both branches (local
# fallback + array) use identical logic; call sites expand it with the
# portable set -u safe idiom (no-op when empty on any bash version).
LR="${LR:-}"
MODEL_ARGS=()
if [ -n "$LR" ]; then MODEL_ARGS+=(--lr "$LR"); fi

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

# Parallel array: one dropout per task, one GPU each. Each task writes its
# own out-root subtree (value in the SUBDIR name; 06a's run_tag does NOT
# embed dropout -- see NOTE above, that is why we do NOT share OUT).
# shellcheck disable=SC2206
DROPOUTS_LIST=(${DROPOUTS:-0.0 0.2 0.5})

if [ -z "${SLURM_ARRAY_TASK_ID:-}" ]; then
    # Local / non-array fallback: run all sequentially in one proc chain
    for DP in "${DROPOUTS_LIST[@]}"; do
        SUBOUT="$OUT/dp${DP}"
        echo "=== ${MODEL} w=${WIDTH} dropout=${DP} x ${FEAT} (epochs=${EPOCHS} patience=${PATIENCE} seed_mode=${SEED_MODE}) out=${SUBOUT} ==="
        nvidia-smi --query-gpu=memory.used,memory.free --format=csv || true
        python src/pipeline/python/06a_ffnn_modelling.py \
            --model "$MODEL" \
            --features "$FEAT" \
            --width "$WIDTH" \
            "${MODEL_ARGS[@]+"${MODEL_ARGS[@]}"}" \
            --dropout "$DP" \
            --epochs "$EPOCHS" \
            --patience "$PATIENCE" \
            --seed-mode "$SEED_MODE" \
            --cv-mode "$CV_MODE" \
            --out-root "$SUBOUT"
        echo "--- ${MODEL} w=${WIDTH} dropout=${DP} done ---"
    done
else
    IDX="${SLURM_ARRAY_TASK_ID}"
    if [ "$IDX" -ge "${#DROPOUTS_LIST[@]}" ]; then
        echo "ERROR: SLURM_ARRAY_TASK_ID=$IDX out of range for ${#DROPOUTS_LIST[@]} dropouts (${DROPOUTS_LIST[*]})"
        exit 1
    fi
    DP="${DROPOUTS_LIST[$IDX]}"
    SUBOUT="$OUT/dp${DP}"
    echo "Array task ${IDX}: model=${MODEL} width=${WIDTH} dropout=${DP} features=${FEAT} epochs=${EPOCHS} patience=${PATIENCE} seed_mode=${SEED_MODE} variant='${VARIANT}' out=${SUBOUT}"
    nvidia-smi --query-gpu=memory.used,memory.free --format=csv || true
    python src/pipeline/python/06a_ffnn_modelling.py \
        --model "$MODEL" \
        --features "$FEAT" \
        --width "$WIDTH" \
        "${MODEL_ARGS[@]+"${MODEL_ARGS[@]}"}" \
        --dropout "$DP" \
        --epochs "$EPOCHS" \
        --patience "$PATIENCE" \
        --seed-mode "$SEED_MODE" \
        --cv-mode "$CV_MODE" \
        --out-root "$SUBOUT"
    echo "--- ${MODEL} w=${WIDTH} dropout=${DP} done ---"
    nvidia-smi --query-gpu=memory.used,memory.free --format=csv || true
fi

echo "FFNN dropout sweep task completed."
