#!/bin/bash
#SBATCH --job-name=ffnn_lr
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --array=0-3
#SBATCH --output=runs/ffnn_sweep/lr/logs/slurm/%A_%a.out
#SBATCH --error=runs/ffnn_sweep/lr/logs/slurm/%A_%a.err

# FFNN learning-rate sweep: clone of run_ffnn_width_slurm.sh. One LR per
# array task, anchored at the width-sweep winner (WIDTH env, default 512)
# and the depth-winner model (MODEL env, default ffnn_simple 1-layer).
# Same data/protocol as the width sweep: emb_esmc300m_win_padtoken windows,
# flattened (L,D)->(L*D) per row, 30 epochs / patience 5 / per-fold seeds,
# VARIANT=flank5_rmdup_updated_h6_pepcut1 (GO-FORWARD h6 homology-split data).
#
# NOTE (collision safety, verified 2026-12-07): 06a's run_tag embeds model +
# width ONLY (run_tag = f"{args.model}_w{args.width}_{args.features}_ffnn"),
# NOT lr. Four concurrent tasks sharing one out-root would collide on
# cv_results_<run_tag>_<ts>.json (same tag, same start second) and clobber
# <run_tag>_val<vb>.pt checkpoints. Therefore each task runs with its own
# --out-root "$OUT/lr${LR}": every lr gets a self-contained subtree
# (models/ logs/ plots/, created by 06a) and the lr value lives in the
# SUBDIR name. Read results as: $OUT/lr*/models/ffnn/cv_results_*.json
# (exactly one results JSON per lr; lr also recorded in its params).
#
# Submit (make the slurm log dir first -- sbatch will not make it for you):
#   OUT="runs/ffnn_sweep/lr"; mkdir -p "$OUT/logs/slurm" && sbatch --output="$OUT/logs/slurm/%A_%a.out" --error="$OUT/logs/slurm/%A_%a.err" --export=RUN="$OUT",CV_MODE=flat,ALL src/run/run_ffnn_lr_slurm.sh
# Smoke test (2 epochs, single task):
#   OUT="runs/ffnn_sweep/lr"; mkdir -p "$OUT/logs/slurm" && sbatch --array=0 --output="$OUT/logs/slurm/%A_%a.out" --error="$OUT/logs/slurm/%A_%a.err" --export=RUN="$OUT",EPOCHS=2,CV_MODE=flat,ALL src/run/run_ffnn_lr_slurm.sh
# Custom lr grid (array size must match count; e.g. 3 lrs -> --array=0-2):
#   OUT="runs/ffnn_sweep/lr"; mkdir -p "$OUT/logs/slurm" && sbatch --array=0-2 --output="$OUT/logs/slurm/%A_%a.out" --error="$OUT/logs/slurm/%A_%a.err" --export=RUN="$OUT",LRS="1e-4 1e-3 3e-3",CV_MODE=flat,ALL src/run/run_ffnn_lr_slurm.sh
#
# Anchors (cascade): winner width via WIDTH env (default 512); winner
# depth-model via MODEL env (default ffnn_simple). Override at submit.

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
OUT="${RUN:-runs/ffnn_sweep/lr}"
MODEL="${MODEL:-ffnn_simple}"
WIDTH="${WIDTH:-512}"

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

# Parallel array: one LR per task, one GPU each. Each task writes its own
# out-root subtree (lr value in the SUBDIR name; 06a's run_tag does NOT
# embed lr -- see NOTE above, that is why we do NOT share OUT).
# shellcheck disable=SC2206
LRS_LIST=(${LRS:-1e-4 3e-4 1e-3 3e-3})

if [ -z "${SLURM_ARRAY_TASK_ID:-}" ]; then
    # Local / non-array fallback: run all sequentially in one proc chain
    for LR in "${LRS_LIST[@]}"; do
        TASK_OUT="$OUT/lr${LR}"
        echo "=== ${MODEL} w=${WIDTH} lr=${LR} x ${FEAT} (epochs=${EPOCHS} patience=${PATIENCE} seed_mode=${SEED_MODE}) out=${TASK_OUT} ==="
        nvidia-smi --query-gpu=memory.used,memory.free --format=csv || true
        python src/pipeline/python/06a_ffnn_modelling.py \
            --model "$MODEL" \
            --features "$FEAT" \
            --width "$WIDTH" \
            --lr "$LR" \
            --epochs "$EPOCHS" \
            --patience "$PATIENCE" \
            --seed-mode "$SEED_MODE" \
            --cv-mode "$CV_MODE" \
            --out-root "$TASK_OUT"
        echo "--- ${MODEL} w=${WIDTH} lr=${LR} done ---"
    done
else
    IDX="${SLURM_ARRAY_TASK_ID}"
    if [ "$IDX" -ge "${#LRS_LIST[@]}" ]; then
        echo "ERROR: SLURM_ARRAY_TASK_ID=$IDX out of range for ${#LRS_LIST[@]} lrs (${LRS_LIST[*]})"
        exit 1
    fi
    LR="${LRS_LIST[$IDX]}"
    TASK_OUT="$OUT/lr${LR}"
    echo "Array task ${IDX}: model=${MODEL} width=${WIDTH} lr=${LR} features=${FEAT} epochs=${EPOCHS} patience=${PATIENCE} seed_mode=${SEED_MODE} variant='${VARIANT}' out=${TASK_OUT}"
    nvidia-smi --query-gpu=memory.used,memory.free --format=csv || true
    python src/pipeline/python/06a_ffnn_modelling.py \
        --model "$MODEL" \
        --features "$FEAT" \
        --width "$WIDTH" \
        --lr "$LR" \
        --epochs "$EPOCHS" \
        --patience "$PATIENCE" \
        --seed-mode "$SEED_MODE" \
        --cv-mode "$CV_MODE" \
        --out-root "$TASK_OUT"
    echo "--- ${MODEL} w=${WIDTH} lr=${LR} done ---"
    nvidia-smi --query-gpu=memory.used,memory.free --format=csv || true
fi

echo "FFNN lr sweep task completed."
