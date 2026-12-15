#!/bin/bash
#SBATCH --job-name=cnn_lr
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --array=0-3
#SBATCH --output=runs/cnn_sweep/lr/logs/slurm/%A_%a.out
#SBATCH --error=runs/cnn_sweep/lr/logs/slurm/%A_%a.err

# CNN learning-rate sweep, anchored at the 1-layer champion
# cnn_simple_k19 @ c128 (kernel-sweep winner k19, channel-sweep winner
# c128, pooled flat 0.6802). One LR per array task.
# Same data/protocol as the kernel/channel sweeps: emb_esmc300m_win_padtoken
# windows, 30 epochs / patience 5 / per-fold seeds, VARIANT=
# flank5_rmdup_updated_h6_pepcut1 (GO-FORWARD h6 homology-split data).
#
# NOTE (collision safety, mirrors the FFNN round): 05a's run_tag embeds
# model + channels ONLY (e.g. cnn_simple_k19_c128_...), NOT lr. Four
# concurrent tasks sharing one out-root would collide on
# cv_results_<run_tag>_<ts>.json (same tag, same start second) and
# clobber <run_tag>_val<vb>.pt checkpoints. Therefore each task runs with
# its own --out-root "$OUT/lr${LR}": every lr gets a self-contained
# subtree (models/ logs/ plots/, created by 05a) and the lr value lives
# in the SUBDIR name. Read results as:
#   $OUT/lr*/models/cnn/cv_results_*.json
# (exactly one results JSON per lr; lr also recorded in its config).
# lr=1e-3 duplicates the anchor config: bare submit (no DROPOUT/POOL)
# = original champion (nominal ~0.6828 / pooled 0.6802); anchored submit
# (DROPOUT=0.2 POOL=meanmax) = pool-campaign meanmax arm (nominal
# ~0.7210 / pooled ~0.7161) -- reproduction/sanity point either way.
#
# Submit (make the slurm log dir first -- sbatch will not make it for you):
#   OUT="runs/cnn_sweep/lr"; mkdir -p "$OUT/logs/slurm" && sbatch --array=0-3 --output="$OUT/logs/slurm/%A_%a.out" --error="$OUT/logs/slurm/%A_%a.err" --export=RUN="$OUT",MODEL=cnn_simple_k19,CHANNELS=128,CV_MODE=flat,ALL src/run/run_cnn_lr_slurm.sh
# Smoke test (2 epochs, single task):
#   OUT="runs/cnn_sweep/lr"; mkdir -p "$OUT/logs/slurm" && sbatch --array=0 --output="$OUT/logs/slurm/%A_%a.out" --error="$OUT/logs/slurm/%A_%a.err" --export=RUN="$OUT",EPOCHS=2,CV_MODE=flat,ALL src/run/run_cnn_lr_slurm.sh
# Custom lr grid (array size must match count; e.g. 3 lrs -> --array=0-2):
#   OUT="runs/cnn_sweep/lr"; mkdir -p "$OUT/logs/slurm" && sbatch --array=0-2 --output="$OUT/logs/slurm/%A_%a.out" --error="$OUT/logs/slurm/%A_%a.err" --export=RUN="$OUT",LRS="1e-4 1e-3 3e-3",CV_MODE=flat,ALL src/run/run_cnn_lr_slurm.sh
# Anchored submit (carried config -- round-2 final sweep at dp0.2 + meanmax):
#   OUT="runs/cnn_sweep/lr_dp0.2_poolmeanmax"; mkdir -p "$OUT/logs/slurm" && sbatch --array=0-3 --output="$OUT/logs/slurm/%A_%a.out" --error="$OUT/logs/slurm/%A_%a.err" --export=RUN="$OUT",MODEL=cnn_simple_k19,CHANNELS=128,DROPOUT=0.2,POOL=meanmax,CV_MODE=flat,ALL src/run/run_cnn_lr_slurm.sh
#
# Anchors (cascade): winner kernel+channel via MODEL/CHANNELS envs
# (defaults cnn_simple_k19 / 128). Optional DROPOUT/POOL envs carry the
# round-2 verdicts (dropout winner, pool winner); empty = 05a defaults
# (old behavior exactly). Override at submit.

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
OUT="${RUN:-runs/cnn_sweep/lr}"
MODEL="${MODEL:-cnn_simple_k19}"
CHANNELS="${CHANNELS:-128}"
DROPOUT="${DROPOUT:-}"   # optional carried anchor; empty = 05a default 0.0
POOL="${POOL:-}"         # optional carried anchor; empty = 05a default mean

# Optional --dropout/--pool pass-through (carried anchor; mirrors the pool
# sweep's DROPOUT convention and the FFNN batch conditional-args pattern).
# Built ONCE here so the local-fallback and array branches share identical
# logic; empty ANCHOR_ARGS = 05a defaults = old behavior exactly
# (bash >= 4.4 empty-array expansion under set -u, as in the pool sweep).
ANCHOR_ARGS=()
if [ -n "$DROPOUT" ]; then ANCHOR_ARGS+=(--dropout "$DROPOUT"); fi
if [ -n "$POOL" ]; then ANCHOR_ARGS+=(--pool "$POOL"); fi

# Slurm task logs land under OUT/logs/slurm (sbatch does not create it);
# session-C analysis outputs go into OUT/results.
mkdir -p "$OUT/logs/slurm" "$OUT/results"

echo "out=${OUT} model=${MODEL} channels=${CHANNELS} dropout_anchor=${DROPOUT:-none} pool_anchor=${POOL:-none} features=${FEAT} epochs=${EPOCHS} patience=${PATIENCE} seed_mode=${SEED_MODE} variant='${VARIANT}'"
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
# out-root subtree (lr value in the SUBDIR name; 05a's run_tag does NOT
# embed lr -- see NOTE above, that is why we do NOT share OUT).
# shellcheck disable=SC2206
LRS_LIST=(${LRS:-1e-4 3e-4 1e-3 3e-3})

if [ -z "${SLURM_ARRAY_TASK_ID:-}" ]; then
    # Local / non-array fallback: run all sequentially in one proc chain
    for LR in "${LRS_LIST[@]}"; do
        TASK_OUT="$OUT/lr${LR}"
        echo "=== ${MODEL} c=${CHANNELS} lr=${LR} x ${FEAT} (epochs=${EPOCHS} patience=${PATIENCE} seed_mode=${SEED_MODE}) out=${TASK_OUT} ==="
        nvidia-smi --query-gpu=memory.used,memory.free --format=csv || true
        python src/pipeline/python/05a_cnn_modelling.py \
            --model "$MODEL" \
            --features "$FEAT" \
            --channels "$CHANNELS" \
            --lr "$LR" \
            "${ANCHOR_ARGS[@]}" \
            --epochs "$EPOCHS" \
            --patience "$PATIENCE" \
            --seed-mode "$SEED_MODE" \
            --cv-mode "$CV_MODE" \
            --out-root "$TASK_OUT"
        echo "--- ${MODEL} c=${CHANNELS} lr=${LR} done ---"
    done
else
    IDX="${SLURM_ARRAY_TASK_ID}"
    if [ "$IDX" -ge "${#LRS_LIST[@]}" ]; then
        echo "ERROR: SLURM_ARRAY_TASK_ID=$IDX out of range for ${#LRS_LIST[@]} lrs (${LRS_LIST[*]})"
        exit 1
    fi
    LR="${LRS_LIST[$IDX]}"
    TASK_OUT="$OUT/lr${LR}"
    echo "Array task ${IDX}: model=${MODEL} channels=${CHANNELS} lr=${LR} features=${FEAT} epochs=${EPOCHS} patience=${PATIENCE} seed_mode=${SEED_MODE} variant='${VARIANT}' out=${TASK_OUT}"
    nvidia-smi --query-gpu=memory.used,memory.free --format=csv || true
    python src/pipeline/python/05a_cnn_modelling.py \
        --model "$MODEL" \
        --features "$FEAT" \
        --channels "$CHANNELS" \
        --lr "$LR" \
        "${ANCHOR_ARGS[@]}" \
        --epochs "$EPOCHS" \
        --patience "$PATIENCE" \
        --seed-mode "$SEED_MODE" \
        --cv-mode "$CV_MODE" \
        --out-root "$TASK_OUT"
    echo "--- ${MODEL} c=${CHANNELS} lr=${LR} done ---"
    nvidia-smi --query-gpu=memory.used,memory.free --format=csv || true
fi

echo "CNN lr sweep task completed."
