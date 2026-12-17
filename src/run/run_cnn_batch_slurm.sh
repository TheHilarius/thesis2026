#!/bin/bash
#SBATCH --job-name=cnn_batch
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --array=0-2
#SBATCH --output=runs/cnn_sweep/batch_dp0.2_meanmax_lr3e-4/logs/slurm/%A_%a.out
#SBATCH --error=runs/cnn_sweep/batch_dp0.2_meanmax_lr3e-4/logs/slurm/%A_%a.err

# CNN batch-size sweep, anchored at the locked round-2 config
# cnn_simple_k19 @ c128, dp0.2, pool=meanmax, lr3e-4 (lr-campaign 3e-4
# arm: pooled 0.7209 / nominal ~0.7225). One batch size per array task:
# 64 / 256 / 512 (05a default 256).
# Same data/protocol as the round-2 sweeps: emb_esmc300m_win_padtoken
# windows, 30 epochs / patience 5 / per-fold seeds, VARIANT=
# flank5_rmdup_updated_h6_pepcut1 (GO-FORWARD h6 homology-split data).
#
# NOTE (collision safety, mirrors the round-2 sweeps): 05a's run_tag
# embeds model + channels ONLY, NOT batch size. Concurrent tasks sharing
# one out-root would collide on cv_results_<run_tag>_<ts>.json (same tag,
# same start second) and clobber <run_tag>_val<vb>.pt checkpoints.
# Therefore each task runs with its own --out-root "$OUT/bs${BS}": every
# batch size gets a self-contained subtree (models/ logs/ plots/, created
# by 05a) and the bs value lives in the SUBDIR name. Read results as:
#   $OUT/bs*/models/cnn/cv_results_*.json
# (exactly one results JSON per bs; batch_size + the anchor overrides are
# recorded in its config).
#
# bs=256 duplicates the anchor config (lr-campaign 3e-4 arm: pooled
# 0.7209 / nominal ~0.7225) -- intended reproduction/sanity point.
#
# Submit (make the slurm log dir first -- sbatch will not make it for you):
#   OUT="runs/cnn_sweep/batch_dp0.2_meanmax_lr3e-4"; mkdir -p "$OUT/logs/slurm" && sbatch --array=0-2 --output="$OUT/logs/slurm/%A_%a.out" --error="$OUT/logs/slurm/%A_%a.err" --export=RUN="$OUT",MODEL=cnn_simple_k19,CHANNELS=128,DROPOUT=0.2,POOL=meanmax,LR=3e-4,CV_MODE=flat,ALL src/run/run_cnn_batch_slurm.sh
# Smoke test (2 epochs, single task):
#   OUT="runs/cnn_sweep/batch_dp0.2_meanmax_lr3e-4"; mkdir -p "$OUT/logs/slurm" && sbatch --array=0 --output="$OUT/logs/slurm/%A_%a.out" --error="$OUT/logs/slurm/%A_%a.err" --export=RUN="$OUT",EPOCHS=2,CV_MODE=flat,ALL src/run/run_cnn_batch_slurm.sh
# Custom bs grid (array size must match count; e.g. 2 sizes -> --array=0-1):
#   OUT="runs/cnn_sweep/batch_dp0.2_meanmax_lr3e-4"; mkdir -p "$OUT/logs/slurm" && sbatch --array=0-1 --output="$OUT/logs/slurm/%A_%a.out" --error="$OUT/logs/slurm/%A_%a.err" --export=RUN="$OUT",BATCHES="64 512",CV_MODE=flat,ALL src/run/run_cnn_batch_slurm.sh
#
# Anchors (cascade): winner kernel+channel via MODEL/CHANNELS envs
# (defaults cnn_simple_k19 / 128). Optional DROPOUT/POOL/LR envs carry
# the round-2 verdicts (dropout winner, pool winner, lr winner); empty =
# 05a defaults (old behavior exactly). Override at submit.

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
OUT="${RUN:-runs/cnn_sweep/batch_dp0.2_meanmax_lr3e-4}"
MODEL="${MODEL:-cnn_simple_k19}"
CHANNELS="${CHANNELS:-}"   # optional carried anchor; empty = registry/05a default
DROPOUT="${DROPOUT:-}"     # optional carried anchor; empty = 05a default 0.0
POOL="${POOL:-}"           # optional carried anchor; empty = 05a default mean
LR="${LR:-}"               # optional carried anchor; empty = 05a default 1e-3

# Optional carried-config pass-through (round-2 verdicts; mirrors the
# kernel-sweep ANCHOR_ARGS pattern from c2c7782 and the FFNN batch
# conditional-args idiom). Built ONCE here so the local-fallback and
# array branches share identical logic; empty ANCHOR_ARGS = 05a defaults
# (bash >= 4.4 empty-array expansion under set -u).
ANCHOR_ARGS=()
if [ -n "$CHANNELS" ]; then ANCHOR_ARGS+=(--channels "$CHANNELS"); fi
if [ -n "$DROPOUT" ]; then ANCHOR_ARGS+=(--dropout "$DROPOUT"); fi
if [ -n "$POOL" ]; then ANCHOR_ARGS+=(--pool "$POOL"); fi
if [ -n "$LR" ]; then ANCHOR_ARGS+=(--lr "$LR"); fi

# Slurm task logs land under OUT/logs/slurm (sbatch does not create it);
# session-C analysis outputs go into OUT/results.
mkdir -p "$OUT/logs/slurm" "$OUT/results"

echo "out=${OUT} model=${MODEL} channels_anchor=${CHANNELS:-none} dropout_anchor=${DROPOUT:-none} pool_anchor=${POOL:-none} lr_anchor=${LR:-none} features=${FEAT} epochs=${EPOCHS} patience=${PATIENCE} seed_mode=${SEED_MODE} variant='${VARIANT}'"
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

# Parallel array: one batch size per task, one GPU each. Each task
# writes its own out-root subtree (bs value in the SUBDIR name; 05a's
# run_tag does NOT embed batch size -- see NOTE above, that is why we do
# NOT share OUT).
# shellcheck disable=SC2206
BATCHES_LIST=(${BATCHES:-64 256 512})

if [ -z "${SLURM_ARRAY_TASK_ID:-}" ]; then
    # Local / non-array fallback: run all sequentially in one proc chain
    for BS in "${BATCHES_LIST[@]}"; do
        SUBOUT="$OUT/bs${BS}"
        echo "=== ${MODEL} bs=${BS} x ${FEAT} (epochs=${EPOCHS} patience=${PATIENCE} seed_mode=${SEED_MODE}) out=${SUBOUT} ==="
        nvidia-smi --query-gpu=memory.used,memory.free --format=csv || true
        python src/pipeline/python/05a_cnn_modelling.py \
            --model "$MODEL" \
            --features "$FEAT" \
            --batch-size "$BS" \
            "${ANCHOR_ARGS[@]}" \
            --epochs "$EPOCHS" \
            --patience "$PATIENCE" \
            --seed-mode "$SEED_MODE" \
            --cv-mode "$CV_MODE" \
            --out-root "$SUBOUT"
        echo "--- ${MODEL} bs=${BS} done ---"
    done
else
    IDX="${SLURM_ARRAY_TASK_ID}"
    if [ "$IDX" -ge "${#BATCHES_LIST[@]}" ]; then
        echo "ERROR: SLURM_ARRAY_TASK_ID=$IDX out of range for ${#BATCHES_LIST[@]} batch sizes (${BATCHES_LIST[*]})"
        exit 1
    fi
    BS="${BATCHES_LIST[$IDX]}"
    SUBOUT="$OUT/bs${BS}"
    echo "Array task ${IDX}: model=${MODEL} batch_size=${BS} features=${FEAT} epochs=${EPOCHS} patience=${PATIENCE} seed_mode=${SEED_MODE} variant='${VARIANT}' out=${SUBOUT}"
    nvidia-smi --query-gpu=memory.used,memory.free --format=csv || true
    python src/pipeline/python/05a_cnn_modelling.py \
        --model "$MODEL" \
        --features "$FEAT" \
        --batch-size "$BS" \
        "${ANCHOR_ARGS[@]}" \
        --epochs "$EPOCHS" \
        --patience "$PATIENCE" \
        --seed-mode "$SEED_MODE" \
        --cv-mode "$CV_MODE" \
        --out-root "$SUBOUT"
    echo "--- ${MODEL} bs=${BS} done ---"
    nvidia-smi --query-gpu=memory.used,memory.free --format=csv || true
fi

echo "CNN batch sweep task completed."
