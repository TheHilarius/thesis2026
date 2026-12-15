#!/bin/bash
#SBATCH --job-name=cnn_dropout
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --array=0-2
#SBATCH --output=runs/cnn_sweep/dropout/logs/slurm/%A_%a.out
#SBATCH --error=runs/cnn_sweep/dropout/logs/slurm/%A_%a.err

# CNN dropout sweep, anchored at the 1-layer champion cnn_simple_k19 @
# c128, default lr 1e-3 (05a default; NO --lr passed). One dropout rate
# per array task. SimpleCNN applies dropout on the post-ReLU feature map
# BEFORE the naive mean (relu(conv) -> dropout -> GAP -> fc), mirroring
# TwoLayerCNN's placement; 0.0 = off (champion config, flat reference
# nominal ~0.6828 / pooled 0.6802 -- dp0.0 duplicates it as the
# reproduction/sanity point).
# Same data/protocol as the kernel/channel sweeps: emb_esmc300m_win_padtoken
# windows, 30 epochs / patience 5 / per-fold seeds, VARIANT=
# flank5_rmdup_updated_h6_pepcut1 (GO-FORWARD h6 homology-split data).
#
# NOTE (collision safety, mirrors the FFNN round): 05a's run_tag embeds
# model + channels ONLY, NOT dropout. Concurrent tasks sharing one
# out-root would collide on cv_results_<run_tag>_<ts>.json (same tag,
# same start second) and clobber <run_tag>_val<vb>.pt checkpoints.
# Therefore each task runs with its own --out-root "$OUT/dp${DP}": every
# rate gets a self-contained subtree (models/ logs/ plots/, created by
# 05a) and the dropout value lives in the SUBDIR name. Read results as:
#   $OUT/dp*/models/cnn/cv_results_*.json
# (exactly one results JSON per rate; dropout + dropout_override also
# recorded in its config).
#
# Submit (make the slurm log dir first -- sbatch will not make it for you):
#   OUT="runs/cnn_sweep/dropout"; mkdir -p "$OUT/logs/slurm" && sbatch --array=0-2 --output="$OUT/logs/slurm/%A_%a.out" --error="$OUT/logs/slurm/%A_%a.err" --export=RUN="$OUT",MODEL=cnn_simple_k19,CHANNELS=128,CV_MODE=flat,ALL src/run/run_cnn_dropout_slurm.sh
# Smoke test (2 epochs, single task):
#   OUT="runs/cnn_sweep/dropout"; mkdir -p "$OUT/logs/slurm" && sbatch --array=0 --output="$OUT/logs/slurm/%A_%a.out" --error="$OUT/logs/slurm/%A_%a.err" --export=RUN="$OUT",EPOCHS=2,CV_MODE=flat,ALL src/run/run_cnn_dropout_slurm.sh
# Custom dropout grid (array size must match count; e.g. 2 rates -> --array=0-1):
#   OUT="runs/cnn_sweep/dropout"; mkdir -p "$OUT/logs/slurm" && sbatch --array=0-1 --output="$OUT/logs/slurm/%A_%a.out" --error="$OUT/logs/slurm/%A_%a.err" --export=RUN="$OUT",DROPOUTS="0.2 0.5",CV_MODE=flat,ALL src/run/run_cnn_dropout_slurm.sh
#
# Anchors (cascade): winner kernel+channel via MODEL/CHANNELS envs
# (defaults cnn_simple_k19 / 128). Override at submit.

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
OUT="${RUN:-runs/cnn_sweep/dropout}"
MODEL="${MODEL:-cnn_simple_k19}"
CHANNELS="${CHANNELS:-128}"

# Slurm task logs land under OUT/logs/slurm (sbatch does not create it);
# session-C analysis outputs go into OUT/results.
mkdir -p "$OUT/logs/slurm" "$OUT/results"

echo "out=${OUT} model=${MODEL} channels=${CHANNELS} features=${FEAT} epochs=${EPOCHS} patience=${PATIENCE} seed_mode=${SEED_MODE} variant='${VARIANT}'"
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

# Parallel array: one dropout rate per task, one GPU each. Each task
# writes its own out-root subtree (dp value in the SUBDIR name; 05a's
# run_tag does NOT embed dropout -- see NOTE above, that is why we do
# NOT share OUT). NO --lr passed: 05a default 1e-3 (champion config).
# shellcheck disable=SC2206
DROPOUTS_LIST=(${DROPOUTS:-0.0 0.2 0.5})

if [ -z "${SLURM_ARRAY_TASK_ID:-}" ]; then
    # Local / non-array fallback: run all sequentially in one proc chain
    for DP in "${DROPOUTS_LIST[@]}"; do
        TASK_OUT="$OUT/dp${DP}"
        echo "=== ${MODEL} c=${CHANNELS} dp=${DP} x ${FEAT} (epochs=${EPOCHS} patience=${PATIENCE} seed_mode=${SEED_MODE}) out=${TASK_OUT} ==="
        nvidia-smi --query-gpu=memory.used,memory.free --format=csv || true
        python src/pipeline/python/05a_cnn_modelling.py \
            --model "$MODEL" \
            --features "$FEAT" \
            --channels "$CHANNELS" \
            --dropout "$DP" \
            --epochs "$EPOCHS" \
            --patience "$PATIENCE" \
            --seed-mode "$SEED_MODE" \
            --cv-mode "$CV_MODE" \
            --out-root "$TASK_OUT"
        echo "--- ${MODEL} c=${CHANNELS} dp=${DP} done ---"
    done
else
    IDX="${SLURM_ARRAY_TASK_ID}"
    if [ "$IDX" -ge "${#DROPOUTS_LIST[@]}" ]; then
        echo "ERROR: SLURM_ARRAY_TASK_ID=$IDX out of range for ${#DROPOUTS_LIST[@]} dropouts (${DROPOUTS_LIST[*]})"
        exit 1
    fi
    DP="${DROPOUTS_LIST[$IDX]}"
    TASK_OUT="$OUT/dp${DP}"
    echo "Array task ${IDX}: model=${MODEL} channels=${CHANNELS} dropout=${DP} features=${FEAT} epochs=${EPOCHS} patience=${PATIENCE} seed_mode=${SEED_MODE} variant='${VARIANT}' out=${TASK_OUT}"
    nvidia-smi --query-gpu=memory.used,memory.free --format=csv || true
    python src/pipeline/python/05a_cnn_modelling.py \
        --model "$MODEL" \
        --features "$FEAT" \
        --channels "$CHANNELS" \
        --dropout "$DP" \
        --epochs "$EPOCHS" \
        --patience "$PATIENCE" \
        --seed-mode "$SEED_MODE" \
        --cv-mode "$CV_MODE" \
        --out-root "$TASK_OUT"
    echo "--- ${MODEL} c=${CHANNELS} dp=${DP} done ---"
    nvidia-smi --query-gpu=memory.used,memory.free --format=csv || true
fi

echo "CNN dropout sweep task completed."
