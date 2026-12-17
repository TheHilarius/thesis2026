#!/bin/bash
# run_embedding_compare_slurm.sh — 300M-vs-6B nested-CV comparison campaign.
#
# The two flat-grid-search winner configs (found under the compute-saving
# FLAT 6-fold protocol) are re-run under the project's PROPER protocol:
# nested CV = 6 outer x 5 inner = 30 models, outer-test prediction =
# average of the 5 inner models (predict_with_averaging), per-fold seeds,
# 30 epochs / patience 5. Configs transfer AS-IS; ONLY the protocol
# (flat -> nested) and the embedding scale (300M -> 6B) change. Same data
# everywhere: VARIANT flank5_rmdup_updated_h6_pepcut1 (N=45278, window
# 19, 6 folds) — both prepared H5s verified present (300M 3.1 GB, 6B 8.3 GB).
#
# Runs (bar 1 of the planned figure, flat @ 300M, is NOT re-run; it
# reads the existing search JSONs):
#   cnn_300m  : CNN 1-layer champion k19 c128       @ emb_esmc300m_win_padtoken
#               (runs/cnn_sweep/channels/models/cnn/cv_results_cnn_simple_k19_c128_
#                emb_esmc300m_win_padtoken_cnn_20261207_134632.json)
#   cnn_6b    : same config                          @ emb_esmc6b_win_padtoken
#   ffnn_300m : FFNN cascade w512 lr1e-4 dp0.5 bs512 @ emb_esmc300m_win_padtoken
#               (runs/ffnn_sweep/batch_size_lr1e-4_dp0.5/bs512/models/ffnn/
#                cv_results_ffnn_simple_w512_emb_esmc300m_win_padtoken_ffnn_20261209_124526.json)
#   ffnn_6b   : same config                          @ emb_esmc6b_win_padtoken
#   cnn_6b_r2 : CNN round-2 locked champion (Dec 17) @ emb_esmc6b_win_padtoken
#               cnn_simple_k19 c128 + dp 0.2 + pool meanmax + lr 3e-4 + bs 256.
#               Certified cascade (flat, paired DeLong per step): GAP 0.6802
#               -> dp0.2 -> meanmax -> lr3e-4 -> k19/bs256 re-confirmed ->
#               nested 0.7226 +/- 0.0049 (pooled 0.7224; 30 models, 30 ep /
#               patience 5 — protocol identical to the cells above). The
#               300M twin already exists (runs/cnn_sweep/nested_final/
#               models/cnn/cv_results_cnn_simple_k19_c128_emb_esmc300m_win_
#               padtoken_cnn_20261217_094134.json) and is reused as-is.
#               Supersedes cnn_6b as the figure bar; the Dec-9 old-spec
#               runs stay archived as spec-sensitivity records.
#
# Verify the first started task's log: 'h5   :' names the right prepared
# file (300M vs 6B), the params echo matches the config exactly, and the
# banner reads NESTED CROSS-VALIDATION  6 outer x 5 inner = 30 models.
# cv_mode is HARDCODED nested — never pass a flat override here.
#
# Time limits deliberately generous ("extra runtime to be sure"):
# expected walltime nested 300M ~1h (CNN) / ~40min (FFNN); 6B is ~2.7x the
# data again -> ~2-3h. Defaults: 12h (300M) / 36h (6B, matches the parked
# run_6b_nn_baseline_slurm.sh sizing). Queue waits do not eat the limit.
#
# Results (per run): runs/embedding_compare_6b/<key>/models/<arch>/
#   cv_results_<run_tag>_<ts>.json — run_tag embeds the FEAT key, so 300M
#   and 6B JSONs can never collide. outer_val_predictions included
#   -> pooled-DeLong-compatible for the 55_* analysis step.
#
# Submit (repo root on hub1):
#   bash src/run/run_embedding_compare_slurm.sh --submit               # all 4
#   bash src/run/run_embedding_compare_slurm.sh --submit --only cnn_6b,ffnn_6b
#   bash src/run/run_embedding_compare_slurm.sh --submit --hours 24   # both tiers
#   bash src/run/run_embedding_compare_slurm.sh --submit --only cnn_6b_r2 --hours-6b 6
# Smoke (2 epochs, still the full nested loop):
#   bash src/run/run_embedding_compare_slurm.sh --submit --smoke
# Single-task rerun after a crash:
#   bash src/run/run_embedding_compare_slurm.sh --submit --only cnn_6b
# Monitor:
#   squeue -u $USER -h -o '%.10i %.12j %.2t %.10M %R' | grep _n
#SBATCH --job-name=embcmp
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail

VARIANT="flank5_rmdup_updated_h6_pepcut1"
BASE_OUT="runs/embedding_compare_6b"

# ── submitter mode ──
if [[ "${1:-}" == "--submit" ]]; then
    shift
    ONLY="all"   # all, or comma list of keys
    H300M="12"   # hours, 300M tier (expected ~1h)
    H6B="36"     # hours, 6B tier   (expected ~2-3h)
    SMOKE=""
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --only)      ONLY="$2"; shift 2 ;;
            --hours)     H300M="$2"; H6B="$2"; shift 2 ;;
            --hours-300m) H300M="$2"; shift 2 ;;
            --hours-6b)   H6B="$2"; shift 2 ;;
            --smoke)     SMOKE="1"; shift ;;
            *) echo "unknown arg $1" >&2; exit 1 ;;
        esac
    done
    # sbatch does not create log dirs — make the slurm dir first
    mkdir -p "$BASE_OUT/logs/slurm"
    for KEY in cnn_300m cnn_6b ffnn_300m ffnn_6b cnn_6b_r2; do
        if [[ "$ONLY" != "all" && ",$ONLY," != *",$KEY,"* ]]; then continue; fi
        H="$H300M"
        [[ "$KEY" == *6b* ]] && H="$H6B"
        EXPORTS="ALL,RUN_KEY=${KEY}"
        [[ -n "$SMOKE" ]] && EXPORTS="${EXPORTS},EPOCHS=2"
        JOB=$(sbatch --job-name="${KEY}_n" --time="${H}:00:00" \
            --output="$BASE_OUT/logs/slurm/${KEY}_%j.out" \
            --error="$BASE_OUT/logs/slurm/${KEY}_%j.err" \
            --export="$EXPORTS" "$0" | awk '{print $4}')
        echo "submitted ${KEY} (job ${JOB}, ${H}h limit) -> ${BASE_OUT}/${KEY}/models/"
    done
    exit 0
fi

# ── worker mode (under SLURM) ──
: "${RUN_KEY:?RUN_KEY env missing — use the submitter: bash $0 --submit}"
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
nvidia-smi || true  # memory baseline; NVML errors are tolerated noise

export PYTHONUNBUFFERED=1
# Reduce CUDA fragmentation across sequential per-fold runs
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export THESIS_VARIANT="$VARIANT"

EPOCHS="${EPOCHS:-30}"
PATIENCE="${PATIENCE:-5}"
SEED_MODE="${SEED_MODE:-perfold}"

case "$RUN_KEY" in
    cnn_300m)  ARCH=cnn;  FEAT=emb_esmc300m_win_padtoken ;;
    cnn_6b)    ARCH=cnn;  FEAT=emb_esmc6b_win_padtoken ;;
    ffnn_300m) ARCH=ffnn; FEAT=emb_esmc300m_win_padtoken ;;
    ffnn_6b)   ARCH=ffnn; FEAT=emb_esmc6b_win_padtoken ;;
    cnn_6b_r2) ARCH=cnn;  FEAT=emb_esmc6b_win_padtoken ;;
    *) echo "ERROR: unknown RUN_KEY=$RUN_KEY" >&2; exit 1 ;;
esac
OUT="$BASE_OUT/$RUN_KEY"

# 06a/05a never mkdir: pre-create the full tree (results/ holds the later
# 55_* analysis outputs; sbatch task logs live under $BASE_OUT/logs/slurm).
mkdir -p "$OUT/logs/$ARCH" "$OUT/models/$ARCH" "$OUT/plots" "$OUT/results"

echo "key=${RUN_KEY} arch=${ARCH} feat=${FEAT} out=${OUT} epochs=${EPOCHS} patience=${PATIENCE} seed_mode=${SEED_MODE} cv_mode=nested variant='${VARIANT}' ($(date))"

# Log resolved data paths (variant redirect visible here) + existence check
python -c "
import os, sys; sys.path.insert(0,'src/pipeline/python')
from config import get_feature_set_config, get_feature_component, get_embedding_source
feat = get_feature_set_config('$FEAT')
emb = [c for c in feat['components'] if get_feature_component(c)['type'] == 'embedding_windows'][0]
src = get_embedding_source(get_feature_component(emb)['embedding_key'])
print('h5   :', src['prepared_path'])
assert os.path.exists(src['prepared_path']), 'FATAL: prepared H5 missing'
"

if [ "$RUN_KEY" = "cnn_6b_r2" ]; then
    # Round-2 locked champion (runs/simple-grid-redo-plan, Dec 17): same
    # 1x Conv1d(k=19) c128 as cnn_6b plus the certified round-2 deltas —
    # dropout 0.2 + meanmax pooling + lr 3e-4 (bs 256 re-confirmed). 300M
    # nested twin: runs/cnn_sweep/nested_final (pooled 0.7224). Old-spec
    # cnn_6b stays archived for spec-sensitivity.
    python src/pipeline/python/05a_cnn_modelling.py \
        --model cnn_simple_k19 \
        --features "$FEAT" \
        --channels 128 \
        --dropout 0.2 \
        --pool meanmax \
        --lr 3e-4 \
        --batch-size 256 \
        --epochs "$EPOCHS" \
        --patience "$PATIENCE" \
        --seed-mode "$SEED_MODE" \
        --cv-mode nested \
        --out-root "$OUT"
elif [ "$ARCH" = "cnn" ]; then
    # Flat-search champion (pooled flat 0.6802): 1x Conv1d(k=19) + ReLU +
    # naive mean-pool (GAP over all 19 slots, no mask) + linear, c=128.
    # bs=256 / lr=1e-3 are 05a defaults (never tuned for CNN).
    python src/pipeline/python/05a_cnn_modelling.py \
        --model cnn_simple_k19 \
        --features "$FEAT" \
        --channels 128 \
        --epochs "$EPOCHS" \
        --patience "$PATIENCE" \
        --seed-mode "$SEED_MODE" \
        --cv-mode nested \
        --out-root "$OUT"
else
    # Flat-search cascade winner (pooled flat 0.7172): ffnn_simple =
    # Linear(in->512) -> ReLU -> Linear(512->1); carried anchor
    # w512 / lr 1e-4 / dropout 0.5 / batch 512.
    python src/pipeline/python/06a_ffnn_modelling.py \
        --model ffnn_simple \
        --features "$FEAT" \
        --width 512 \
        --lr 1e-4 \
        --dropout 0.5 \
        --batch-size 512 \
        --epochs "$EPOCHS" \
        --patience "$PATIENCE" \
        --seed-mode "$SEED_MODE" \
        --cv-mode nested \
        --out-root "$OUT"
fi

echo "--- ${RUN_KEY} done ($(date)) ---"
nvidia-smi || true
echo "Embedding-compare run completed."
