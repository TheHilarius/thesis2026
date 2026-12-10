#!/bin/bash
# run_ffnn6b_fusion_slurm.sh — FFNN 6B "training wheels" campaign.
#
# Question: can explicit features (AA encodings, handcrafted structural)
# boost the best NN arm (FFNN 6B, pooled 0.7354) when fused onto the raw
# embedding input? Ten arms, each = the SAME standing config as the
# embedding_compare ffnn_6b bar (ffnn_simple w512 / lr 1e-4 / dropout 0.5 /
# bs 512 / 30 ep / patience 5 / per-fold seeds / raw flatten) — ONLY the
# input vector changes:
#
#   b45 b50 b62 b80 b90  : 6B emb + that BLOSUM's 19-slot encoding  (399)
#   sparse               : 6B emb + one-hot AA encoding             (399)
#   kidera               : 6B emb + Kidera factors                  (190)
#   atchley              : 6B emb + Atchley factors                  (95)
#   hc                   : 6B emb + 54 numeric structural cols       (54)
#   all                  : every encoding + hc                     (2,733)
#
# Input H5s: data/processed/embeddings_prepared/
#   esmc6b_ffnnfused_<arm>_prepared_flank5_rmdup_updated_h6_pepcut1.h5
# built by 15_build_fused_h5.py (flat windows (N,1,in_dim), attrs
# window=1 — FFNN-only). Extras are z-scored per column; embeddings raw.
# Reference bar (NOT re-run here): runs/embedding_compare_6b/ffnn_6b/
#   models/ffnn/cv_results_ffnn_simple_w512_emb_esmc6b_win_padtoken_ffnn_
#   20261209_151517.json (pooled 0.7354).
#
# Prerequisite chain (run once, before --submit):
#   1. THESIS_VARIANT=flank5_rmdup_updated_h6_pepcut1 \
#        python src/pipeline/python/reduce_29mer_to_19mer.py --skip-h5
#      (writes df_blosum45_flank5.csv + df_blosum90_flank5.csv)
#   2. python src/pipeline/python/make_variant_dataset.py \
#        --variant flank5_rmdup
#      (writes their _flank5_rmdup.csv, 45,278 rows)
#   3. THESIS_VARIANT=flank5_rmdup_updated_h6_pepcut1 \
#        python src/pipeline/python/15_build_fused_h5.py
#      (CPU job, ~24G RAM; writes the 10 fused H5s, ~8.4 GB each)
#
# Verify the first started task's log the usual way: the 'h5   :' line
# names the FUSED prepared file, the banner reads N=45278 D=49,0xx
# window=1 (NOT window=19), params echo matches, RUN SUMMARY (NESTED CV)
# 6 outer x 5 inner = 30 models, DONE line. cv_mode is HARDCODED nested.
#
# Results (per arm): runs/ffnn6b_fusion/<arm>/models/ffnn/
#   cv_results_ffnn_simple_w512_emb_esmc6b_ffnnfused_<arm>_ffnn_<ts>.json
#   outer_val_predictions included -> pooled-DeLong-compatible for
#   56_ffnn_fusion_delong.py.
#
# Submit (repo root):
#   bash src/run/run_ffnn6b_fusion_slurm.sh --submit              # all 10
#   bash src/run/run_ffnn6b_fusion_slurm.sh --submit --only b50,hc
#   bash src/run/run_ffnn6b_fusion_slurm.sh --submit --hours 24   # tier
#   bash src/run/run_ffnn6b_fusion_slurm.sh --submit --smoke      # 2 ep
# Monitor:
#   squeue -u $USER -h -o '%.10i %.14j %.2t %.10M %R' | grep ffn6
#SBATCH --job-name=ffn6fuse
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=36:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail

VARIANT="flank5_rmdup_updated_h6_pepcut1"
BASE_OUT="runs/ffnn6b_fusion"
ALL_KEYS="b45 b50 b62 b80 b90 sparse kidera atchley hc all"

# ── submitter mode ──
if [[ "${1:-}" == "--submit" ]]; then
    shift
    ONLY="all"
    HOURS="36"     # 6B tier sizing (expected ~0.5-1h/arm; queue waits excluded)
    SMOKE=""
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --only)  ONLY="$2"; shift 2 ;;
            --hours) HOURS="$2"; shift 2 ;;
            --smoke) SMOKE="1"; shift ;;
            *) echo "unknown arg $1" >&2; exit 1 ;;
        esac
    done
    mkdir -p "$BASE_OUT/logs/slurm"
    for KEY in $ALL_KEYS; do
        if [[ "$ONLY" != "all" && ",$ONLY," != *",$KEY,"* ]]; then continue; fi
        EXPORTS="ALL,RUN_KEY=${KEY}"
        [[ -n "$SMOKE" ]] && EXPORTS="${EXPORTS},EPOCHS=2"
        JOB=$(sbatch --job-name="ffn6_${KEY}_n" --time="${HOURS}:00:00" \
            --output="$BASE_OUT/logs/slurm/${KEY}_%j.out" \
            --error="$BASE_OUT/logs/slurm/${KEY}_%j.err" \
            --export="$EXPORTS" "$0" | awk '{print $4}')
        echo "submitted ${KEY} (job ${JOB}, ${HOURS}h limit) -> ${BASE_OUT}/${KEY}/models/"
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
nvidia-smi || true

export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export THESIS_VARIANT="$VARIANT"

EPOCHS="${EPOCHS:-30}"
PATIENCE="${PATIENCE:-5}"
SEED_MODE="${SEED_MODE:-perfold}"

case "$RUN_KEY" in
    b45|b50|b62|b80|b90|sparse|kidera|atchley|hc|all)
        FEAT="emb_esmc6b_ffnnfused_${RUN_KEY}" ;;
    *) echo "ERROR: unknown RUN_KEY=$RUN_KEY" >&2; exit 1 ;;
esac
OUT="$BASE_OUT/$RUN_KEY"

mkdir -p "$OUT/logs/ffnn" "$OUT/models/ffnn" "$OUT/plots" "$OUT/results"

echo "key=${RUN_KEY} arch=ffnn feat=${FEAT} out=${OUT} epochs=${EPOCHS} patience=${PATIENCE} seed_mode=${SEED_MODE} cv_mode=nested variant='${VARIANT}' ($(date))"

# Log the resolved fused H5 path + existence check
python -c "
import os, sys; sys.path.insert(0,'src/pipeline/python')
from config import get_feature_set_config, get_feature_component, get_embedding_source
feat = get_feature_set_config('$FEAT')
emb = [c for c in feat['components'] if get_feature_component(c)['type'] == 'embedding_windows'][0]
src = get_embedding_source(get_feature_component(emb)['embedding_key'])
print('h5   :', src['prepared_path'])
assert os.path.exists(src['prepared_path']), 'FATAL: fused H5 missing — run 15_build_fused_h5.py first'
"

# Standing embedding_compare ffnn_6b config, verbatim: only the input H5
# (and therefore in_dim) differs.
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

echo "--- ${RUN_KEY} done ($(date)) ---"
nvidia-smi || true
echo "FFNN-6B fusion run completed."
