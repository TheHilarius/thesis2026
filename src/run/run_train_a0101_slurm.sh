#!/bin/bash
#SBATCH --job-name=a0101_train
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/training_a0101/a0101_train_%j.out
#SBATCH --error=logs/training_a0101/a0101_train_%j.err

# 04_modelling training wrapper for the HLA-A*01:01 (a0101) allele.
# https://docs/hla_a0101_run_recipe.md — TRAINING side (external
# validation 0201->a0101 is 14_predict_external, separate).
#
# Runs the SAME nested-CV training as the 0201 campaigns, but under
# THESIS_ALLELE=hla_a0101:
#   - split:  data/processed/hla_a0101/df_all_with_folds_updated_h6_pepcut1.csv
#             (04's read path = config.DEFAULT_SPLIT_PATH, marked name
#             derived from SPLIT stem + WINDOW_CUTOFF=6 + pepcut1 — the
#             SAME robust scheme as the 0201 h6 protocol; 01_datasplit
#             --group-by context --hamming-cutoff 6 writes it directly.
#             The canonical df_all_with_folds.csv must be a byte-copy of
#             it: 03_prepare_embeddings reads that name when it later
#             builds the a0101 prepared H5, so the folds stay identical)
#   - run-tag: 04 prefixes 'a0101_' -> e.g. a0101_xgb_blosum50_flat
#   - class imbalance (3,364 pos / 1,270 neg, REVERSED vs 0201):
#     default auto = XGB scale_pos_weight neg/pos per fold, LR/RF
#     class_weight='balanced'. NO resampling in any mode.
#   - overwrite safety: 04 hard-refuses if {run_tag}_outer*.pkl already
#     exist in the campaign out-root.
#
# Usage (interactive shell, repo root on hub1):
#   bash src/run/run_train_a0101_slurm.sh --submit
#   bash src/run/run_train_a0101_slurm.sh --submit --features blosum50
#   bash src/run/run_train_a0101_slurm.sh --submit --model rf --features handcrafted
#   bash src/run/run_train_a0101_slurm.sh --submit --class-weights none   # ablation
# Options:
#   --model M        MODEL_REGISTRY key (default xgb)
#   --features F     FEATURE_SETS key (default blosum50)
#   --class-weights  auto (default) | none
#   --out-root DIR   campaign root (default runs/a0101_baseline) — shared
#                    across submissions; the pickle guard in 04 makes
#                    same-tag resubmission a hard FATAL, never a clobber
#   --hours H        walltime (default 4)
# venv: env_esmc_server (repo-relative), the same env the 0201 models
# were trained in.

set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

# ── submit mode ───────────────────────────────────────────────────────────────
if [[ "${1:-}" == "--submit" ]]; then
    shift
    MODEL="xgb"; FEATURES="blosum50"; CWEIGHTS="auto"
    OUT_ROOT="runs/a0101_baseline"; HOURS=4
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --model)        MODEL="$2";        shift 2 ;;
            --features)     FEATURES="$2";     shift 2 ;;
            --class-weights) CWEIGHTS="$2";    shift 2 ;;
            --out-root)     OUT_ROOT="$2";     shift 2 ;;
            --hours)        HOURS="$2";        shift 2 ;;
            *) echo "[FATAL] unknown option: $1"; exit 1 ;;
        esac
    done

    cd "$REPO"

    # Pre-flight sanity: the a0101 split must exist BEFORE any training.
    MARKED=data/processed/hla_a0101/df_all_with_folds_updated_h6_pepcut1.csv
    CANON=data/processed/hla_a0101/df_all_with_folds.csv
    if [[ ! -f "$MARKED" ]]; then
        echo "[FATAL] $MARKED missing (04_modelling reads this file)."
        echo "        Build it first (robust context split, c=6 + pepcut1,"
        echo "        same scheme as the 0201 h6 protocol):"
        echo "        THESIS_ALLELE=hla_a0101 env_esmc_server/bin/python \\"
        echo "            src/pipeline/python/01_datasplit.py --group-by context \\"
        echo "            --hamming-cutoff 6"
        echo "        Then keep the canonical copy identical for 03:"
        echo "        cp $MARKED $CANON"
        exit 1
    fi
    if [[ ! -f "$CANON" ]]; then
        echo "[WARN] $CANON missing (03_prepare_embeddings reads this name"
        echo "       when building the a0101 prepared H5). Copy it now:"
        echo "       cp $MARKED $CANON"
    fi
    if ! cmp -s "$MARKED" "$CANON" 2>/dev/null; then
        echo "[WARN] $CANON differs from $MARKED — 03 would embed"
        echo "       DIFFERENT folds than 04 trains on. Re-copy:"
        echo "       cp $MARKED $CANON"
    fi
    if [[ ! -f data/processed/hla_a0101/df_all.csv ]]; then
        echo "[FATAL] data/processed/hla_a0101/df_all.csv missing (external dataset)."
        exit 1
    fi
    # Feature-name sanity: embedding components are refused by this
    # wrapper — they need the GPU H5 build session first. CSV-only sets
    # must have every encoding CSV present under the a0101 dir
    # ('handcrafted' alone needs none: its columns live in df_all.csv).
    case "$FEATURES" in
        *esmc*|*esmif*|*mpnn*|*emb*)
            echo "[FATAL] feature set '$FEATURES' has embedding components —"
            echo "        a0101 raw H5s + 03_prepare_embeddings come first (separate"
            echo "        GPU build). CSV-only sets (blosum50, handcrafted, ...) can"
            echo "        train now."
            exit 1
            ;;
    esac
    for ENC in sparse blosum45 blosum50 blosum62 blosum80 blosum90 \
               kidera atchley compositional; do
        if [[ "$FEATURES" == *"$ENC"* ]] \
           && [[ ! -f "data/processed/hla_a0101/df_${ENC}.csv" ]]; then
            echo "[FATAL] '$FEATURES' needs data/processed/hla_a0101/df_${ENC}.csv — not found."
            exit 1
        fi
    done

    # mkdir BEFORE sbatch: Slurm opens --output at submit time — an
    # in-script mkdir runs too late (known defect class, finding 7 of
    # the overnight reports).
    mkdir -p logs/training_a0101 "$OUT_ROOT"/models/flat "$OUT_ROOT"/logs/flat

    echo "submit: THESIS_ALLELE=hla_a0101 $MODEL + $FEATURES (class-weights: $CWEIGHTS) -> $OUT_ROOT"
    sbatch --job-name="a0101_${MODEL}" --time="${HOURS}:00:00" \
        --export=ALL,MODEL="$MODEL",FEATURES="$FEATURES",CWEIGHTS="$CWEIGHTS",OUT_ROOT="$OUT_ROOT" \
        "$0"
    exit $?
fi

# ── worker mode (under SLURM) ────────────────────────────────────────────────
cd "${SLURM_SUBMIT_DIR:-$REPO}"
: "${MODEL:?MODEL env missing}"; : "${FEATURES:?FEATURES env missing}"
: "${CWEIGHTS:-auto}"; : "${OUT_ROOT:?OUT_ROOT env missing}"

. env_esmc_server/bin/activate
export PYTHONUNBUFFERED=1
export THESIS_ALLELE=hla_a0101

# ── Receipt header ───────────────────────────────────────────────────────────
echo "=== a0101 04_modelling — Slurm receipt ==="
echo "  Job ID:        ${SLURM_JOB_ID:-unknown}"
echo "  Node:          ${SLURMD_NODENAME:-unknown}"
echo "  Submit dir:    ${SLURM_SUBMIT_DIR:-$(pwd)}"
echo "  Started:       $(date '+%Y-%m-%d %H:%M:%S')"
echo "  Python:        $(command -v python)"
echo "  Allele:        hla_a0101 (THESIS_ALLELE=$THESIS_ALLELE)"
echo "  Model/features: $MODEL + $FEATURES  (class-weights: $CWEIGHTS)"
echo "  Out root:      $OUT_ROOT"
echo "  Split file:    data/processed/hla_a0101/df_all_with_folds_updated_h6_pepcut1.csv"
echo ""

# ── Run ─────────────────────────────────────────────────────────────────────
python src/pipeline/python/04_modelling.py \
    --model "$MODEL" --features "$FEATURES" \
    --pca-mode flat --out-root "$OUT_ROOT" \
    --class-weights "$CWEIGHTS"
TRAIN_RC=$?

# ── Receipt footer: artifact sanity checks ───────────────────────────────────
echo ""
echo "=== Receipt footer ==="
echo "  Train exit code: $TRAIN_RC"

N_PKLS=$(ls "$OUT_ROOT"/models/flat/a0101_*_outer*_inner*.pkl 2>/dev/null | wc -l)
N_ARTI=$(ls "$OUT_ROOT"/models/flat/a0101_*_outer*_inner*_artifacts.pkl 2>/dev/null | wc -l)
FEAT_JSON=$(ls -t "$OUT_ROOT"/models/flat/a0101_*_feature_names.json 2>/dev/null | head -n 1)
CV_JSON=$(ls -t "$OUT_ROOT"/models/flat/cv_results_a0101_*.json 2>/dev/null | head -n 1)

echo "  Model pickles:      $N_PKLS  (expect 30: 6 outer x 5 inner)"
echo "  Artifacts pkls:     $N_ARTI  (scaler/PCA/dimselect replay packs)"
echo "  feature_names.json: ${FEAT_JSON:-MISSING}"
echo "  cv_results JSON:    ${CV_JSON:-MISSING}"

FAIL=0
[[ $TRAIN_RC -ne 0 ]]              && FAIL=1
[[ $N_PKLS -eq 0 ]]                && FAIL=1
[[ $N_ARTI -eq 0 ]]                && FAIL=1
[[ -z ${FEAT_JSON:-} ]]            && FAIL=1
[[ -z ${CV_JSON:-} ]]              && FAIL=1

if [[ $FAIL -eq 1 ]]; then
    echo "  [FATAL] artifact checks failed — inspect the log above before resubmitting."
    exit 1
fi
echo "  All artifact checks OK — a0101 models ready for external replay"
echo "  Finished:      $(date '+%Y-%m-%d %H:%M:%S')"
