#!/bin/bash
#SBATCH --job-name=allele_train
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/training_%j.out
#SBATCH --error=logs/training_%j.err

# Generic per-allele 04_modelling training wrapper (a0101 wrapper,
# parameterized by ALLELE_TAG). https://docs/hla_a0101_run_recipe.md —
# TRAINING side (external validation is 14_predict_external, separate).
#
# Runs the SAME nested-CV training as the 0201/a0101 campaigns, but under
# THESIS_ALLELE=<ALLELE_TAG>:
#   - split:  data/processed/<ALLELE_TAG>/df_all_with_folds_updated_h6_pepcut1.csv
#             (04's read path = config marked split name, derived from
#             SPLIT stem + WINDOW_CUTOFF=6 + pepcut1 — the SAME robust
#             scheme as the 0201 h6 protocol; 01_datasplit
#             --group-by context --hamming-cutoff 6 writes it directly.
#             The canonical df_all_with_folds.csv must be a byte-copy of
#             it so 03_prepare_embeddings later sees identical folds)
#   - run-tag: 04 prefixes '<T>_' (T = tag without hla_) -> e.g.
#             b0702_xgb_blosum50_flat; campaigns live in runs/<T>_baseline
#   - class weights: default auto = XGB scale_pos_weight neg/pos per fold,
#             LR/RF class_weight='balanced'. NO resampling in any mode.
#   - overwrite safety: 04 hard-refuses if {run_tag}_outer*.pkl already
#             exist in the campaign out-root.
#
# Usage (interactive shell, repo root):
#   ALLELE_TAG=hla_b0702 bash src/run/run_train_allele_slurm.sh --submit
#   ALLELE_TAG=hla_b0702 bash src/run/run_train_allele_slurm.sh --submit --features blosum50
#   ALLELE_TAG=hla_b0702 bash src/run/run_train_allele_slurm.sh --submit --model rf --features handcrafted
#   ALLELE_TAG=hla_b0702 bash src/run/run_train_allele_slurm.sh --submit --class-weights none   # ablation
# Valid tags: hla_a0101 hla_a0202 hla_a0203 hla_a0204 hla_a0205 hla_a0206
#             hla_a0207 hla_a0211 hla_a0301 hla_a2402 hla_a2902 hla_a3001
#             hla_b0702 hla_b0801 hla_b1501 hla_b2705 hla_b4402 hla_b5701
# Options:
#   --model M        MODEL_REGISTRY key (default xgb)
#   --features F     FEATURE_SETS key (default blosum50)
#   --class-weights  auto (default) | none
#   --out-root DIR   campaign root (default runs/<T>_baseline) — shared
#                    across submissions; the pickle guard in 04 makes
#                    same-tag resubmission a hard FATAL, never a clobber
#   --hours H        walltime (default 4)
# venv: env_esmc_server (repo-relative), the same env the 0201 models
# were trained in.

set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

ALLELE_TAG="${ALLELE_TAG:-}"
case "${ALLELE_TAG}" in
    hla_a0101|hla_a0202|hla_a0203|hla_a0204|hla_a0205|hla_a0206|\
    hla_a0207|hla_a0211|hla_a0301|hla_a2402|hla_a2902|hla_a3001|\
    hla_b0702|hla_b0801|hla_b1501|hla_b2705|hla_b4402|hla_b5701) ;;
    *) echo "[FATAL] set ALLELE_TAG (e.g. hla_b0702), got: '${ALLELE_TAG}'"
       echo "        Resubmit with ALLELE_TAG=<tag> bash $0 --submit ..."
       exit 1 ;;
esac
T="${ALLELE_TAG#hla_}"          # hla_b0702 -> b0702 (run-tag prefix)

# ── submit mode ───────────────────────────────────────────────────────────────
if [[ "${1:-}" == "--submit" ]]; then
    shift
    MODEL="xgb"; FEATURES="blosum50"; CWEIGHTS="auto"
    OUT_ROOT="runs/${T}_baseline"; HOURS=4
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

    # Pre-flight sanity: the split must exist BEFORE any training.
    MARKED="data/processed/${ALLELE_TAG}/df_all_with_folds_updated_h6_pepcut1.csv"
    CANON="data/processed/${ALLELE_TAG}/df_all_with_folds.csv"
    if [[ ! -f "$MARKED" ]]; then
        echo "[FATAL] $MARKED missing (04_modelling reads this file)."
        echo "        Build it first (robust context split, c=6 + pepcut1,"
        echo "        same scheme as the 0201 h6 protocol):"
        echo "        THESIS_ALLELE=${ALLELE_TAG} env_esmc_server/bin/python \\"
        echo "            src/pipeline/python/01_datasplit.py --group-by context \\"
        echo "            --hamming-cutoff 6"
        echo "        Then keep the canonical copy identical for 03:"
        echo "        cp $MARKED $CANON"
        exit 1
    fi
    if [[ ! -f "$CANON" ]]; then
        echo "[WARN] $CANON missing (03_prepare_embeddings reads this name"
        echo "       when building the prepared H5). Copy it now:"
        echo "       cp $MARKED $CANON"
    fi
    if ! cmp -s "$MARKED" "$CANON" 2>/dev/null; then
        echo "[WARN] $CANON differs from $MARKED — 03 would embed"
        echo "       DIFFERENT folds than 04 trains on. Re-copy:"
        echo "       cp $MARKED $CANON"
    fi
    if [[ ! -f "data/processed/${ALLELE_TAG}/df_all.csv" ]]; then
        echo "[FATAL] data/processed/${ALLELE_TAG}/df_all.csv missing (dataset)."
        exit 1
    fi
    # Feature-name sanity: embedding components are refused by this
    # wrapper — they need the GPU H5 build session first. CSV-only sets
    # must have every encoding CSV present under the allele dir
    # ('handcrafted' alone needs none: its columns live in df_all.csv).
    case "$FEATURES" in
        *esmc*|*esmif*|*mpnn*|*emb*)
            echo "[FATAL] feature set '$FEATURES' has embedding components —"
            echo "        raw H5s + 03_prepare_embeddings come first (separate"
            echo "        GPU build). CSV-only sets (blosum50, handcrafted, ...) can"
            echo "        train now."
            exit 1 ;;
    esac
    for ENC in sparse blosum45 blosum50 blosum62 blosum80 blosum90 \
               kidera atchley compositional; do
        if [[ "$FEATURES" == *"$ENC"* ]] \
           && [[ ! -f "data/processed/${ALLELE_TAG}/df_${ENC}.csv" ]]; then
            echo "[FATAL] '$FEATURES' needs data/processed/${ALLELE_TAG}/df_${ENC}.csv — not found."
            exit 1
        fi
    done

    # logs/ exists in the repo (receipts land flat as training_<jobid>.out)
    # — no per-allele mkdir ordering trap at Slurm output-open time.
    mkdir -p "$OUT_ROOT"/models/flat "$OUT_ROOT"/logs/flat

    echo "submit: THESIS_ALLELE=${ALLELE_TAG} $MODEL + $FEATURES (class-weights: $CWEIGHTS) -> $OUT_ROOT"
    sbatch --job-name="${T}_train" --time="${HOURS}:00:00" \
        --export=ALL,MODEL="$MODEL",FEATURES="$FEATURES",CWEIGHTS="$CWEIGHTS",OUT_ROOT="$OUT_ROOT",ALLELE_TAG="$ALLELE_TAG" \
        "$0"
    exit $?
fi

# ── worker mode (under SLURM) ────────────────────────────────────────────────
cd "${SLURM_SUBMIT_DIR:-$REPO}"
: "${MODEL:?MODEL env missing}"; : "${FEATURES:?FEATURES env missing}"
: "${CWEIGHTS:-auto}"; : "${OUT_ROOT:?OUT_ROOT env missing}"
: "${ALLELE_TAG:?ALLELE_TAG env missing}"
T="${ALLELE_TAG#hla_}"

. env_esmc_server/bin/activate
export PYTHONUNBUFFERED=1
export THESIS_ALLELE="$ALLELE_TAG"

# ── Receipt header ───────────────────────────────────────────────────────────
echo "=== ${ALLELE_TAG} 04_modelling — Slurm receipt ==="
echo "  Job ID:        ${SLURM_JOB_ID:-unknown}"
echo "  Node:          ${SLURMD_NODENAME:-unknown}"
echo "  Submit dir:    ${SLURM_SUBMIT_DIR:-$(pwd)}"
echo "  Started:       $(date '+%Y-%m-%d %H:%M:%S')"
echo "  Python:        $(command -v python)"
echo "  Allele:        ${ALLELE_TAG} (THESIS_ALLELE=$THESIS_ALLELE)"
echo "  Model/features: $MODEL + $FEATURES  (class-weights: $CWEIGHTS)"
echo "  Out root:      $OUT_ROOT"
echo "  Split file:    data/processed/${ALLELE_TAG}/df_all_with_folds_updated_h6_pepcut1.csv"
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

N_PKLS=$(ls "$OUT_ROOT"/models/flat/"${T}"_*_outer*_inner*.pkl 2>/dev/null | grep -v artifacts | wc -l)
N_ARTI=$(ls "$OUT_ROOT"/models/flat/"${T}"_*_outer*_inner*_artifacts.pkl 2>/dev/null | wc -l)
FEAT_JSON=$(ls -t "$OUT_ROOT"/models/flat/"${T}"_*_feature_names.json 2>/dev/null | head -n 1)
CV_JSON=$(ls -t "$OUT_ROOT"/models/flat/cv_results_"${T}"_*.json 2>/dev/null | head -n 1)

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
echo "  All artifact checks OK — ${ALLELE_TAG} models ready"
echo "  Finished:      $(date '+%Y-%m-%d %H:%M:%S')"
exit 0
