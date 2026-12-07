#!/bin/bash
# run_xgb_optuna_slurm.sh — Optuna tuning campaign for the thesis XGB model.
#
# Locked plan (engram #420): blosum50 flat on flank5_rmdup, objective =
# 6-bucket mean AUC-ROC, fixed lr=0.1/n_estimators=1000, no early stopping,
# TPE seed 42, 100 trials split across TWO parallel 8-CPU jobs sharing one
# SQLite study, then a low-LR polish job (4 candidates) chained with
# --dependency=afterok.
#
# 2026-12-07: emb arms (6B dimselect) + canon pinning. --features
# emb_esmc6b_win_padtoken --pca-mode dimselect --top-n 1437 mirrors 04's
# featurization (fold-nested per-dim screening per bucket, cached under the
# arm's screening/). THESIS_VARIANT + THESIS_SPLIT are PINNED in every job
# (config defaults flipped once mid-campaign and poisoned runs silently).
# Sizing: a 6-bucket trial at n_estimators=1000 on the 6B dimselect matrix
# costs ~7.5 h — cap the tree budget with --max-n-est and/or run fewer
# trials; trials are SQLite-atomic, a wall-clock timeout only loses the
# in-flight trial.
#
# Submit (interactive shell, repo root on the server):
#   bash src/run/run_xgb_optuna_slurm.sh --submit
#   bash src/run/run_xgb_optuna_slurm.sh --submit --features handcrafted_blosum50
#   bash src/run/run_xgb_optuna_slurm.sh --submit --smoke            # wiring check
#   bash src/run/run_xgb_optuna_slurm.sh --submit --smoke --features emb_esmc6b_win_padtoken \
#       --pca-mode dimselect --top-n 1437 --smoke-hours 4
#   bash src/run/run_xgb_optuna_slurm.sh --submit --features emb_esmc6b_win_padtoken \
#       --pca-mode dimselect --top-n 1437 --full --skip-polish \
#       --screen-cache-dir runs/dimselect_flank5_6b_rmdup_h6/screening \
#       --max-n-est 800 --trials-per-job 15 --hours 48 --cpus 12 --mem 48G
# Options: --features F (FEATURE_SETS key; default blosum50; each arm gets
#          its own runs/xgb_optuna_<features>/ dir + study, so trials never
#          mix)  --trials-per-job 50  --hours 8  --polish-hours 3
#          --variant V (default flank5_rmdup)  --split CSV (default the
#          h6_pepcut1 canon)  --pca-mode flat|flat_raw|dimselect  --top-n N
#          --screen-cache-dir DIR  --max-n-est N  --cpus 8  --mem 16G
#          --smoke-hours 1  --skip-polish  --full (9-param joint space)
# Monitor: squeue -u \$USER -n xgb_opt
#
# Results land in runs/xgb_optuna/ (study.db, trials_tuned.csv,
# best_params_tuned.json, polish_results.json, best_params.json).
#SBATCH --job-name=xgb_opt
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
set -euo pipefail

REPO=/home/projects/thesis_s204692_s204581/thesis2026
CANON_SPLIT=data/processed/df_all_with_folds_flank5_rmdup_updated_h6_pepcut1.csv

# ── submitter mode ──
if [[ "${1:-}" == "--submit" ]]; then
    shift
    TRIALS_PER_JOB="50"
    HOURS="8"
    POLISH_HOURS="3"
    SMOKE_HOURS="1"
    FEATURES="blosum50"
    FULL="0"
    SMOKE="0"
    SKIP_POLISH="0"
    VARIANT="flank5_rmdup"
    SPLIT="$CANON_SPLIT"
    PCA_MODE="flat"
    TOP_N=""
    SCREEN_CACHE_DIR=""
    MAX_N_EST=""
    CPUS="8"
    MEM="16G"
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --trials-per-job)   TRIALS_PER_JOB="$2"; shift 2 ;;
            --hours)           HOURS="$2"; shift 2 ;;
            --polish-hours)    POLISH_HOURS="$2"; shift 2 ;;
            --smoke-hours)     SMOKE_HOURS="$2"; shift 2 ;;
            --features)        FEATURES="$2"; shift 2 ;;
            --variant)         VARIANT="$2"; shift 2 ;;
            --split)           SPLIT="$2"; shift 2 ;;
            --pca-mode)        PCA_MODE="$2"; shift 2 ;;
            --top-n)           TOP_N="$2"; shift 2 ;;
            --screen-cache-dir) SCREEN_CACHE_DIR="$2"; shift 2 ;;
            --max-n-est)       MAX_N_EST="$2"; shift 2 ;;
            --cpus)            CPUS="$2"; shift 2 ;;
            --mem)             MEM="$2"; shift 2 ;;
            --full)            FULL="1"; shift ;;
            --smoke)           SMOKE="1"; shift ;;
            --skip-polish)     SKIP_POLISH="1"; shift ;;
            *) echo "unknown arg $1" >&2; exit 1 ;;
        esac
    done
    # blosum50 keeps the original campaign dir; other arms get their own
    if [[ "$FEATURES" == "blosum50" ]]; then
        OUT_ROOT="runs/xgb_optuna"; SUFFIX=""
    else
        OUT_ROOT="runs/xgb_optuna_${FEATURES}"; SUFFIX="_${FEATURES}"
    fi
    FSUF=""
    if [[ "$FULL" == "1" ]]; then FSUF="_full"; fi
    mkdir -p "$OUT_ROOT"/{logs/slurm,plots}

    ENVBASE="FEATURES=$FEATURES,FULL=$FULL,VARIANT=$VARIANT,SPLIT=$SPLIT,PCA_MODE=$PCA_MODE,TOP_N=$TOP_N,SCREEN_CACHE_DIR=$SCREEN_CACHE_DIR,MAX_N_EST=$MAX_N_EST,SCREEN_JOBS=$CPUS"

    if [[ "$SMOKE" == "1" ]]; then
        echo "smoke: 2 trials, 100 trees, 2 buckets -> $OUT_ROOT (study_smoke)"
        echo "pin: variant=${VARIANT} split=${SPLIT} pca-mode=${PCA_MODE}${TOP_N:+ top-n=${TOP_N}}"
        sbatch --job-name="xgb_opt_smoke${SUFFIX}${FSUF}" \
            --cpus-per-task="$CPUS" --mem="$MEM" \
            --time="${SMOKE_HOURS}:00:00" \
            --output="$OUT_ROOT/logs/slurm/smoke${FSUF}_%j.out" \
            --error="$OUT_ROOT/logs/slurm/smoke${FSUF}_%j.err" \
            --export=ALL,MODE=smoke,"$ENVBASE" \
            "$0"
        echo "submitted smoke; monitor: squeue -u \$USER -n xgb_opt"
        exit 0
    fi

    echo "arm: ${FEATURES}${FSUF:+ (full 9-param space)} -> $OUT_ROOT (${TRIALS_PER_JOB} trials x 2 jobs${SKIP_POLISH:+, no polish})"
    echo "pin: variant=${VARIANT} split=${SPLIT} pca-mode=${PCA_MODE}${TOP_N:+ top-n=${TOP_N}}${MAX_N_EST:+ max-n=${MAX_N_EST}}"
    JOB_A=$(sbatch --job-name="xgb_opt_a${SUFFIX}${FSUF}" \
        --cpus-per-task="$CPUS" --mem="$MEM" \
        --time="${HOURS}:00:00" \
        --output="$OUT_ROOT/logs/slurm/tune_a${FSUF}_%j.out" \
        --error="$OUT_ROOT/logs/slurm/tune_a${FSUF}_%j.err" \
        --export=ALL,MODE=tune,TRIALS="$TRIALS_PER_JOB",SEED=42,"$ENVBASE" \
        "$0" | awk '{print $4}')
    echo "tune job B: ${TRIALS_PER_JOB} trials, seed 143"
    JOB_B=$(sbatch --job-name="xgb_opt_b${SUFFIX}${FSUF}" \
        --cpus-per-task="$CPUS" --mem="$MEM" \
        --time="${HOURS}:00:00" \
        --output="$OUT_ROOT/logs/slurm/tune_b${FSUF}_%j.out" \
        --error="$OUT_ROOT/logs/slurm/tune_b${FSUF}_%j.err" \
        --export=ALL,MODE=tune,TRIALS="$TRIALS_PER_JOB",SEED=143,"$ENVBASE" \
        "$0" | awk '{print $4}')
    if [[ "$SKIP_POLISH" == "1" ]]; then
        echo "polish skipped (--skip-polish; emb arms: polish candidates at lr 0.01-0.02 / n 3000-5000 would dwarf the search)"
        echo "submitted A=$JOB_A B=$JOB_B; monitor: squeue -u \$USER -n xgb_opt"
        exit 0
    fi
    echo "polish job (waits for $JOB_A and $JOB_B)"
    sbatch --job-name="xgb_opt_p${SUFFIX}${FSUF}" \
        --cpus-per-task="$CPUS" --mem="$MEM" \
        --time="${POLISH_HOURS}:00:00" \
        --output="$OUT_ROOT/logs/slurm/polish${FSUF}_%j.out" \
        --error="$OUT_ROOT/logs/slurm/polish${FSUF}_%j.err" \
        --export=ALL,MODE=polish,"$ENVBASE" \
        --dependency="afterok:${JOB_A}:${JOB_B}" "$0"
    echo "submitted A=$JOB_A B=$JOB_B + polish; monitor: squeue -u \$USER -n xgb_opt"
    exit 0
fi

# ── worker mode (under SLURM) ──
: "${MODE:?MODE env missing}"   # tune | polish | smoke
FEATURES="${FEATURES:-blosum50}"
FULL="${FULL:-0}"
VARIANT="${VARIANT:-flank5_rmdup}"
SPLIT="${SPLIT:-$CANON_SPLIT}"
PCA_MODE="${PCA_MODE:-flat}"
TOP_N="${TOP_N:-}"
SCREEN_CACHE_DIR="${SCREEN_CACHE_DIR:-}"
MAX_N_EST="${MAX_N_EST:-}"
SCREEN_JOBS="${SCREEN_JOBS:-8}"
EXTRA=""
if [[ "$FULL" == "1" ]]; then EXTRA="--full-space"; fi

cd "$REPO"
. env_esmc_server/bin/activate
export PYTHONUNBUFFERED=1
# Canon pin (belt + braces): THESIS_VARIANT selects the row set + prepared
# H5 suffix; THESIS_SPLIT pins the fold CSV even if config defaults flip.
export THESIS_VARIANT="$VARIANT"
export THESIS_SPLIT="$SPLIT"

# optuna ships in the venv? if not, install into it (plain pip; --user is
# ILLEGAL inside a virtualenv and killed the first campaign's jobs)
python -c "import optuna" 2>/dev/null || pip install optuna

TUNER="src/investigation/46_xgb_optuna_tune.py"
TUNER_ARGS=(--features "$FEATURES" --pca-mode "$PCA_MODE" --split "$SPLIT"
            --screen-jobs "$SCREEN_JOBS")
if [[ -n "$TOP_N" ]]; then TUNER_ARGS+=(--top-n "$TOP_N"); fi
if [[ -n "$SCREEN_CACHE_DIR" ]]; then TUNER_ARGS+=(--screen-cache-dir "$SCREEN_CACHE_DIR"); fi
if [[ -n "$MAX_N_EST" ]]; then TUNER_ARGS+=(--max-n-estimators "$MAX_N_EST"); fi

if [[ "$MODE" == "smoke" ]]; then
    echo "xgb_optuna SMOKE: arm=${FEATURES} pca=${PCA_MODE} variant=${VARIANT} split=${SPLIT}  ($(date))"
    python "$TUNER" --smoke "${TUNER_ARGS[@]}"
elif [[ "$MODE" == "tune" ]]; then
    : "${TRIALS:?TRIALS env missing}"; : "${SEED:?SEED env missing}"
    echo "xgb_optuna tune: arm=${FEATURES}${EXTRA:+ (full space)} pca=${PCA_MODE}${TOP_N:+ top-n=${TOP_N}} variant=${VARIANT} split=${SPLIT} ${TRIALS} trials, seed ${SEED}  ($(date))"
    python "$TUNER" --trials "$TRIALS" --seed "$SEED" "${TUNER_ARGS[@]}" $EXTRA
elif [[ "$MODE" == "polish" ]]; then
    echo "xgb_optuna polish: arm=${FEATURES}${EXTRA:+ (full space)}  ($(date))"
    python "$TUNER" --polish "${TUNER_ARGS[@]}" $EXTRA
fi
echo "DONE $(date)"
