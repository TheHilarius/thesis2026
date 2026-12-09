#!/bin/bash
# run_feature_importance_h6.sh — XGB feature importance for the four
# canonical h6 arms (53_xgb_feature_importance.py): pre/post-Optuna x
# blosum50 / blosum50+handcrafted. Real split first (this job); the
# 1M-binder TreeSHAP pass is run separately afterwards, e.g.:
#   python src/investigation/53_xgb_feature_importance.py \
#     --arm blosum_def --fake-binders --fake-n 100000
#   python src/investigation/53_xgb_feature_importance.py \
#     --arm blosum_tuned --fake-binders --fake-n 100000
#
# Submit (hub2, repo root):
#   sbatch src/run/run_feature_importance_h6.sh
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=runs/xgb_feature_importance/logs/%x_%j.out
set -euo pipefail
cd /home/projects/thesis_s204692_s204581/thesis2026
source env_esmc_server/bin/activate
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1   # fork-Pool does the parallelism; OMP pool + fork = deadlock
mkdir -p runs/xgb_feature_importance/logs
JOBS=${FI_JOBS:-8}

for ARM in blosum_def blosum_tuned hc_def hc_tuned; do
  echo "============================================================"
  echo "ARM: ${ARM}"
  echo "============================================================"
  python src/investigation/53_xgb_feature_importance.py --arm "${ARM}" \
    --jobs "${JOBS}"
done
echo "DONE all four arms -> runs/xgb_feature_importance/<arm>/{results,plots}"
