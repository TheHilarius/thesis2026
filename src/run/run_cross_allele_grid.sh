#!/bin/bash
#SBATCH --job-name=crossgrid_a02
#SBATCH --partition=all
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=logs/netmhcpan_581/crossgrid_a02_%j.out
#SBATCH --error=logs/netmhcpan_581/crossgrid_a02_%j.err

# A02-family cross-scoring grid (14_predict_external, no retraining):
# every A02 allomorph's default campaign scored on every OTHER A02
# dataset — the cells behind the a02_family_heatmap figure
# (src/investigation/51_cross_allele_heatmap.R) and the A02 block of
# the cross-allele matrix (49_cross_allele_matrix.py).
#
# Grid: donors x targets in {a0201 a0202 a0203 a0204 a0205 a0206
# a0207 a0211}, self-cells skipped (14 refuses self-score; the
# diagonal comes from home CV via 49) = 8x8 - 8 = 56 cells.
#
# Donor conventions:
#   a0201   -> run-tag xgb_blosum50_flat (unprefixed), models in
#              runs/r19_rmdup/h6/models/flat (the h6/def campaign)
#   a02xx   -> run-tag <T>_xgb_blosum50_flat, models in
#              runs/<T>_baseline/models/flat (per-allele campaigns)
#
# Reverse cells (a0201 as TARGET): THESIS_VARIANT=flank5_rmdup is
# PINNED on purpose. 14 reads config.RAW_DATA_PATH, which is
# variant-resolved for the a0201 edition; with the go-forward h6
# default it would look for h6-named RAW/encoding CSVs that do not
# exist. The pinned legacy variant resolves to the EXACT files the
# original 13x13 reverse cells used (foldless RAW view; 14 never
# reads folds) — byte-identical data either way.
#
# Outputs (timestamped by 14 — reruns are additive, nothing clobbers):
#   data/processed/hla_<T>/predictions/<tag>_external_*.json  (forward)
#   data/processed/predictions/<tag>_external_*.json          (reverse)
# Receipts: logs/netmhcpan_581/crossgrid_a02_<jobid>.{out,err}
#
# Audit control: the two rescored a0201<->a0207 cells are
# deterministic replays (same models, same data) — their AUCs must
# match the values already in the 13x13 matrix.
#
# Usage (repo root): sbatch src/run/run_cross_allele_grid.sh

set -uo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

PY=env_esmc_server/bin/python
A02=(a0201 a0202 a0203 a0204 a0205 a0206 a0207 a0211)

donor_tag() { [ "$1" = a0201 ] && echo xgb_blosum50_flat || echo "${1}_xgb_blosum50_flat"; }
donor_dir() { [ "$1" = a0201 ] && echo runs/r19_rmdup/h6/models/flat || echo "runs/${1}_baseline/models/flat"; }

OK=0; FAIL=0
for T in "${A02[@]}"; do          # T = target dataset allele
  for D in "${A02[@]}"; do        # D = donor models allele
    [ "$T" = "$D" ] && continue   # self-cell: 14 refuses it
    TAG=$(donor_tag "$D"); DIR=$(donor_dir "$D")
    echo "=== donor ${D} -> target ${T}  $(date +%T) ==="
    if [ "$T" = a0201 ]; then
      if THESIS_VARIANT=flank5_rmdup "$PY" src/pipeline/python/14_predict_external.py \
           --run-tag "$TAG" --model-dir "$DIR" --model xgb --features blosum50; then
        OK=$((OK+1))
      else
        FAIL=$((FAIL+1)); echo "!!! FAILED cell donor=${D} target=${T}"
      fi
    else
      if THESIS_ALLELE="hla_${T}" "$PY" src/pipeline/python/14_predict_external.py \
           --run-tag "$TAG" --model-dir "$DIR" --model xgb --features blosum50; then
        OK=$((OK+1))
      else
        FAIL=$((FAIL+1)); echo "!!! FAILED cell donor=${D} target=${T}"
      fi
    fi
  done
done

echo "=== grid done: ${OK} ok, ${FAIL} failed (expect 56 ok) ==="
[ "$FAIL" -eq 0 ] || exit 1
