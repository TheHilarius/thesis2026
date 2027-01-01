#!/bin/bash
#SBATCH --job-name=assarsson_nsp3
#SBATCH --partition=gpu
#SBATCH --gres=gpu:H100:1
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/netsurfp/assarsson_nsp3_%j.out
#SBATCH --error=logs/netsurfp/assarsson_nsp3_%j.err

# NetSurfP-3.0 Assarsson external-set Slurm wrapper (session 2 of the
# external-validation campaign: handcrafted features for the 34 unique
# vaccinia proteins of df_assarsson.csv).
#
# Modeled on run_nsp3_a0101_slurm.sh (the proven wrapper pattern), with
# the ENV UPDATE proven by nsp3_supply_v3.sh (Dec-29): the legacy ENTER
# conda env nsp3_gpu was deleted in the Dec-28 home cleanup, so the run
# uses the repo env_esmc6b venv (torch 2.11.0+cu130) via the runner's
# NSP3_PYTHON override. GPU type PINNED to H100: cu130 wheels carry no
# sm_89 (L40S) kernel image — same class of pin as the old cu121/L40S
# rule, inverted for the new torch build.
#
# Input fasta is built from df_assarsson.csv's own `sequence` column
# (one-off python -> data/raw/fasta/assarsson_proteins.fasta) so residue
# numbering is alignment-exact with the table coordinates;
# nsp3_clean_fasta.sh applies the training-identical 130-5000 aa filter
# (filtered proteins get NA structural features downstream + ledger —
# training convention).
#
# Usage (submit from repo root, after nsp3_clean_fasta.sh assarsson +
# prepare_nsp3_batches.sh assarsson):
#   sbatch src/run/run_nsp3_assarsson_slurm.sh
#
# Inputs:
#   data/raw/fasta/assarsson_nsp3_batches/*batch_*.fasta  (1 batch, 33 seqs)
# Outputs:
#   data/processed/nsp3/assarsson_batch_*/  (per-protein CSVs, shared nsp3
#                                            root, assarsson-prefixed dirs)
#   logs/netsurfp/assarsson_nsp3_<jobid>.out/.err  (receipts)
#
# Resume-safe: the runner skips batches whose output dir already has CSVs.

set -uo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

mkdir -p logs/netsurfp data/processed/nsp3

export PYTHONPATH=/home/projects1/thesis_s204692_s204581/thesis2026/env_nsp3_supply/lib/python3.13/site-packages:/home/projects1/thesis_s204692_s204581/thesis2026/env_esmc6b/lib/python3.13/site-packages
export NSP3_PYTHON=/home/projects1/thesis_s204692_s204581/thesis2026/env_nsp3_supply/bin/python

# ── Receipt header ───────────────────────────────────────────────────────────
echo "=== NetSurfP-3.0 assarsson — Slurm receipt ==="
echo "  Job ID:        ${SLURM_JOB_ID:-unknown}"
echo "  Node:          ${SLURMD_NODENAME:-unknown}"
echo "  GPU:           $(nvidia-smi -L 2>/dev/null | head -1 || echo 'nvidia-smi unavailable')"
echo "  Submit dir:    ${SLURM_SUBMIT_DIR:-$(pwd)}"
echo "  Started:       $(date '+%Y-%m-%d %H:%M:%S')"
echo "  Model:         ${NSP3_DIR:-/home/projects1/thesis_s204692_s204581/NetSurfP-3.0_standalone}/models/nsp3.pth"
echo "  Python:        ${NSP3_PYTHON}"
echo ""

# ── Run ─────────────────────────────────────────────────────────────────────
bash src/tools/netsurfp/run_netsurfp3.sh data/raw/fasta/assarsson_nsp3_batches

# ── Verify + receipt footer ──────────────────────────────────────────────────
EXPECTED=$(ls data/raw/fasta/assarsson_nsp3_batches/*batch_*.fasta 2>/dev/null | wc -l)
DONE=0
MISSING=""
for f in data/raw/fasta/assarsson_nsp3_batches/*batch_*.fasta; do
    batch=$(basename "$f" .fasta)
    if [ -d "data/processed/nsp3/${batch}" ] && \
       [ "$(ls data/processed/nsp3/${batch}/*.csv 2>/dev/null | wc -l)" -gt 0 ]; then
        DONE=$((DONE + 1))
    else
        MISSING="${MISSING} ${batch}"
    fi
done

echo ""
echo "=== Receipt footer ==="
echo "  Finished:      $(date '+%Y-%m-%d %H:%M:%S')"
echo "  Batches found: ${EXPECTED}"
echo "  With CSVs:     ${DONE}"
if [ "${DONE}" -lt "${EXPECTED}" ]; then
    echo "  Status:        INCOMPLETE — missing:${MISSING}"
    echo "  (resubmit this same script; completed batches are skipped)"
    exit 1
fi
echo "  Status:        OK — all ${EXPECTED} batches have CSVs"
exit 0
