#!/bin/bash
#SBATCH --job-name=allele_nmpan
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=10
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/netmhcpan_581/allele_nmpan_%j.out
#SBATCH --error=logs/netmhcpan_581/allele_nmpan_%j.err

# Generic per-allele netMHCpan Slurm wrapper (a0101 recipe, parameterized).
# https://docs/hla_a0101_run_recipe.md (Stage A step 4)
#
# Purpose: run the allele-aware netMHCpan batch runner on a compute node
# and leave RECEIPTS: Slurm .out/.err log + per-batch netMHCpan .csv/.txt.
# The version banner netMHCpan writes into every .txt doubles as the
# binary-version record for the thesis methods section (hub1 ctools
# build = NetMHCpan 4.2f).
#
# Usage (submit from repo root, after batching):
#   ALLELE_TAG=hla_a0301 \
#     NMPAN_DIR=$(dirname "$(which netMHCpan)") \
#     sbatch --export=ALL src/run/run_netmhcpan_allele_slurm.sh
# NMPAN_DIR is only needed if netMHCpan is not on the compute node's
# default PATH (batch shells do not source your login-shell PATH).
# Valid tags: hla_a0101 hla_a0202 hla_a0203 hla_a0204 hla_a0205 hla_a0206
#             hla_a0207 hla_a0211 hla_a0301 hla_a2402 hla_a2902 hla_a3001
#
# Inputs:
#   data/raw/fasta/<T>_batches/batch_*.fasta   (src/util/batch_fasta.py, 50/batch;
#                                               T = tag without the hla_ prefix)
# Outputs:
#   data/processed/<ALLELE_TAG>/netmhcpan/<ALLELE_TAG>_batch_*.csv/.txt
#   logs/netmhcpan/allele_nmpan_<jobid>.out/.err   (receipts)
#
# Resume-safe: the runner skips batches whose csv+txt are non-empty, so a
# failed/timed-out job is resubmitted as-is — only missing batches rerun.

set -uo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

# ── Allele resolution ───────────────────────────────────────────────────────
ALLELE_TAG="${ALLELE_TAG:-}"
case "${ALLELE_TAG}" in
    hla_a0101|hla_a0202|hla_a0203|hla_a0204|hla_a0205|hla_a0206|\
    hla_a0207|hla_a0211|hla_a0301|hla_a2402|hla_a2902|hla_a3001|\
    hla_b0702|hla_b0801|hla_b1501|hla_b2705|hla_b4402|hla_b5701) ;;
    *) echo "[FATAL] ALLELE_TAG not set or invalid: '${ALLELE_TAG}'"
       echo "        Resubmit with e.g. ALLELE_TAG=hla_a0301 sbatch --export=ALL $0"
       exit 1 ;;
esac
T="${ALLELE_TAG#hla_}"                       # hla_a0301 -> a0301
NMPAN_ALLELE="HLA-$(tr 'a-z' 'A-Z' <<< "${T:0:1}")${T:1:2}:${T:3:2}"   # -> HLA-A03:01
BATCHES="data/raw/fasta/${T}_batches"
OUTDIR="data/processed/${ALLELE_TAG}/netmhcpan"

# ── netMHCpan binary resolution ──────────────────────────────────────────────
if [ -n "${NMPAN_DIR:-}" ]; then
    export PATH="${NMPAN_DIR}:${PATH}"
fi
if ! command -v netMHCpan >/dev/null 2>&1; then
    echo "[FATAL] netMHCpan not on PATH in this batch shell."
    echo "        On the login shell, find it:  which netMHCpan"
    echo "        Then resubmit with NMPAN_DIR=\$(dirname \$(which netMHCpan)) sbatch --export=ALL"
    exit 1
fi

if [ ! -d "${BATCHES}" ]; then
    echo "[FATAL] batches dir missing: ${BATCHES}"
    echo "        Run batch_fasta.py first (recipe Stage A step 3)."
    exit 1
fi

mkdir -p "${OUTDIR}" logs/netmhcpan_581

# ── Receipt header ───────────────────────────────────────────────────────────
echo "=== netMHCpan ${ALLELE_TAG} — Slurm receipt ==="
echo "  Job ID:        ${SLURM_JOB_ID:-unknown}"
echo "  Node:          ${SLURMD_NODENAME:-unknown}"
echo "  Submit dir:    ${SLURM_SUBMIT_DIR:-$(pwd)}"
echo "  Started:       $(date '+%Y-%m-%d %H:%M:%S')"
echo "  Binary:        $(command -v netMHCpan)"
echo "  Binary info:   $(netMHCpan 2>&1 | head -n 1 || true)"
echo "  Allele:        ${NMPAN_ALLELE}  (-l 9, EL only)"
echo "  Batches dir:   ${BATCHES}"
echo ""

# ── Run ─────────────────────────────────────────────────────────────────────
bash src/tools/netmhcpan/run_netmhcpan_parallel.sh \
    "${BATCHES}" "${OUTDIR}" "${ALLELE_TAG}" 10 "${NMPAN_ALLELE}" 9

# NOTE: the runner exits 0 even if individual batches fail (it prints a
# failed list instead) — so verify outputs explicitly:
EXPECTED=$(ls "${BATCHES}"/batch_*.fasta 2>/dev/null | wc -l)
N_CSV=$(ls "${OUTDIR}"/"${ALLELE_TAG}"_batch_*.csv 2>/dev/null | wc -l)
N_TXT=$(ls "${OUTDIR}"/"${ALLELE_TAG}"_batch_*.txt 2>/dev/null | wc -l)

# ── Receipt footer ───────────────────────────────────────────────────────────
echo ""
echo "=== Receipt footer ==="
echo "  Finished:      $(date '+%Y-%m-%d %H:%M:%S')"
echo "  Batches found: ${EXPECTED}"
echo "  CSV outputs:   ${N_CSV}"
echo "  TXT outputs:   ${N_TXT}"

if [ "${N_CSV}" -lt "${EXPECTED}" ] || [ "${N_TXT}" -lt "${EXPECTED}" ]; then
    echo "  Status:        INCOMPLETE — missing $((EXPECTED - N_CSV)) csv / $((EXPECTED - N_TXT)) txt"
    echo "  (resubmit this same script; completed batches are skipped)"
    exit 1
fi
echo "  Status:        OK — all ${EXPECTED} batches have csv+txt"
exit 0
