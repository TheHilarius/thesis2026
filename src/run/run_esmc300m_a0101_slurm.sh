#!/bin/bash
#SBATCH --job-name=a0101_esmc300m
#SBATCH --partition=gpu
#SBATCH --gres=gpu:L40S:1
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/embeddings/a0101_esmc300m_padtoken_%j.out
#SBATCH --error=logs/embeddings/a0101_esmc300m_padtoken_%j.err

# ESM-C 300M pad-token raw H5 — HLA-A*01:01 Slurm wrapper
# (Stage C, step 12 of the a0101 rerun; docs/hla_a0101_run_recipe.md)
#
# Produces the ONE raw embedding the external-validation go-to arm needs:
#   key esmc300m_win_padtoken ->
#   data/processed/hla_a0101/embeddings/esmc300m_context_embeddings_padtoken.h5
#   (4,634 windows x 29 x 960, pad-token mode)
#
# GPU pin: L40S. env_esmc_server is torch 2.11.0+cu130 (verified 2026-11-30)
# — cu130 HAS kernels for L40S (sm_89) and Blackwell (sm_100), so unlike the
# cu121 NSP3 env any node type is safe here; L40S is pinned deliberately for
# queue availability + receipt consistency with the NSP3 runs. Never plain
# gpu:1 — an unpinned node type would drift between receipts.
#
# Input contract: the canonical a0101 df is a 19-mer (FLANK_SIZE=5) and the
# embed tool hard-requires a 29-mer full_context, so it runs on a STAGING CSV
# rebuilt at flank 10 with src/tools/esm/build_context_csv.py (same rows,
# same order, same RangeIndex — row_indices in the raw H5 therefore align
# 1:1 with df_all.csv for 03_prepare_embeddings). df_all.csv is untouched.
# The pad-token FASTA is THIS allele's (src/tools/esm/build_pad_token_fasta.py)
# — NOT the legacy 0201 data/processed/positives_clean_padded.fasta, which
# the tool would otherwise silently reuse (wrong pad counts / isoform-drift
# risk for shared proteins).
#
# Usage (submit from repo root, after build_context_csv.py +
# build_pad_token_fasta.py):
#   sbatch src/run/run_esmc300m_a0101_slurm.sh
#
# Not resume-safe: the embed tool refuses to overwrite an existing H5 —
# delete the raw H5 first to redo.

set -uo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

PY=env_esmc_server/bin/python
CSV=data/processed/hla_a0101/df_all_win29.csv
FASTA=data/processed/hla_a0101/a0101_padtoken_padded.fasta
OUT_DIR=data/processed/hla_a0101/embeddings
OUT_H5=${OUT_DIR}/esmc300m_context_embeddings_padtoken.h5
EXPECT_ROWS=4634

mkdir -p logs/embeddings "${OUT_DIR}"

# ── Receipt header ───────────────────────────────────────────────────────────
TORCH_VER=$(${PY} -c "import torch; print(torch.__version__, 'cuda', torch.version.cuda)" 2>/dev/null || echo "torch import FAILED")
CSV_ROWS=$(($(wc -l < "${CSV}" 2>/dev/null || echo 1) - 1))
FASTA_N=$(grep -c '^>' "${FASTA}" 2>/dev/null || echo 0)
echo "=== ESM-C 300M pad-token a0101 — Slurm receipt ==="
echo "  Job ID:        ${SLURM_JOB_ID:-unknown}"
echo "  Node:          ${SLURMD_NODENAME:-unknown}"
echo "  GPU:           $(nvidia-smi -L 2>/dev/null | head -1 || echo 'nvidia-smi unavailable')"
echo "  Torch:         ${TORCH_VER}"
echo "  Submit dir:    ${SLURM_SUBMIT_DIR:-$(pwd)}"
echo "  Model:         esmc_300m (d_model 960), modes=pad_token"
echo "  Input CSV:     ${CSV} (${CSV_ROWS} rows)"
echo "  Pad FASTA:     ${FASTA} (${FASTA_N} pad-needing proteins)"
echo "  Output H5:     ${OUT_H5}"
echo "  Started:       $(date '+%Y-%m-%d %H:%M:%S')"
echo ""

# ── Pre-checks ───────────────────────────────────────────────────────────────
if [ ! -f "${CSV}" ]; then
    echo "FATAL: ${CSV} not found — run first:"
    echo "  ${PY} src/tools/esm/build_context_csv.py \\"
    echo "      --csv data/processed/hla_a0101/df_all.csv \\"
    echo "      --out-csv ${CSV} --flank-size 10 --expect-window 29"
    exit 1
fi
if [ "${CSV_ROWS}" -ne "${EXPECT_ROWS}" ]; then
    echo "FATAL: ${CSV} has ${CSV_ROWS} rows, expected ${EXPECT_ROWS}."
    exit 1
fi
if [ ! -f "${FASTA}" ]; then
    echo "FATAL: ${FASTA} not found — run first:"
    echo "  ${PY} src/tools/esm/build_pad_token_fasta.py \\"
    echo "      --csv ${CSV} --out-fasta ${FASTA}"
    exit 1
fi
if [ -f "${OUT_H5}" ]; then
    echo "FATAL: ${OUT_H5} exists — the embed tool will not overwrite."
    echo "  Delete it first if this is a deliberate redo."
    exit 1
fi

# ── Run ───────────────────────────────────────────────────────────────────────
"${PY}" src/tools/esm/embed_peptides_esmc.py \
    --model esmc_300m \
    --modes pad_token \
    --csv "${CSV}" \
    --pad-token-fasta "${FASTA}" \
    --out-dir "${OUT_DIR}"
RC=$?

# ── Verify + receipt footer ──────────────────────────────────────────────────
VERIFY=$("${PY}" - "$OUT_H5" "$EXPECT_ROWS" <<'PYEOF'
import sys
import h5py
import numpy as np

path, expect_rows = sys.argv[1], int(sys.argv[2])
try:
    with h5py.File(path, "r") as f:
        w = f["window_embeddings"]
        shape = w.shape
        pad_rows = int((f["pad_mask"][:].astype(bool)).any(axis=1).sum())
        fallback = int(f["fallback_flag"][:].sum())
        ri = f["row_indices"][:]
        ri_ok = ri.shape == (expect_rows,) and bool(
            (ri == np.arange(expect_rows)).all())
        ok = (shape == (expect_rows, 29, 960)) and ri_ok
        print(f"  H5:            {path}")
        print(f"  windows:       {shape} (expected ({expect_rows}, 29, 960))")
        print(f"  padded rows:   {pad_rows}")
        print(f"  fallback rows: {fallback}")
        print(f"  row_indices:   {'OK (0..%d)' % (expect_rows - 1) if ri_ok else 'MISMATCH'}")
        sys.exit(0 if ok else 1)
except Exception as e:
    print(f"  H5 verify FAILED: {e}")
    sys.exit(1)
PYEOF
)
VRC=$?

echo ""
echo "=== Receipt footer ==="
echo "  Torch:         ${TORCH_VER}"
echo "  Finished:      $(date '+%Y-%m-%d %H:%M:%S')"
echo "${VERIFY}"
if [ "${RC}" -ne 0 ]; then
    echo "  Status:        FAILED — embed tool exit code ${RC}"
    exit 1
fi
if [ "${VRC}" -ne 0 ]; then
    echo "  Status:        INCOMPLETE — H5 verification failed"
    exit 1
fi
echo "  Status:        OK — raw H5 verified (${EXPECT_ROWS} x 29 x 960)"
exit 0
