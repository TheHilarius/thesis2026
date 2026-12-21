#!/bin/bash
#SBATCH --job-name=assarsson_esmc6b
#SBATCH --partition=gpu
#SBATCH --gres=gpu:L40S:1
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/embeddings/assarsson_esmc6b_padtoken_%j.out
#SBATCH --error=logs/embeddings/assarsson_esmc6b_padtoken_%j.err

# ESM-C 6B pad-token raw H5 — Assarsson external 9-mer set (73 rows).
# Worker session 1 of the Assarsson external-validation campaign; mirrors
# run_esmc300m_a0101_slurm.sh (Stage C step 12 precedent).
#
# Produces the ONE raw embedding the three locked 6B consumers need:
#   key esmc6b_win_padtoken ->
#   data/processed/embeddings_assarsson/esmc6b_context_embeddings_padtoken.h5
#   (73 windows x 29 x 2560, pad-token mode)
#
# ENV: env_esmc6b (esm 3.4.1.post1, torch 2.11.0+cu130). NOT env_esmc_server
# (esm 3.4.0): embed_peptides_esmc6b.py imports the native EsmcForMaskedLM
# API and cannot run there; env_esmc_server stays frozen for the 300m/600m
# reproductions. cu130 has kernels for L40S (sm_89) and Blackwell, so any
# node type is safe; L40S is pinned deliberately for receipt consistency
# with the a0101/NSP3 precedent. Never plain gpu:1 — node-type drift
# between receipts.
#
# Input contract: data/processed/df_assarsson_9mer.csv is the 19-mer
# (FLANK_SIZE=5) working subset; the embed tool hard-requires a 29-char
# full_context, so it runs on the STAGING CSV rebuilt at flank 10
# (src/tools/esm/build_context_csv.py — same 73 rows, same order, same
# RangeIndex, so row_indices in the raw H5 align 1:1 with
# df_assarsson_9mer.csv for prepare_assarsson_9mer_h5.py). The base tables
# (df_assarsson.csv, 104 rows incl. the 31 parked 10-mers) are untouched.
# The pad-token FASTA is THIS dataset's (build_pad_token_fasta.py) — NOT
# the legacy 0201 data/processed/positives_clean_padded.fasta, which the
# tool would otherwise silently reuse (wrong pad counts / isoform drift).
#
# Usage (submit from repo root, after build_context_csv.py +
# build_pad_token_fasta.py):
#   sbatch src/run/run_esmc6b_assarsson_slurm.sh
#
# Not resume-safe: the embed tool refuses to overwrite an existing H5 —
# delete the raw H5 first to redo.

set -uo pipefail

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

# SOP: single-GPU isolation (without this PyTorch can span all GPUs)
export CUDA_VISIBLE_DEVICES=0
export PYTHONUNBUFFERED=1

PY=env_esmc6b/bin/python
CSV=data/processed/df_assarsson_9mer_win29.csv
FASTA=data/processed/embeddings_assarsson/assarsson_padtoken_padded.fasta
OUT_DIR=data/processed/embeddings_assarsson
OUT_H5=${OUT_DIR}/esmc6b_context_embeddings_padtoken.h5
EXPECT_ROWS=73
EMB_DIM=2560

mkdir -p logs/embeddings "${OUT_DIR}"

# ── Receipt header ───────────────────────────────────────────────────────────
TORCH_VER=$(${PY} -c "import torch; print(torch.__version__, 'cuda', torch.version.cuda)" 2>/dev/null || echo "torch import FAILED")
CSV_ROWS=$(($(wc -l < "${CSV}" 2>/dev/null || echo 1) - 1))
FASTA_N=$(grep -c '^>' "${FASTA}" 2>/dev/null || echo 0)
echo "=== ESM-C 6B pad-token Assarsson 9mer — Slurm receipt ==="
echo "  Job ID:        ${SLURM_JOB_ID:-unknown}"
echo "  Node:          ${SLURMD_NODENAME:-unknown}"
echo "  GPU:           $(nvidia-smi -L 2>/dev/null | head -1 || echo 'nvidia-smi unavailable')"
echo "  Torch:         ${TORCH_VER}"
echo "  Submit dir:    ${SLURM_SUBMIT_DIR:-$(pwd)}"
echo "  Model:         esmc_6b (biohub/ESMC-6B, d_model ${EMB_DIM}), modes=pad_token"
echo "  Input CSV:     ${CSV} (${CSV_ROWS} rows, 29-char full_context staging)"
echo "  Pad FASTA:     ${FASTA} (${FASTA_N} pad-needing proteins)"
echo "  Output H5:     ${OUT_H5}"
echo "  Started:       $(date '+%Y-%m-%d %H:%M:%S')"
echo ""

# ── Pre-checks ───────────────────────────────────────────────────────────────
if [ ! -f "${CSV}" ]; then
    echo "FATAL: ${CSV} not found — run first:"
    echo "  ${PY} src/tools/esm/build_context_csv.py \\"
    echo "      --csv data/processed/df_assarsson_9mer.csv \\"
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
"${PY}" src/tools/esm/embed_peptides_esmc6b.py \
    --modes pad_token \
    --csv "${CSV}" \
    --pad-token-fasta "${FASTA}" \
    --out-dir "${OUT_DIR}"
RC=$?

# ── Verify + receipt footer ──────────────────────────────────────────────────
VERIFY=$("${PY}" - "${OUT_H5}" "${EXPECT_ROWS}" "${EMB_DIM}" <<'PYEOF'
import sys
import h5py
import numpy as np

path, expect_rows, emb_dim = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
try:
    with h5py.File(path, "r") as f:
        w = f["window_embeddings"]
        shape = w.shape
        pad_rows = int((f["pad_mask"][:].astype(bool)).any(axis=1).sum())
        fallback = int(f["fallback_flag"][:].sum())
        ri = f["row_indices"][:]
        ri_ok = ri.shape == (expect_rows,) and bool(
            (ri == np.arange(expect_rows)).all())
        pad_mode = f.attrs.get("pad_mode", "?")
        if isinstance(pad_mode, bytes):
            pad_mode = pad_mode.decode()
        ok = (shape == (expect_rows, 29, emb_dim)) and ri_ok and fallback == 0
        print(f"  H5:            {path}")
        print(f"  windows:       {shape} (expected ({expect_rows}, 29, {emb_dim}))")
        print(f"  padded rows:   {pad_rows}")
        print(f"  fallback rows: {fallback}")
        print(f"  pad_mode:      {pad_mode}")
        print(f"  row_indices:   {'OK (0..%d)' % (expect_rows - 1) if ri_ok else 'MISMATCH'}")
        sys.exit(0 if ok else 1)
except Exception as e:
    print(f"  H5 verify FAILED: {e}")
    sys.exit(1)
PYEOF
)
VRC=$?

# ── Bit-exact spot-check: re-embed 3 proteins, compare to the raw H5 ────────
# Same env + same pinned GPU type + same single-sequence code path ->
# run-to-run determinism expected; any mismatch fails the job loudly.
SPOT=$("${PY}" - "${OUT_H5}" "${CSV}" "${FASTA}" <<'PYEOF'
import sys
from pathlib import Path

sys.path.insert(0, "src/tools/esm")
import numpy as np
import pandas as pd
import torch
import h5py
import embed_peptides_esmc6b as E

raw_path, csv_path, fasta_path = sys.argv[1:4]
df = pd.read_csv(csv_path)
fasta_map = E.read_fasta(Path(fasta_path))

with h5py.File(raw_path, "r") as f:
    H5W = f["window_embeddings"][:]
    H5M = f["pad_mask"][:].astype(bool)

device = torch.device("cuda")
model, tokenizer = E.load_model(device)
pad_token_id = tokenizer.pad_token_id

pad_prots = list(fasta_map.keys())
others = [u for u in df["uniprot_id"].unique() if u not in fasta_map]
chosen = (pad_prots[:1] + others[:2])[:3]
if not chosen:
    chosen = df["uniprot_id"].unique()[:3].tolist()
print(f"  spot-check proteins: {chosen}")

groups = df.groupby("uniprot_id").indices
n_checked, mismatch = 0, 0
for prot in chosen:
    idxs = groups[prot]
    prot_seq = str(df.iloc[idxs[0]]["sequence"])
    L = len(prot_seq)
    emb_full = E.embed_full_protein(model, tokenizer, prot_seq, device)
    if prot in fasta_map:
        emb_padded, n_left = E.embed_padded_protein(
            model, tokenizer, fasta_map[prot], pad_token_id, device)
    else:
        emb_padded, n_left = emb_full, 0
    for ridx in idxs:
        row = df.iloc[ridx]
        s0, _ = E.span_0idx(row)
        win_start = s0 - 10
        w, pm = E.extract_pad_window(emb_padded, win_start, n_left, L)
        same = (np.array_equal(w, H5W[ridx])
                and np.array_equal(pm, H5M[ridx]))
        n_checked += 1
        if not same:
            mismatch += 1
            diff = float(np.abs(
                w.astype(np.float32) - H5W[ridx]).max())
            print(f"  MISMATCH row {ridx} ({prot}): max|dw|={diff:.3e}")
print(f"  spot-check rows: {n_checked} over {len(chosen)} proteins; "
      f"mismatches: {mismatch}")
sys.exit(1 if mismatch else 0)
PYEOF
)
SRC=$?

echo ""
echo "=== Receipt footer ==="
echo "  Torch:         ${TORCH_VER}"
echo "  Finished:      $(date '+%Y-%m-%d %H:%M:%S')"
echo "${VERIFY}"
echo "${SPOT}"
if [ "${RC}" -ne 0 ]; then
    echo "  Status:        FAILED — embed tool exit code ${RC}"
    exit 1
fi
if [ "${VRC}" -ne 0 ]; then
    echo "  Status:        INCOMPLETE — H5 verification failed"
    exit 1
fi
if [ "${SRC}" -ne 0 ]; then
    echo "  Status:        INCOMPLETE — bit-exact spot-check failed"
    exit 1
fi
echo "  Status:        OK — raw H5 verified (${EXPECT_ROWS} x 29 x ${EMB_DIM}) + bit-exact spot-check passed"
exit 0
