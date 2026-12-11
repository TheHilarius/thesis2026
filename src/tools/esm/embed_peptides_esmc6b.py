#!/usr/bin/env python3
"""Embed fixed 29-residue full_context windows with ESM-C **6B only**.

This is a standalone sibling of ``embed_peptides_esmc.py``. The 300m/600m
script and its environment (``env_esmc_server``) are frozen and must keep
reproducing the finished HDF5 files; this script never imports from it and
targets only the ESM-C 6B checkpoint through a dedicated environment.

Provenance of the raw HDF5s (verified from SLURM accounting and job logs on
hub1): the 300M/600M files were generated under ``env_esmc_server``
(Python 3.13.12, torch 2.11.0, esm 3.4.0) — 600M via sbatch jobs 36981
(2026-09-21, zero/impute_boundary/impute_bos_eos) and 41706 (2026-09-23,
pad_token rerun), 300M via job 63675 (2026-10-07). The 6B files were
generated under ``env_esmc6b`` (Python 3.13.12, torch 2.11.0, esm
3.4.1.post1) via sbatch job 83833 (2026-10-13/14).

Both envs share Python 3.13.12 / torch 2.11.0 and differ only in the
``esm`` package (3.4.0 vs 3.4.1.post1). The dedicated ``env_esmc6b`` keeps
``env_esmc_server`` untouched so the 300m/600m environment can keep
reproducing its finished HDF5 files.

Four pad-handling modes produce four separate HDF5 files:
  zero              - zero-fill pad positions
  impute_boundary   - repeat nearest boundary residue (leftmost/rightmost real)
  impute_bos_eos    - repeat BOS/<cls> for left pads, EOS/<eos> for right pads
  pad_token         - embed the X-padded protein with <pad> tokens + sequence_id
                      mask, then KEEP the model's <pad> vectors at the pad slots
                      (they are NOT zeroed out)
Default pad-mode = impute_boundary.
Default padded FASTA = data/processed/positives_clean_padded.fasta.

Output names: esmc6b_context_embeddings_<mode>.h5 in --out-dir
(default data/processed/embeddings/). Experiment dirs symlink to that folder.

────────────────────────────────────────────────────────────────────────────
CLIENT API (embed_peptides_esmc.py; esm 3.4.0, env_esmc_server; 300m/600m)
  vs  NATIVE API (this script; esm 3.4.1.post1, env_esmc6b; 6B only)
────────────────────────────────────────────────────────────────────────────
1. Loader
     old: ESMC.from_pretrained("esmc_600m") — in esm 3.4.0 the
          LOCAL_MODEL_REGISTRY entries (esmc_300m/600m/6b) are deprecated
          aliases that forward to EsmcForMaskedLM HF weights; the frozen
          client script only ever targets esmc_300m/esmc_600m.
     new: EsmcForMaskedLM.from_pretrained("biohub/ESMC-6B", device=, dtype=)
          (local HuggingFace weights, safetensors)
2. Forward / embeddings
     old: client.logits(tensor, LogitsConfig(return_embeddings=True)).embeddings
     new: model(input_ids=...).last_hidden_state
     Same semantics: both are the transformer output AFTER the final LayerNorm.
3. Padding mask (CRITICAL for pad_token parity)
     old: bool sequence_id (True=real). Attention uses seq_id_i == seq_id_j, so
          pad<->pad still attends (issue #299 quirk), pad does NOT see real.
     new: integer sequence_id carries chain ids; padding is spelled -1. Attention
          again uses sequence_id_i == sequence_id_j, so int seq_id (0 real /
          -1 pad) reproduces the old pattern. Passing a *bool* sequence_id to the
          native model, or attention_mask alone, gives a different pattern (pad
          queries would read real keys), so this script passes an INT seq_id.
4. Tokenizer
     old: get_esmc_model_tokenizers() / tokenizer.encode(seq, add_special_tokens=True)
     new: EsmcTokenizer() (HF PreTrainedTokenizerFast); same vocab, same
          pad_token_id (=1), always wraps <cls> ... <eos> -> [L+2, D].
5. Environment
     old: env_esmc_server — Python 3.13.12, torch 2.11.0, esm 3.4.0.
     new: env_esmc6b — Python 3.13.12, torch 2.11.0, esm 3.4.1.post1.
     Same Python/torch; only the esm package differs, hence the separate
     env_esmc6b so env_esmc_server stays untouched.

Usage:
    # dry run (validate only, no model load)
    python src/tools/esm/embed_peptides_esmc6b.py --dry-run

    # small debug run
    python src/tools/esm/embed_peptides_esmc6b.py --n-debug 200

    # full run (all 4 modes)
    python src/tools/esm/embed_peptides_esmc6b.py

    # single-mode rerun (e.g. padtoken only)
    python src/tools/esm/embed_peptides_esmc6b.py --modes pad_token
"""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

# New esm (3.4.1) native API — 6B only.
from esm.models.esmc import EsmcForMaskedLM, EsmcTokenizer

# ── Constants ─────────────────────────────────────────────────────────────────
WINDOW_LEN = 29
BOS_EOS_OFFSET = 2  # <cls> + <eos>
# Dataset is locked; convention verified by src/investigation/12_indexing_audit.py
CONVENTION = "1idx_inclusive"
DEFAULT_CSV = "data/processed/df_all.csv"
DEFAULT_PAD_FASTA = "data/processed/positives_clean_padded.fasta"
DEFAULT_OUTDIR = "data/processed/embeddings"
DEFAULT_FALLBACK_WINDOW = 2048

MODEL = "esmc_6b"
HF_REPO = "biohub/ESMC-6B"
OUT_TAG = "esmc6b"
EMB_DIM = 2560


# ── CLI ───────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(
        description="Embed 29-mer full_context with ESM-C 6B (4 pad modes)"
    )
    p.add_argument("--csv", default=DEFAULT_CSV, help="Input CSV")
    p.add_argument("--out-dir", default=DEFAULT_OUTDIR, help="Output directory")
    p.add_argument("--fallback-window", type=int, default=DEFAULT_FALLBACK_WINDOW)
    p.add_argument(
        "--modes",
        default="zero,impute_boundary,impute_bos_eos,pad_token",
        help="Comma-separated modes to run",
    )
    p.add_argument("--pad-token-fasta", default=DEFAULT_PAD_FASTA)
    p.add_argument("--device", default=None, help="Override device (cpu/cuda)")
    p.add_argument("--dry-run", action="store_true", help="Validate inputs only")
    p.add_argument("--n-debug", type=int, default=0, help="Process first N rows only")
    return p.parse_args()


# ── Utilities ─────────────────────────────────────────────────────────────────
def read_fasta(path: Path) -> dict[str, str]:
    """Read FASTA into {header: sequence} dict."""
    dd: dict[str, str] = {}
    cur_h: str | None = None
    cur_seq: list[str] = []
    with open(path) as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line:
                continue
            if line.startswith(">"):
                if cur_h is not None:
                    dd[cur_h] = "".join(cur_seq)
                cur_h = line[1:].strip()
                cur_seq = []
            else:
                cur_seq.append(line.strip())
        if cur_h is not None:
            dd[cur_h] = "".join(cur_seq)
    return dd


def span_0idx(row: pd.Series) -> tuple[int, int]:
    """Return (start_0, end_0_exclusive) for peptide in protein."""
    s, e = int(row["start"]), int(row["end"])
    return (s - 1, e)  # 1idx_inclusive -> 0-indexed half-open


# ── Embedding helpers (6B native API) ─────────────────────────────────────────
def embed_full_protein(
    model, tokenizer, seq: str, device: torch.device
) -> np.ndarray:
    """Full protein embedding. Returns [L+2, D] float32 numpy."""
    enc = tokenizer(seq, return_tensors="pt")
    input_ids = enc["input_ids"].to(device)
    with torch.inference_mode():
        out = model(input_ids=input_ids)
    return out.last_hidden_state[0].float().cpu().numpy()  # [L+2, D]


def embed_padded_protein(
    model, tokenizer, padded_seq: str, pad_token_id: int, device: torch.device
) -> tuple[np.ndarray, int]:
    """Embed padded protein with <pad> tokens + integer sequence_id mask.

    sequence_id: 0 for BOS/real/EOS, -1 for pad slots. The native model turns
    this into ``seq_id_i == seq_id_j`` attention, matching the old bool-mask
    semantics (pad<->pad attends, pad never sees real).

    Returns (emb [L_padded+2, D], n_left) where n_left = leading X count.
    """
    L_padded = len(padded_seq)
    input_ids = tokenizer(padded_seq, return_tensors="pt")["input_ids"].to(device)
    if input_ids.shape[1] != L_padded + 2:
        raise RuntimeError(
            f"Token length {input_ids.shape[1]} != padded_seq len {L_padded} + 2"
        )

    # X pad positions among the residue slots (exclude BOS/EOS).
    pad_mask = torch.tensor(
        [ch in ("X", "x") for ch in padded_seq],
        dtype=torch.bool,
        device=device,
    )
    input_ids = input_ids.clone()
    input_ids[0, 1:-1][pad_mask] = pad_token_id

    # Integer chain id: 0 for real/BOS/EOS, -1 for pads.
    sequence_id = torch.zeros_like(input_ids)
    sequence_id[0, 1:-1][pad_mask] = -1

    with torch.inference_mode():
        out = model(input_ids=input_ids, sequence_id=sequence_id)
    emb = out.last_hidden_state[0].float().cpu().numpy()  # [L_padded+2, D]

    n_left = 0
    for ch in padded_seq:
        if ch in ("X", "x"):
            n_left += 1
        else:
            break

    return emb, n_left


# ── Window builders (zero / impute) — model-agnostic, copied verbatim ─────────
def make_zero_window(emb_full: np.ndarray, win_start: int, L: int):
    """Zero-fill pads. Returns (window [29,D], pad_mask [29])."""
    D = emb_full.shape[1]
    w = np.zeros((WINDOW_LEN, D), dtype=np.float32)
    pm = np.zeros(WINDOW_LEN, dtype=bool)
    for i in range(WINDOW_LEN):
        j = win_start + i
        if 0 <= j < L:
            w[i] = emb_full[j + 1]
        else:
            pm[i] = True
    return w, pm


def make_impute_boundary_window(emb_full: np.ndarray, win_start: int, L: int):
    """Repeat nearest boundary residue. Returns (window [29,D], pad_mask [29])."""
    D = emb_full.shape[1]
    w = np.zeros((WINDOW_LEN, D), dtype=np.float32)
    pm = np.zeros(WINDOW_LEN, dtype=bool)
    valid: list[int] = []
    for i in range(WINDOW_LEN):
        j = win_start + i
        if 0 <= j < L:
            w[i] = emb_full[j + 1]
            valid.append(i)
        else:
            pm[i] = True
    if valid:
        for i in range(valid[0]):
            w[i] = w[valid[0]]
        for i in range(valid[-1] + 1, WINDOW_LEN):
            w[i] = w[valid[-1]]
    return w, pm


def make_impute_bos_eos_window(emb_full: np.ndarray, win_start: int, L: int):
    """BOS for left pads, EOS for right pads. Returns (window [29,D], pad_mask [29])."""
    D = emb_full.shape[1]
    w = np.zeros((WINDOW_LEN, D), dtype=np.float32)
    pm = np.zeros(WINDOW_LEN, dtype=bool)
    for i in range(WINDOW_LEN):
        j = win_start + i
        if j < 0:
            w[i] = emb_full[0]  # BOS / <cls>
            pm[i] = True
        elif j >= L:
            w[i] = emb_full[L + 1]  # EOS / <eos>
            pm[i] = True
        else:
            w[i] = emb_full[j + 1]
    return w, pm


# ── Pad-token window extractor ────────────────────────────────────────────────
def extract_pad_window(
    emb_padded: np.ndarray,
    win_start: int,
    n_left: int,
    L_orig: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract 29-mer from padded-protein embeddings. Returns (window, pad_mask)."""
    D = emb_padded.shape[1]
    L_padded = len(emb_padded) - 2  # subtract BOS/EOS
    w = np.zeros((WINDOW_LEN, D), dtype=np.float32)
    pm = np.zeros(WINDOW_LEN, dtype=bool)
    for i in range(WINDOW_LEN):
        j_orig = win_start + i
        j_padded = j_orig + n_left
        # Read for BOTH real residues and <pad> slots, so pad slots keep their
        # model-derived <pad> vectors instead of being left at 0.0.
        if 0 <= j_padded < L_padded:
            w[i] = emb_padded[j_padded + 1]  # +1 for BOS
        if not (0 <= j_orig < L_orig):
            pm[i] = True
    return w, pm


# ── HDF5 helpers ──────────────────────────────────────────────────────────────
def ensure_datasets(h5f: h5py.File, n_rows: int, emb_dim: int):
    """Create window_embeddings, pad_mask, fallback_flag datasets if missing."""
    if "window_embeddings" in h5f:
        return
    h5f.create_dataset(
        "window_embeddings",
        shape=(n_rows, WINDOW_LEN, emb_dim),
        dtype="float32",
        chunks=(min(64, n_rows), WINDOW_LEN, emb_dim),
        compression="gzip",
        compression_opts=4,
    )
    h5f.create_dataset(
        "pad_mask",
        shape=(n_rows, WINDOW_LEN),
        dtype="uint8",
        compression="gzip",
    )
    h5f.create_dataset(
        "fallback_flag",
        shape=(n_rows,),
        dtype="uint8",
    )
    h5f.attrs["emb_dim"] = emb_dim


# ── Model loading ─────────────────────────────────────────────────────────────
def load_model(device: torch.device):
    """Load ESM-C 6B through the new esm 3.4.1 API.

    # ponytail: single GPU, SDPA, bf16 on CUDA only; no flash-attn / TE / sharding.
    # Add dtype/device_map/attn_implementation args if 6B ever needs sharding.
    """
    dtype = torch.bfloat16 if device.type == "cuda" else None
    model = EsmcForMaskedLM.from_pretrained(HF_REPO, device=device, dtype=dtype)
    model.eval()
    tokenizer = EsmcTokenizer()
    return model, tokenizer


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    outdir = Path(args.out_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    modes = [m.strip() for m in args.modes.split(",")]
    allowed = {"zero", "impute_boundary", "impute_bos_eos", "pad_token"}
    for m in modes:
        if m not in allowed:
            raise SystemExit(f"Unknown mode {m}; allowed: {allowed}")

    out_paths = {
        "zero": outdir / f"{OUT_TAG}_context_embeddings_zeropad.h5",
        "impute_boundary": outdir / f"{OUT_TAG}_context_embeddings_impute_boundary.h5",
        "impute_bos_eos": outdir / f"{OUT_TAG}_context_embeddings_impute_bos_eos.h5",
        "pad_token": outdir / f"{OUT_TAG}_context_embeddings_padtoken.h5",
    }

    # ── check no overwrite (skipped for dry-run validation) ──
    if not args.dry_run:
        for m in modes:
            if out_paths[m].exists():
                raise SystemExit(f"{out_paths[m]} exists; will not overwrite.")

    # ── load CSV ──
    df = pd.read_csv(args.csv)
    required = ["peptide", "uniprot_id", "full_context", "start", "end", "sequence"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SystemExit(f"Missing columns in CSV: {missing}")

    if args.n_debug > 0:
        df = df.iloc[: args.n_debug].reset_index(drop=True)

    # ── validate full_context length ──
    lens = df["full_context"].astype(str).str.len()
    bad_count = (lens != WINDOW_LEN).sum()
    if bad_count > 0:
        bad_idx = df.index[lens != WINDOW_LEN].tolist()[:10]
        raise SystemExit(
            f"{bad_count} rows have full_context != {WINDOW_LEN}. "
            f"Example indices: {bad_idx}"
        )

    groups = df.groupby("uniprot_id").indices  # {uniprot_id: [row idx]}
    n_rows = len(df)

    print(f"  {n_rows} rows, {len(groups)} unique proteins, coord={CONVENTION}")

    # ── load padded FASTA ──
    fasta_map: dict[str, str] = {}
    if "pad_token" in modes:
        fp = Path(args.pad_token_fasta)
        if fp.exists():
            fasta_map = read_fasta(fp)
            print(f"  padded FASTA: {len(fasta_map)} entries from {fp}")
        else:
            print(
                f"  Warning: {fp} not found. "
                f"Will construct padded sequences from n_pad_len/c_pad_len."
            )

    # ── dry run ──
    if args.dry_run:
        print("Dry run OK. Inputs validated.")
        print(f"  modes: {modes}")
        print(f"  model: {MODEL} ({HF_REPO}), expected emb_dim: {EMB_DIM}")
        return

    # ── load model ──
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"  Loading {MODEL} ({HF_REPO}) on {device}...")
    print(f"  Expected emb_dim: {EMB_DIM}")
    model, tokenizer = load_model(device)
    pad_token_id = tokenizer.pad_token_id
    print(f"  pad_token_id={pad_token_id}")

    # ── open HDF5 files ──
    h5s: dict[str, h5py.File] = {}
    for m in modes:
        h5s[m] = h5py.File(out_paths[m], "w")
        h5s[m].create_dataset(
            "peptide",
            data=df["peptide"].astype(str).tolist(),
            dtype=h5py.string_dtype("utf-8"),
        )
        h5s[m].create_dataset(
            "uniprot_id",
            data=df["uniprot_id"].astype(str).tolist(),
            dtype=h5py.string_dtype("utf-8"),
        )
        h5s[m].create_dataset(
            "row_indices", data=df.index.to_numpy(dtype=np.int64)
        )
        h5s[m].attrs["model"] = MODEL
        h5s[m].attrs["hf_repo"] = HF_REPO
        h5s[m].attrs["csv_source"] = str(args.csv)
        h5s[m].attrs["pad_mode"] = m
        h5s[m].attrs["window_len"] = WINDOW_LEN
        h5s[m].attrs["device"] = str(device)

    emb_dim: int | None = None
    stats = {
        m: {"padded_rows": 0, "pad_slots": 0, "fallback": 0}
        for m in modes
    }
    t0 = time.time()
    prot_n = 0

    # ── process proteins ──
    for prot_id, row_idxs in groups.items():
        prot_n += 1
        prot_seq = str(df.iloc[row_idxs[0]]["sequence"])
        L = len(prot_seq)

        # ── full protein embedding (zero / impute modes) ──
        emb_full: np.ndarray | None = None
        try:
            emb_full = embed_full_protein(model, tokenizer, prot_seq, device)
            if emb_full.shape[0] - L != BOS_EOS_OFFSET:
                raise RuntimeError(
                    f"Offset mismatch {prot_id}: "
                    f"emb={emb_full.shape[0]} prot={L}"
                )
        except (RuntimeError, MemoryError) as exc:
            emb_full = None
            print(f"  ⚠ full-protein fail {prot_id} (len={L}): {exc}")

        if emb_full is not None and emb_dim is None:
            emb_dim = int(emb_full.shape[1])
            if emb_dim != EMB_DIM:
                print(
                    f"  WARNING: discovered emb_dim={emb_dim} != "
                    f"expected {EMB_DIM} for {MODEL}"
                )
            for m in modes:
                ensure_datasets(h5s[m], n_rows, emb_dim)

        # ── padded protein embedding (pad_token mode) ──
        emb_padded: np.ndarray | None = None
        n_left = 0
        if "pad_token" in modes:
            padded_seq: str | None = None

            if prot_id in fasta_map:
                padded_seq = fasta_map[prot_id]
            elif "n_pad_len" in df.columns:
                prot_rows = df.loc[row_idxs]
                n_pad_max = int(prot_rows["n_pad_len"].max())
                c_pad_max = int(prot_rows["c_pad_len"].max())
                if n_pad_max > 0 or c_pad_max > 0:
                    padded_seq = "X" * n_pad_max + prot_seq + "X" * c_pad_max

            if padded_seq is not None:
                try:
                    emb_padded, n_left = embed_padded_protein(
                        model, tokenizer, padded_seq, pad_token_id, device
                    )
                    L_padded = len(padded_seq)
                    if emb_padded.shape[0] - L_padded != BOS_EOS_OFFSET:
                        raise RuntimeError(
                            f"Padded offset {prot_id}: "
                            f"emb={emb_padded.shape[0]} padded={L_padded}"
                        )
                except (RuntimeError, MemoryError) as exc:
                    emb_padded = None
                    print(f"  ⚠ padded fail {prot_id}: {exc}")
            elif emb_full is not None:
                # no padding needed for this protein — reuse full-protein embeddings
                emb_padded = emb_full
                n_left = 0

            if emb_padded is not None and emb_dim is None:
                emb_dim = int(emb_padded.shape[1])
                for m in modes:
                    ensure_datasets(h5s[m], n_rows, emb_dim)

        # ── extract windows per peptide ──
        for ridx in row_idxs:
            row = df.iloc[ridx]
            s0, _ = span_0idx(row)  # use start
            win_start = s0 - 10
            fallback = 0

            for m in modes:
                w: np.ndarray
                pm: np.ndarray

                if m == "pad_token":
                    if emb_padded is not None:
                        w, pm = extract_pad_window(
                            emb_padded, win_start, n_left, L
                        )
                    else:
                        # fallback: embed the 29-mer window directly with pads
                        fc = str(row["full_context"])
                        emb_fc, _ = embed_padded_protein(
                            model, tokenizer, fc, pad_token_id, device
                        )
                        w = emb_fc[1:-1].astype(np.float32)
                        pm = np.array(
                            [ch in ("X", "x") for ch in fc], dtype=bool
                        )
                        fallback = 1
                else:
                    if emb_full is not None:
                        if m == "zero":
                            w, pm = make_zero_window(emb_full, win_start, L)
                        elif m == "impute_boundary":
                            w, pm = make_impute_boundary_window(
                                emb_full, win_start, L
                            )
                        elif m == "impute_bos_eos":
                            w, pm = make_impute_bos_eos_window(
                                emb_full, win_start, L
                            )
                    else:
                        # OOM fallback: embed centred window
                        pep_mid = s0 + 4
                        wh = args.fallback_window // 2
                        ws = max(0, pep_mid - wh)
                        we = min(L, ws + args.fallback_window)
                        ws = max(0, we - args.fallback_window)
                        try:
                            emb_win_full = embed_full_protein(
                                model, tokenizer, prot_seq[ws:we], device
                            )
                            emb_win = emb_win_full[1:-1]  # strip BOS/EOS
                            Lw = emb_win.shape[0]
                            emb_local = np.zeros(
                                (Lw + 2, emb_win.shape[1]), dtype=np.float32
                            )
                            emb_local[1:-1] = emb_win
                            wl = win_start - ws
                            if m == "zero":
                                w, pm = make_zero_window(emb_local, wl, Lw)
                            elif m == "impute_boundary":
                                w, pm = make_impute_boundary_window(
                                    emb_local, wl, Lw
                                )
                            elif m == "impute_bos_eos":
                                w, pm = make_impute_bos_eos_window(
                                    emb_local, wl, Lw
                                )
                            fallback = 1
                        except (RuntimeError, MemoryError):
                            w = np.zeros(
                                (WINDOW_LEN, emb_dim or EMB_DIM),
                                dtype=np.float32,
                            )
                            pm = np.ones(WINDOW_LEN, dtype=bool)
                            fallback = 1

                # ── write row ──
                h5s[m]["window_embeddings"][ridx] = w
                h5s[m]["pad_mask"][ridx] = pm.astype(np.uint8)
                h5s[m]["fallback_flag"][ridx] = fallback

                if pm.any():
                    stats[m]["padded_rows"] += 1
                    stats[m]["pad_slots"] += int(pm.sum())
                if fallback:
                    stats[m]["fallback"] += 1

        # ── free per-protein ──
        del emb_full, emb_padded
        gc.collect()

        if prot_n % 100 == 0:
            elapsed = time.time() - t0
            rate = prot_n / elapsed if elapsed > 0 else 0
            eta = (len(groups) - prot_n) / rate if rate > 0 else float("inf")
            eta_s = f"{eta / 60:.0f}min" if eta < float("inf") else "?"
            print(f"  [{prot_n}/{len(groups)}] {rate:.2f} prot/s  ETA: {eta_s}")
            for m in modes:
                h5s[m].flush()

    # ── validate real embeddings were written (guards against a ghost file) ──
    first_w = h5s[modes[0]]["window_embeddings"]
    n_rows_total = first_w.shape[0]
    feat = first_w.shape[1] * first_w.shape[2]
    chunk = 4096
    n_nonzero = 0
    for i0 in range(0, n_rows_total, chunk):
        blk = first_w[i0 : i0 + chunk].reshape(-1, feat)
        n_nonzero += int((np.linalg.norm(blk, axis=1) > 0).sum())
    if n_nonzero == 0:
        for m in modes:
            h5s[m].close()
        print(
            "\nERROR: 0 non-zero window embeddings written; files are "
            "empty preallocations. Aborting without finalizing."
        )
        raise SystemExit(1)
    print(f"\n  Validation: {n_nonzero}/{n_rows_total} non-zero windows")

    # ── finalize ──
    elapsed = time.time() - t0
    for m in modes:
        h5s[m].attrs["n_rows"] = n_rows
        h5s[m].attrs["total_time_sec"] = elapsed
        h5s[m].attrs["padded_rows"] = stats[m]["padded_rows"]
        h5s[m].attrs["pad_slots_total"] = stats[m]["pad_slots"]
        h5s[m].attrs["fallback_rows"] = stats[m]["fallback"]
        if m == "pad_token":
            h5s[m].attrs["pad_token_id"] = int(pad_token_id)
        h5s[m].close()

    print(f"\nDone. {n_rows} rows, {elapsed:.1f}s")
    for m in modes:
        print(
            f"  {m}: padded_rows={stats[m]['padded_rows']}, "
            f"pad_slots={stats[m]['pad_slots']}, "
            f"fallback={stats[m]['fallback']}"
        )


if __name__ == "__main__":
    main()
