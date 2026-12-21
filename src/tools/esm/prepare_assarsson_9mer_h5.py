#!/usr/bin/env python3
"""Prepare the Assarsson external 19-slot prepared H5 from the raw 6B H5.

Bridges the external Assarsson 9-mer set into the EXACT prepared-H5 schema
consumed by the three locked 6B models (CNN cnn_6b_r2, FFNN ffnn_6b, XGB
dimselect top1437 — all embedding key esmc6b_win_padtoken) without touching
03_prepare_embeddings.py or config.py (config's THESIS_ALLELE whitelist has
no assarsson entry; this standalone script keeps shared training code
untouched).

Pipeline replicated from the proven training chain:
  1. 03_prepare_embeddings.py WINDOW branch — load the raw HDF5
     (window_embeddings / pad_mask / peptide / uniprot_id / row_indices),
     derive 29-slot pad_counts from the mask, align via row_indices into
     df order.  ADDITIONAL external guarantee: peptide + uniprot_id are
     asserted EQUAL elementwise (raw H5 <-> CSV) — alignment is never
     positional-only.
  2. reduce_29mer_to_19mer.py — slice slots 5..23 (N5..N1 | P1..P9 |
     C1..C5) of windows + pad_mask; pad_counts = clip(29-count - 5, 0)
     per side, with the same mask-side-sum assertions.

External conventions (a0101 precedent,
data/processed/hla_a0101/embeddings_prepared/esmc300m_win_padtoken_prepared.h5):
folds all dummy 0, n_folds=1, held_out_index attr kept at 5, labels baked
from the CSV.  The external set is never split; scoring reads all rows.

Output must never collide with training prepared files: it lives in
data/processed/embeddings_prepared/assarsson/ with its own name.

Usage (server, repo root):
    env_esmc6b/bin/python src/tools/esm/prepare_assarsson_9mer_h5.py
    # explicit form (the defaults):
    env_esmc6b/bin/python src/tools/esm/prepare_assarsson_9mer_h5.py \
        --raw-h5 data/processed/embeddings_assarsson/esmc6b_context_embeddings_padtoken.h5 \
        --csv data/processed/df_assarsson_9mer.csv \
        --out data/processed/embeddings_prepared/assarsson/esmc6b_win_padtoken_prepared_assarsson9mer.h5 \
        --training-h5 data/processed/embeddings_prepared/esmc6b_win_padtoken_prepared_flank5_rmdup_updated_h6_pepcut1.h5
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

# ── Slot geometry (fixed by the locked models; see reduce_29mer_to_19mer.py) ──
FLANK = 5                 # new flank width (training locked models are 19-slot)
NEW_WINDOW = 19           # 5 + 9 peptide + 5
OLD_WINDOW = 29           # raw embed-tool window (staging CSV at flank 10)
OLD_FLANK = 10
SLICE = slice(FLANK, FLANK + NEW_WINDOW)   # 5:24 — N5..N1 | P1..P9 | C1..C5

EMB_DIM = 2560            # ESM-C 6B d_model
HELD_OUT_INDEX = 5        # kept for attr parity with a0101 external file

DEFAULT_RAW = "data/processed/embeddings_assarsson/esmc6b_context_embeddings_padtoken.h5"
DEFAULT_CSV = "data/processed/df_assarsson_9mer.csv"
DEFAULT_OUT = ("data/processed/embeddings_prepared/assarsson/"
              "esmc6b_win_padtoken_prepared_assarsson9mer.h5")
DEFAULT_TRAINING = ("data/processed/embeddings_prepared/"
                    "esmc6b_win_padtoken_prepared_flank5_rmdup_updated_h6_pepcut1.h5")

CSV_REQUIRED = ["peptide", "uniprot_id", "label", "start", "end",
                "n_flank", "c_flank", "full_context"]


def parse_args():
    p = argparse.ArgumentParser(
        description="Assarsson 9-mer: raw 6B H5 -> prepared 19-slot H5 "
                    "(training-schema parity)"
    )
    p.add_argument("--raw-h5", default=DEFAULT_RAW)
    p.add_argument("--csv", default=DEFAULT_CSV)
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--training-h5", default=DEFAULT_TRAINING,
                   help="Training prepared H5 used only as a schema-parity "
                        "reference at validation time (read-only)")
    p.add_argument("--expect-rows", type=int, default=73)
    return p.parse_args()


def decode_str_array(arr: np.ndarray) -> np.ndarray:
    return np.array([x.decode("utf-8") if isinstance(x, bytes) else str(x)
                     for x in arr])


def main() -> None:
    args = parse_args()
    n_expect = args.expect_rows

    for tag, p in (("--raw-h5", args.raw_h5), ("--csv", args.csv)):
        if not Path(p).exists():
            raise SystemExit(f"FATAL: {tag} not found: {p}")
    if os.path.exists(args.out):
        raise SystemExit(f"FATAL: output exists; will not overwrite: {args.out}")

    print("=" * 80)
    print("  PREPARE ASSARSSON 9-MER PREPARED H5 (esmc6b_win_padtoken, 19-slot)")
    print("=" * 80)
    print(f"  Raw HDF5:  {args.raw_h5}")
    print(f"  CSV:       {args.csv}")
    print(f"  Output:    {args.out}")
    print(f"  Parity ref:{args.training_h5}")

    # ── Load CSV (the 9-mer subset; authoritative labels/ids) ──────────────
    df = pd.read_csv(args.csv)
    print(f"\nLoading split data: {args.csv}")
    print(f"  Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    if len(df) != n_expect:
        raise SystemExit(f"FATAL: expected {n_expect} rows, got {len(df)}")
    missing = [c for c in CSV_REQUIRED if c not in df.columns]
    if missing:
        raise SystemExit(f"FATAL: CSV missing columns: {missing}")

    spans_ok = [str(s)[int(st) - 1:int(en)] == str(p) for s, st, en, p in
                zip(df["sequence"], df["start"], df["end"], df["peptide"])]
    if not all(spans_ok):
        raise SystemExit(f"FATAL: {sum(1 for x in spans_ok if not x)} rows "
                          f"failed the peptide span check")
    print("  Peptide span check (1idx inclusive): OK")

    if "fold" in df.columns:
        print(f"  CSV fold column values: {sorted(df['fold'].unique())} "
              f"(external — replaced by dummy fold=0 below)")

    n_pos = int((df["label"] == 1).sum())
    n_neg = int((df["label"] == 0).sum())
    print(f"  Positives: {n_pos}  Negatives: {n_neg}")

    # ── Load raw HDF5 ──────────────────────────────────────────────────────
    print(f"\nLoading raw window embeddings: {args.raw_h5}")
    with h5py.File(args.raw_h5, "r") as f:
        metadata = {}
        for k, v in f.attrs.items():
            metadata[k] = v.decode("utf-8") if isinstance(v, bytes) else v
        W = f["window_embeddings"][:]
        M = f["pad_mask"][:].astype(bool)
        ri = f["row_indices"][:]
        peps = decode_str_array(f["peptide"][:])
        unis = decode_str_array(f["uniprot_id"][:])
        fallback = f["fallback_flag"][:]

    print(f"  Window tensor: {W.shape} ({W.dtype})")
    print(f"  pad_mask:       {M.shape}")
    print(f"  Raw metadata:")
    for k, v in sorted(metadata.items()):
        print(f"    {k:<25} {v}")

    # ── Schema guards on the raw file ──────────────────────────────────────
    if W.shape != (n_expect, OLD_WINDOW, EMB_DIM):
        raise SystemExit(f"FATAL: raw windows {W.shape} != "
                         f"({n_expect}, {OLD_WINDOW}, {EMB_DIM})")
    if str(metadata.get("pad_mode")) != "pad_token":
        raise SystemExit(f"FATAL: raw pad_mode={metadata.get('pad_mode')!r}, "
                          f"expected 'pad_token'")
    if int(metadata.get("emb_dim", -1)) != EMB_DIM:
        raise SystemExit(f"FATAL: raw emb_dim={metadata.get('emb_dim')}, "
                          f"expected {EMB_DIM}")
    if int(fallback.sum()) != 0:
        raise SystemExit(f"FATAL: {int(fallback.sum())} fallback rows in raw "
                          f"H5 — windows would not be comparable")

    # ── ALIGNMENT: row_indices identity + peptide/uniprot equality ─────────
    print(f"\n{'=' * 80}")
    print("ALIGNMENT (row_indices identity + peptide/uniprot assert)")
    print("=" * 80)
    if not (ri.shape == (n_expect,) and (ri == np.arange(n_expect)).all()):
        raise SystemExit("FATAL: row_indices != 0..N-1 permutation identity")
    if not (np.array_equal(peps, df["peptide"].astype(str).values)):
        bad = int((peps != df["peptide"].astype(str).values).sum())
        raise SystemExit(f"FATAL: {bad} peptide mismatches raw H5 <-> CSV")
    if not (np.array_equal(unis, df["uniprot_id"].astype(str).values)):
        bad = int((unis != df["uniprot_id"].astype(str).values).sum())
        raise SystemExit(f"FATAL: {bad} uniprot_id mismatches raw H5 <-> CSV")
    print(f"    Aligned: {n_expect} / {n_expect} df rows (identity + "
          f"peptide+uniprot equality both directions)")
    print(f"    Unmatched embeddings: 0; unmatched df rows: 0")

    # ── pad_counts (29-slot, mask-derived — 03 convention) ─────────────────
    n_pad29 = M[:, :OLD_FLANK].sum(axis=1).astype(np.int32)
    c_pad29 = M[:, OLD_FLANK + 9:].sum(axis=1).astype(np.int32)
    pc29 = np.stack([n_pad29, c_pad29], axis=1)

    # ── SLICE 29 -> 19 (reduce_29mer_to_19mer.py convention) ──────────────
    print(f"\nSlicing windows {OLD_WINDOW} -> {NEW_WINDOW} (slots 5:24)")
    W19 = W[:, SLICE, :].astype(np.float32)
    M19 = M[:, SLICE]
    pc19 = np.clip(pc29 - FLANK, 0, None).astype(np.int32)

    # mask side-sums must agree with clipped pad_counts (reduce-script asserts)
    if not (M19[:, :FLANK].sum(axis=1) == pc19[:, 0]).all():
        raise SystemExit("FATAL: N-side pad_mask != pad_counts after slice")
    if not (M19[:, 9 + FLANK:].sum(axis=1) == pc19[:, 1]).all():
        raise SystemExit("FATAL: C-side pad_mask != pad_counts after slice")

    # pad_mask must agree with the X positions of the 19-mer full_context
    n_flank = df["n_flank"].astype(str)
    c_flank = df["c_flank"].astype(str)
    fc = df["full_context"].astype(str)
    if not (fc.str.len() == NEW_WINDOW).all():
        raise SystemExit("FATAL: CSV full_context is not 19 chars for all rows")
    n_x = n_flank.str.len() - n_flank.str.lstrip("X").str.len()
    c_x = c_flank.str.len() - c_flank.str.rstrip("X").str.len()
    if not (n_x.values == pc19[:, 0]).all():
        raise SystemExit("FATAL: n_flank X-count != N-side pad_mask")
    if not (c_x.values == pc19[:, 1]).all():
        raise SystemExit("FATAL: c_flank X-count != C-side pad_mask")
    print("  pad_mask slice == X positions of 19-mer full_context: OK")

    pad_rows = int(M19.any(axis=1).sum())
    pad_slots = int(M19.sum())
    print(f"  Padded rows: {pad_rows}; total pad slots: {pad_slots}")

    # ── Labels / folds / identifiers (external: dummy fold=0) ──────────────
    labels = df["label"].values.astype(np.int32)
    folds = np.zeros(len(df), dtype=np.int32)
    starts = df["start"].values.astype(np.int32)
    df_row_indices = np.arange(len(df), dtype=np.int64)
    peptides_bytes = np.array([s.encode("utf-8") for s in df["peptide"]])
    uniprot_bytes = np.array([str(s).encode("utf-8") for s in df["uniprot_id"]])

    # ── Save prepared H5 ────────────────────────────────────────────────────
    print(f"\n{'=' * 80}")
    print("SAVING PREPARED WINDOW EMBEDDINGS")
    print("=" * 80)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now().isoformat()
    with h5py.File(out_path, "w") as f:
        f.create_dataset("windows", data=W19,
                         chunks=(min(64, len(df)), NEW_WINDOW, EMB_DIM))
        f.create_dataset("pad_mask", data=M19)
        f.create_dataset("pad_counts", data=pc19)
        f.create_dataset("labels", data=labels)
        f.create_dataset("folds", data=folds)
        f.create_dataset("starts", data=starts)
        f.create_dataset("peptide_seqs", data=peptides_bytes)
        f.create_dataset("uniprot_ids", data=uniprot_bytes)
        f.create_dataset("df_row_indices", data=df_row_indices)

        f.attrs["embedding_key"] = "esmc6b_win_padtoken"
        f.attrs["display_name"] = "ESM-C (6B) windows (pad-token)"
        f.attrs["kind"] = "windows"
        f.attrs["pad_mode"] = "pad_token"
        f.attrs["window"] = NEW_WINDOW
        f.attrs["orig_window"] = OLD_WINDOW
        f.attrs["emb_dim"] = EMB_DIM
        f.attrs["n_samples"] = len(df)
        f.attrs["n_folds"] = 1
        f.attrs["held_out_index"] = HELD_OUT_INDEX
        f.attrs["prepared_timestamp"] = now
        f.attrs["source_csv"] = str(args.csv)
        f.attrs["source_h5"] = str(args.raw_h5)
        f.attrs["reduced_by"] = "prepare_assarsson_9mer_h5.py"
        f.attrs["reduced_timestamp"] = now
        for k, v in metadata.items():
            f.attrs[f"orig_{k}"] = str(v)
    print(f"  Output: {out_path}")
    print(f"    windows:       {W19.shape} ({W19.dtype})")
    print(f"    pad_mask:      {M19.shape} ({M19.dtype})")
    print(f"    pad_counts:    {pc19.shape} ({pc19.dtype}) max={int(pc19.max())}")
    print(f"    labels:        {np.unique(labels, return_counts=True)}")
    print(f"    folds:         dummy 0 (external — never split)")

    # ── Validation ──────────────────────────────────────────────────────────
    print(f"\n{'=' * 80}")
    print("VALIDATION")
    print("=" * 80)
    with h5py.File(out_path, "r") as f:
        w = f["windows"][:]
        m = f["pad_mask"][:].astype(bool)
        if np.isnan(w).any():
            raise SystemExit("FATAL: NaN in windows dataset")
        print("  NaN check: OK")

        # pad_token convention: pad slots KEEP the model's <pad> vectors
        # (they are NOT zeroed) — every pad slot must be non-zero.
        if m.any():
            pad_norms = np.linalg.norm(w[m], axis=1)
            n_zero = int((pad_norms == 0).sum())
            if n_zero:
                raise SystemExit(f"FATAL: {n_zero} pad slots are all-zero "
                                 f"(pad_token keeps <pad> vectors)")
            print(f"  Pad-slot vectors non-zero: OK "
                  f"({int(m.sum())} slots, min norm {pad_norms.min():.4f})")

        n_real = int((~m).sum())
        real_norms = np.linalg.norm(w[~m], axis=1)
        if (real_norms == 0).any():
            raise SystemExit("FATAL: zero real-residue vectors in windows")
        print(f"  Real-slot vectors non-zero: OK ({n_real} slots)")

    # schema parity vs the training prepared H5 (read-only reference)
    if Path(args.training_h5).exists():
        print(f"\n  Schema parity vs training prepared H5:")
        with h5py.File(args.training_h5, "r") as ftr, \
                h5py.File(out_path, "r") as fout:
            tr_names = sorted(k for k in ftr if isinstance(ftr[k], h5py.Dataset))
            out_names = sorted(k for k in fout
                               if isinstance(fout[k], h5py.Dataset))
            if tr_names != out_names:
                raise SystemExit(f"FATAL: dataset names differ:\n"
                                 f"    training-only: "
                                 f"{sorted(set(tr_names) - set(out_names))}\n"
                                 f"    out-only:      "
                                 f"{sorted(set(out_names) - set(tr_names))}")
            print(f"    dataset names: identical ({len(tr_names)} datasets)")
            for name in tr_names:
                dtr, dout = ftr[name], fout[name]
                if dtr.dtype.kind != dout.dtype.kind:
                    raise SystemExit(f"FATAL: dtype kind mismatch on "
                                     f"'{name}': {dtr.dtype} vs {dout.dtype}")
                if dtr.shape[1:] != dout.shape[1:]:
                    raise SystemExit(f"FATAL: per-row shape mismatch on "
                                     f"'{name}': {dtr.shape[1:]} vs "
                                     f"{dout.shape[1:]}")
                print(f"    {name:<18} {str(dout.dtype):<8} "
                      f"rowshape={dout.shape[1:]}")
            for key in ("window", "emb_dim", "pad_mode", "kind",
                        "embedding_key"):
                vtr = ftr.attrs.get(key)
                vout = fout.attrs.get(key)
                same = (vtr == vout) or (
                    isinstance(vtr, bytes) and vout == vtr.decode())
                if not same:
                    raise SystemExit(f"FATAL: attr '{key}' differs: "
                                     f"training={vtr!r} out={vout!r}")
                print(f"    attr {key} = {vout!r} (training parity: OK)")
            tr_only = sorted(set(ftr.attrs) - set(fout.attrs))
            print(f"    training-only attrs (chain-specific, informational): "
                  f"{tr_only}")
    else:
        print(f"\n  WARNING: training parity reference not found "
              f"({args.training_h5}) — skipped")

    print(f"\nDone. {len(df)} rows, window={NEW_WINDOW}, emb_dim={EMB_DIM}")
    print(f"  Positives: {n_pos}  Negatives: {n_neg}")
    print(f"  Padded rows: {pad_rows}; pad slots: {pad_slots}")


if __name__ == "__main__":
    main()
