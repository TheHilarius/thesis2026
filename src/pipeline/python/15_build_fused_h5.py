#!/usr/bin/env python3
"""15_build_fused_h5.py — FFNN "training wheels" fused-input H5 builder.

For each arm, writes a prepared-style H5 whose `windows` dataset is a FLAT
per-row input vector: raw ESM-C-6B window embedding (19x2560 -> 48,640,
unchanged, raw as canon) + z-scored explicit feature blocks:

    b45/b50/b62/b80/b90/sparse/kidera/atchley : that encoding's 19-slot
        per-position columns (df_<enc>_flank5_rmdup.csv; 399/190/95 dims)
    hc   : the 54 numeric structural columns of the split CSV (04's
        structural_cols definition: get_feature_cols minus non-numeric;
        the two string flank columns are dropped exactly like 04 L343)
    all  : every encoding block + hc, in the fixed order below

Z-score = per-column mean/std over all 45,278 rows (label-free, global);
constant columns (std==0) become zeros. Embeddings stay raw — scaling
applies to the ADDED blocks only. Rationale (measured Dec 10): emb
per-dim std median 0.87; raw blocks would arrive at 2.7x (BLOSUM),
60x (mean_plddt_*), or 0.2x (one-hot) that loudness.

H5 layout (FFNN-only — 05a CNN cannot read these, slot reshape breaks):
    windows (N, 1, in_dim) float32   <- 06a FlatDataset reshape(-1)
    attrs: emb_dim=in_dim, window=1  <- LOAD-BEARING: 06a defaults the
                                        window attr to 29
    labels/folds/pad_mask/pad_counts/df_row_indices/peptide_seqs/starts/
    uniprot_ids copied verbatim from the source H5
    extras_mean / extras_std / extras_cols: the z-score transform, stored
    for audit

Row alignment is hard-asserted three ways (H5 peptide_seqs vs split CSV,
H5 folds vs split CSV fold, every encoding CSV peptide vs split CSV).
The source H5 and encoding CSVs share the flank5_rmdup row order (the h6
variant only rewrote folds), mirroring 04's load_alternate_csv convention.

Usage (repo root, THESIS_VARIANT pinned — files get the variant suffix):
    THESIS_VARIANT=flank5_rmdup_updated_h6_pepcut1 \
        python src/pipeline/python/15_build_fused_h5.py [--arms b50,hc]
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from config import (  # noqa: E402
    DATA_DIR, FOLD_COL, LABEL_COL, PEPTIDE_COL, POSITION_AA_COLS,
    PREPARED_EMBEDDING_DIR, get_embedding_source, get_feature_cols,
    _variant,
)

REQUIRED_VARIANT = "flank5_rmdup_updated_h6_pepcut1"
FOLD_CSV = DATA_DIR / "df_all_with_folds_flank5_rmdup_updated_h6_pepcut1.csv"
EMB_KEY = "esmc6b_win_padtoken"
EMB_FLAT = 48_640          # 19 x 2560

# arm -> ordered block list; ("enc", csv-stem, n_cols) or ("hc", n_cols)
_ENC_BLOCKS = [
    ("enc", "df_blosum45_flank5_rmdup", 399),
    ("enc", "df_blosum50_flank5_rmdup", 399),
    ("enc", "df_blosum62_flank5_rmdup", 399),
    ("enc", "df_blosum80_flank5_rmdup", 399),
    ("enc", "df_blosum90_flank5_rmdup", 399),
    ("enc", "df_sparse_flank5_rmdup", 399),
    ("enc", "df_kidera_flank5_rmdup", 190),
    ("enc", "df_atchley_flank5_rmdup", 95),
]
ARM_BLOCKS = {
    "b45":     [_ENC_BLOCKS[0]],
    "b50":     [_ENC_BLOCKS[1]],
    "b62":     [_ENC_BLOCKS[2]],
    "b80":     [_ENC_BLOCKS[3]],
    "b90":     [_ENC_BLOCKS[4]],
    "sparse":  [_ENC_BLOCKS[5]],
    "kidera":  [_ENC_BLOCKS[6]],
    "atchley": [_ENC_BLOCKS[7]],
    "hc":      [("hc", None, 54)],
    "all":     list(_ENC_BLOCKS) + [("hc", None, 54)],
}
SLICE_ROWS = 1024


def _aligned_enc_block(stem: str, n_cols: int, split: pd.DataFrame) -> pd.DataFrame:
    path = DATA_DIR / f"{stem}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing — build the rmdup CSVs first "
                                "(reduce_29mer_to_19mer.py, then "
                                "make_variant_dataset.py --variant flank5_rmdup)")
    enc = pd.read_csv(path)
    if len(enc) != len(split):
        raise ValueError(f"{stem}: {len(enc)} rows != split {len(split)}")
    if not (enc[PEPTIDE_COL] == split[PEPTIDE_COL]).all():
        raise ValueError(f"{stem}: peptide misaligned with split CSV")
    if not (enc[LABEL_COL] == split[LABEL_COL]).all():
        raise ValueError(f"{stem}: label misaligned with split CSV")
    cols = [c for c in enc.columns if c not in (PEPTIDE_COL, LABEL_COL)]
    if len(cols) != n_cols:
        raise ValueError(f"{stem}: expected {n_cols} encoding columns, "
                          f"found {len(cols)}")
    return enc[cols]


def _handcrafted_block(split: pd.DataFrame) -> pd.DataFrame:
    """04's structural_cols definition: get_feature_cols, numeric only."""
    cand = get_feature_cols(split.columns)
    cols = [c for c in cand if pd.api.types.is_numeric_dtype(split[c])]
    dropped = [c for c in cand if c not in cols]
    if len(cols) != 54:
        raise ValueError(f"handcrafted: expected 54 numeric structural "
                         f"columns, found {len(cols)} (dropped: {dropped})")
    return split[cols]


def _zscore(block: pd.DataFrame):
    """Per-column (x-mean)/std over all rows; std==0 cols -> zeros. Returns
    float32 matrix + mean/std vectors + column names."""
    x = block.to_numpy(dtype=np.float64)
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    out = np.zeros_like(x)
    # numerically-zero-variance guard: np.std of a constant column is
    # float noise (e.g. 8.9e-16), NOT 0 — z-scoring such a column would
    # amplify rounding noise to +-1e15. Real rare-aa encoding columns have
    # std >= ~0.02 (one hit in 45,278 rows), far above 1e-9.
    ok = std > 1e-9
    out[:, ok] = (x[:, ok] - mean[ok]) / std[ok]
    return (out.astype(np.float32), mean.astype(np.float32),
            std.astype(np.float32), list(block.columns))


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[1],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", default="all",
                    help="comma list of arm keys (default: all 10)")
    args = ap.parse_args()

    if os.environ.get("THESIS_VARIANT") != REQUIRED_VARIANT:
        sys.exit(f"FATAL: THESIS_VARIANT must be {REQUIRED_VARIANT} "
                 f"(got {os.environ.get('THESIS_VARIANT')!r}) — the fused "
                 "H5s must carry the h6 variant suffix the runner resolves.")

    arms = (sorted(ARM_BLOCKS) if args.arms == "all"
            else [a.strip() for a in args.arms.split(",")])
    unknown = [a for a in arms if a not in ARM_BLOCKS]
    if unknown:
        sys.exit(f"FATAL: unknown arms {unknown}; valid: {sorted(ARM_BLOCKS)}")

    src_path = Path(get_embedding_source(EMB_KEY)["prepared_path"])
    if not src_path.exists():
        sys.exit(f"FATAL: source H5 missing: {src_path}")
    print(f"Source H5 : {src_path}")
    print(f"Split CSV : {FOLD_CSV}")
    if not FOLD_CSV.exists():
        sys.exit("FATAL: h6 split CSV missing")
    split = pd.read_csv(FOLD_CSV)
    fold_vec = split[FOLD_COL].to_numpy()
    y = split[LABEL_COL].to_numpy(dtype=int)

    with h5py.File(src_path, "r") as fin:
        n, w, d = fin["windows"].shape
        if (w, d) != (19, 2560):
            raise ValueError(f"unexpected windows shape {(n, w, d)}")
        labels = fin["labels"][...]
        folds = fin["folds"][...]
        h5_pep = fin["peptide_seqs"][...]      # raw; written back verbatim
        if h5_pep.dtype.kind == "S":
            h5_pep_cmp = h5_pep.astype(str)    # decoded, for alignment only
        else:                                   # vlen bytes/str object array
            h5_pep_cmp = np.array([x.decode() if isinstance(x, bytes)
                                    else str(x) for x in h5_pep])
        if n != len(split):
            raise ValueError(f"H5 has {n} rows, split has {len(split)}")
        if not (h5_pep_cmp == split[PEPTIDE_COL].to_numpy()).all():
            raise ValueError("H5 peptide_seqs misaligned with split CSV")
        if not np.array_equal(folds, fold_vec):
            raise ValueError("H5 folds differ from split CSV folds")
        if not np.array_equal(labels, y):
            raise ValueError("H5 labels differ from split CSV labels")
        print(f"Alignment OK: N={n}, folds={sorted(set(folds.tolist()))}")
        print("Reading full embedding block into RAM (8.3 GB)...")
        w_ds = fin["windows"]
        if w_ds.dtype != np.float32:
            raise ValueError(f"windows dtype {w_ds.dtype}, expected float32")
        emb_flat = w_ds[...].reshape(n, -1)   # contiguous view, no copy
        src_attrs = dict(fin.attrs)
        copy_groups = {k: fin[k][...] for k in (
            "pad_mask", "pad_counts", "df_row_indices", "starts",
            "uniprot_ids")}

    # z-score every distinct block ONCE; arms reuse them
    print("Loading + z-scoring feature blocks:")
    blocks = {}   # (kind, stem) -> (matrix, mean, std, colnames)
    for kind, stem, n_cols in _ENC_BLOCKS + [("hc", None, 54)]:
        raw = (_handcrafted_block(split) if kind == "hc"
               else _aligned_enc_block(stem, n_cols, split))
        blocks[(kind, stem)] = _zscore(raw)
        print(f"  {kind}:{stem or '-':<30} {raw.shape[1]:>4} cols "
              f"(zero-var -> zeros: {(blocks[(kind, stem)][2] <= 1e-9).sum()})")

    for arm in arms:
        parts = [blocks[(kind, stem)] for kind, stem, _ in ARM_BLOCKS[arm]]
        extras = np.concatenate([p[0] for p in parts], axis=1)
        extras_mean = np.concatenate([p[1] for p in parts])
        extras_std = np.concatenate([p[2] for p in parts])
        extras_cols = [c for p in parts for c in p[3]]
        in_dim = EMB_FLAT + extras.shape[1]
        out_path = _variant(
            PREPARED_EMBEDDING_DIR / f"esmc6b_ffnnfused_{arm}_prepared.h5")
        print(f"\n[{arm}] extras={extras.shape[1]} in_dim={in_dim} -> {out_path.name}")

        with h5py.File(out_path, "w") as fout:
            ws = fout.create_dataset(
                "windows", shape=(n, 1, in_dim), dtype="f4",
                chunks=(min(SLICE_ROWS, n), 1, in_dim))
            for i0 in range(0, n, SLICE_ROWS):
                sl = slice(i0, min(i0 + SLICE_ROWS, n))
                ws[sl, 0, :] = np.concatenate(
                    [emb_flat[sl], extras[sl]], axis=1)
            fout["labels"] = labels
            fout["folds"] = folds
            for k, v in copy_groups.items():
                fout[k] = v
            fout.create_dataset("peptide_seqs", data=h5_pep)
            fout["extras_mean"] = extras_mean
            fout["extras_std"] = extras_std
            fout["extras_cols"] = np.array(extras_cols, dtype="S")
            for k, v in src_attrs.items():
                fout.attrs[k] = v
            fout.attrs.update({
                "display_name": f"ESM-C-6B ffnnfused {arm}",
                "build_script": "15_build_fused_h5.py",
                "built_from": src_path.name,
                "emb_dim": in_dim,          # 06a reads this
                "window": 1,                # 06a defaults to 29 if absent
                "fused_arm": arm,
                "fused_blocks": ", ".join(
                    f"{k}:{s}" if s else k for k, s, _ in ARM_BLOCKS[arm]),
                "fused_n_rows": n,
                "extras_zscored": True,
                "ffnn_only": True,
            })

        # ── self-check: reopen and verify ──
        with h5py.File(out_path, "r") as f:
            assert f["windows"].shape == (n, 1, in_dim)
            assert int(f.attrs["window"]) == 1
            assert int(f.attrs["emb_dim"]) == in_dim
            assert np.array_equal(f["folds"][...], fold_vec)
            assert np.array_equal(f["labels"][...], y)
            for i in (0, n // 2, n - 1):
                row = f["windows"][i, 0, :]
                assert np.allclose(row[:EMB_FLAT], emb_flat[i], atol=0)
                assert np.allclose(row[EMB_FLAT:], extras[i], atol=1e-6)
            # per-column z-stats over ALL rows (global transform, deterministic)
            live = extras_std > 1e-9
            col_mean = extras[:, live].mean(axis=0, dtype=np.float64)
            col_std = extras[:, live].std(axis=0, dtype=np.float64)
            assert np.abs(col_mean).max() < 1e-5, "extras mean drift"
            assert np.abs(col_std - 1.0).max() < 1e-4, "extras std drift"
        print(f"  [OK] {arm}: self-check passed "
              f"(rows 0/{n // 2}/{n - 1}, z-stats, attrs window=1)")

    print("\nDone. Run via src/run/run_ffnn6b_fusion_slurm.sh --submit")


if __name__ == "__main__":
    main()
