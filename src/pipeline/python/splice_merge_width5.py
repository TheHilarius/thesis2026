#!/usr/bin/env python3
"""splice_merge_width5.py — Phase-1 splice merge for the h6 split table.

Merges the width-5 structural extraction (hc_width5_extract_h6.csv, produced
by src/pipeline/R/09_extract_structural_width5.R) into
df_all_with_folds_flank5_rmdup_updated_h6_pepcut1.csv.

Guarantees:
  * rows, folds, homology columns, full_context, positional cols, peptide,
    label — every column OUTSIDE the 49-col structural block stays
    BYTE-IDENTICAL (string-level check against the original).
  * only the 49 structural columns (cols 46-94 of 95) are replaced.
  * refuses to run unless the pre-splice backup (.bak_10wide) exists and
    matches the current file (md5) — also blocks accidental double-splicing.
  * writes to <h6>.new first, re-validates, then swaps in atomically.

Output: in-place updated h6 table + data/processed/hc_width5_splice_report.json
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

H6 = Path("data/processed/df_all_with_folds_flank5_rmdup_updated_h6_pepcut1.csv")
BAK = Path(str(H6) + ".bak_10wide")
EXT = Path("data/processed/hc_width5_extract_h6.csv")
NEW = Path(str(H6) + ".new")
REPORT = Path("data/processed/hc_width5_splice_report.json")

FLOAT_COLS = [
    "mean_rsa_peptide", "mean_disorder_peptide",
    "mean_rsa_nflank", "mean_disorder_nflank",
    "mean_rsa_cflank", "mean_disorder_cflank",
    "mean_plddt_peptide", "mean_plddt_nflank", "mean_plddt_cflank",
]
Q8_STATES = ["H", "G", "I", "E", "B", "T", "S", "C"]
INT_COLS = (
    [f"q8point_{s}_peptide" for s in Q8_STATES]
    + [f"q8point_{s}_nflank" for s in Q8_STATES]
    + [f"q8point_{s}_cflank" for s in Q8_STATES]
    + [f"q8trans_{s}_n_pep" for s in Q8_STATES]
    + [f"q8trans_{s}_pep_c" for s in Q8_STATES]
)
NEW_COLS = FLOAT_COLS + INT_COLS  # 9 + 40 = 49

KEY_COLS = ["uniprot_id", "start", "end", "peptide"]
IDENTITY_SHOW = ["fold", "full_context", "label", "peptide", "n_flank",
                 "c_flank", "n_flank_len_real", "n_pad_len", "N5", "N1",
                 "C1", "C5"]


def md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fmt_float(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    return repr(float(v))


def fmt_int(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    return str(int(v))


def delta_stats(old: pd.Series, new: pd.Series) -> dict:
    o = pd.to_numeric(old, errors="coerce").to_numpy(float)
    n = pd.to_numeric(new, errors="coerce").to_numpy(float)
    both = ~(np.isnan(o) | np.isnan(n))
    d = np.abs(o[both] - n[both])
    return {
        "n": int(both.sum()),
        "na_old": int(np.isnan(o).sum()), "na_new": int(np.isnan(n).sum()),
        "exact": int((d == 0).sum()),
        "mean_abs_delta": float(d.mean()) if len(d) else 0.0,
        "median_abs_delta": float(np.median(d)) if len(d) else 0.0,
        "max_abs_delta": float(d.max()) if len(d) else 0.0,
    }


def main() -> None:
    t0 = time.time()
    for p in (H6, BAK, EXT):
        if not p.exists():
            sys.exit(f"FATAL: missing {p}")

    # ── guards: backup reflects pre-splice state; blocks double-splice ──────
    if md5(BAK) != md5(H6):
        sys.exit(
            "FATAL: backup .bak_10wide != current file. Either the splice "
            "already ran (restore from backup to redo) or the table changed "
            "since the backup was taken. Aborting — nothing modified."
        )

    # ── load ────────────────────────────────────────────────────────────────
    orig = pd.read_csv(H6, dtype=str, keep_default_na=False)
    orig_typed = pd.read_csv(H6)
    ext = pd.read_csv(EXT)

    if len(orig) != 45278 or orig.shape[1] != 95:
        sys.exit(f"FATAL: unexpected original shape {orig.shape}")
    if len(ext) != 45278:
        sys.exit(f"FATAL: extraction has {len(ext)} rows")

    # ── extraction alignment: row_index 0..N-1, keys must match ────────────
    if sorted(ext["row_index"].tolist()) != list(range(45278)):
        sys.exit("FATAL: extraction row_index not a permutation of 0..45277")
    ext = ext.sort_values("row_index").reset_index(drop=True)
    for c in KEY_COLS:
        a = orig[c].astype(str).tolist()
        b = ext[c].astype(str).tolist()
        if a != b:
            bad = [i for i, (x, y) in enumerate(zip(a, b)) if x != y][:5]
            sys.exit(f"FATAL: key column '{c}' mismatch at rows {bad}")
    missing_cols = [c for c in NEW_COLS if c not in ext.columns]
    if missing_cols:
        sys.exit(f"FATAL: extraction missing columns {missing_cols}")

    # ── splice: replace the 49 structural columns as strings ────────────────
    out = orig.copy()
    for c in FLOAT_COLS:
        out[c] = [fmt_float(v) for v in ext[c].tolist()]
    for c in INT_COLS:
        out[c] = [fmt_int(v) for v in ext[c].tolist()]

    # ── untouched-column byte identity ──────────────────────────────────────
    untouched = [c for c in orig.columns if c not in NEW_COLS]
    viol = {c: int((orig[c] != out[c]).sum()) for c in untouched
            if (orig[c] != out[c]).any()}
    if viol:
        sys.exit(f"FATAL: untouched columns changed: {viol}")
    print(f"[OK] all {len(untouched)} untouched columns byte-identical "
          f"(incl. {', '.join(IDENTITY_SHOW[:8])}, ...)")

    # ── write staging file, re-validate, swap ───────────────────────────────
    out.to_csv(NEW, index=False, lineterminator="\n")
    chk = pd.read_csv(NEW, dtype=str, keep_default_na=False)
    if chk.shape != orig.shape:
        sys.exit(f"FATAL: staged file shape {chk.shape} != {orig.shape}")
    viol2 = [c for c in untouched if (chk[c] != orig[c]).any()]
    if viol2:
        sys.exit(f"FATAL: staged file altered untouched cols {viol2}")
    new_md5_before = md5(NEW)

    # delta report (typed old vs new)
    rep = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
           "rows": 45278, "structural_cols_replaced": len(NEW_COLS),
           "backup_md5": md5(BAK), "new_file_md5": new_md5_before}
    print("\n== peptide-scope (source drift expected ~1e-4; pLDDT exact) ==")
    rep["peptide_scope"] = {}
    for c in ["mean_rsa_peptide", "mean_disorder_peptide", "mean_plddt_peptide"]:
        s = delta_stats(orig[c], out[c])
        rep["peptide_scope"][c] = s
        print(f"  {c:24s} exact {s['exact']:6d}/{s['n']}  "
              f"mean|d| {s['mean_abs_delta']:.2e}  max|d| {s['max_abs_delta']:.2e}")
    print("\n== flank-scope (width 10 -> 5; envelope median |d| rsa ~0.047) ==")
    rep["flank_scope"] = {}
    for c in ["mean_rsa_nflank", "mean_rsa_cflank",
              "mean_disorder_nflank", "mean_disorder_cflank",
              "mean_plddt_nflank", "mean_plddt_cflank"]:
        s = delta_stats(orig[c], out[c])
        rep["flank_scope"][c] = s
        print(f"  {c:24s} exact {s['exact']:6d}/{s['n']}  "
              f"median|d| {s['median_abs_delta']:.4f}  max|d| {s['max_abs_delta']:.4f}")
    q8_flips = {c: int((orig[c] != out[c]).sum()) for c in INT_COLS}
    rep["q8_cell_flips"] = q8_flips
    tot = sum(q8_flips.values())
    print(f"\nq8 point/trans cells flipped (of {len(INT_COLS) * 45278:,}): {tot:,}")

    # NA census — original had zero NAs; new must too
    na_after = {c: int((out[c] == "").sum()) for c in NEW_COLS if (out[c] == "").any()}
    if na_after:
        sys.exit(f"FATAL: new NAs introduced in structural cols: {na_after}")
    print("[OK] structural block complete — no NA/empty cells (as before)")

    # swap in-place (backup already verified)
    os.replace(NEW, H6)
    if md5(H6) != new_md5_before:
        sys.exit("FATAL: post-swap md5 mismatch — restore from .bak_10wide")
    print(f"\nSWAPPED IN: {H6} (md5 {new_md5_before}); backup kept at {BAK}")

    rep["elapsed_sec"] = round(time.time() - t0, 1)
    REPORT.write_text(json.dumps(rep, indent=1))
    print(f"Report written: {REPORT}")
    print("DONE.")


if __name__ == "__main__":
    main()
