#!/usr/bin/env python3
"""
Rebuild the fixed-width flank context of a df_all-style CSV at a NEW flank
size, from the authoritative `sequence` + `start`/`end` columns.

Why: the a0101 R chain was run with FLANK_SIZE=5 (19-mer full_context), but
the standard go-to embedding arm (esmc300m_win_padtoken, dimselect N=643 =
643 dims x 29 positions = 18,647 feats) is trained on the legacy 29-mer
window schema.  src/tools/esm/embed_peptides_esmc.py hard-requires
full_context == 29, so the a0101 embed input needs the 10-aa-flank view of
the same rows (same row order, same index) rebuilt from the protein
sequence — replicating the legacy FLANK_SIZE=10 R-chain convention:

  n_flank_raw = seq[max(0, start-1-FS) : start-1]
  c_flank_raw = seq[end : end+FS]
  n_flank = "X"*(FS - len(n_flank_raw)) + n_flank_raw   (left-padded)
  c_flank = c_flank_raw + "X"*(FS - len(c_flank_raw))  (right-padded)
  full_context = n_flank + peptide + c_flank  (always 2*FS + len(peptide))

Overwritten columns (all at the NEW flank size; every other column is
copied untouched):  n_flank_raw, n_flank_len_real, n_flank, c_flank_raw,
c_flank_len_real, c_flank, n_pad_len, c_pad_len, full_context.

Hard validation (script aborts on any failure):
  - peptide == sequence[start-1:end]  (1-idx inclusive convention)
  - new n_flank_raw ENDS WITH the existing (smaller-flank) n_flank_raw
    (or both empty); new c_flank_raw STARTS WITH the existing c_flank_raw
  - one unique `sequence` per uniprot_id (the embed tool groups on it)
  - full_context width == --expect-window for every row

The output is a STAGING file for the embed tools only — the canonical
allele CSV (df_all.csv) is never modified.

Usage:
    python src/tools/esm/build_context_csv.py \
        --csv data/processed/hla_a0101/df_all.csv \
        --out-csv data/processed/hla_a0101/df_all_win29.csv \
        --flank-size 10 --expect-window 29
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args():
    p = argparse.ArgumentParser(
        description="Rebuild flank context columns at a new flank size"
    )
    p.add_argument("--csv", required=True, help="Input df_all-style CSV")
    p.add_argument("--out-csv", required=True, help="Output staging CSV")
    p.add_argument("--flank-size", type=int, default=10,
                   help="New per-side flank size (default 10 -> 29-mer)")
    p.add_argument("--expect-window", type=int, default=29,
                   help="Required full_context width after rebuild "
                        "(0 disables the check; default 29)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    FS = args.flank_size

    src = Path(args.csv)
    dst = Path(args.out_csv)
    if not src.exists():
        raise SystemExit(f"Input CSV not found: {src}")
    if dst.exists():
        raise SystemExit(f"Output exists; will not overwrite: {dst}")

    df = pd.read_csv(src)
    n = len(df)
    print(f"Input:  {src}  ({n} rows, {len(df.columns)} cols)")

    for col in ("peptide", "uniprot_id", "sequence", "start", "end"):
        if col not in df.columns:
            raise SystemExit(f"Missing required column: {col}")

    seqs = df["sequence"].astype(str)
    peps = df["peptide"].astype(str)
    starts = df["start"].astype(int)
    ends = df["end"].astype(int)

    # unique sequence per protein (embed tool groups by uniprot_id)
    dup_seq = (df.assign(_s=seqs).groupby("uniprot_id")["_s"].nunique() > 1)
    if dup_seq.any():
        bad = dup_seq[dup_seq].index.tolist()[:5]
        raise SystemExit(
            f"uniprot_id with multiple sequences: {bad} — the embed tool "
            f"would silently use the first row's sequence per group."
        )

    # fillna("") : pandas 3 str-dtype keeps R-written empty flanks ("") as
    # NaN — a peptide at protein position 1 / end has NO flank, which here
    # means "" (matches the R if_else(..., "") convention), not missing.
    old_n_raw = (df["n_flank_raw"].fillna("").astype(str)
                 if "n_flank_raw" in df.columns else None)
    old_c_raw = (df["c_flank_raw"].fillna("").astype(str)
                 if "c_flank_raw" in df.columns else None)

    n_raw_new, c_raw_new, n_pad, c_pad, fc_new = [], [], [], [], []
    bad_span, bad_nrel, bad_crel = [], [], []
    for i in range(n):
        s = seqs.iat[i]
        pep = peps.iat[i]
        st = int(starts.iat[i])
        en = int(ends.iat[i])

        # 1-idx inclusive span check (dataset convention, audited)
        if s[st - 1:en] != pep:
            bad_span.append(i)
            continue

        nr = s[max(0, st - 1 - FS): st - 1]
        cr = s[en: en + FS]

        if old_n_raw is not None:
            onr = old_n_raw.iat[i]
            if onr == "" and nr != "":
                bad_nrel.append(i)
            elif onr != "" and not nr.endswith(onr):
                bad_nrel.append(i)
        if old_c_raw is not None:
            ocr = old_c_raw.iat[i]
            if ocr == "" and cr != "":
                bad_crel.append(i)
            elif ocr != "" and not cr.startswith(ocr):
                bad_crel.append(i)

        npad = FS - len(nr)
        cpad = FS - len(cr)
        n_raw_new.append(nr)
        c_raw_new.append(cr)
        n_pad.append(npad)
        c_pad.append(cpad)
        fc_new.append("X" * npad + nr + pep + cr + "X" * cpad)

    for label, bad in (("peptide span", bad_span),
                       ("n_flank_raw suffix", bad_nrel),
                       ("c_flank_raw prefix", bad_crel)):
        if bad:
            raise SystemExit(
                f"{len(bad)} rows failed the {label} check. "
                f"Example indices: {bad[:10]}"
            )

    df["n_flank_raw"] = n_raw_new
    df["n_flank_len_real"] = [len(x) for x in n_raw_new]
    df["n_flank"] = ["X" * p + x for p, x in zip(n_pad, n_raw_new)]
    df["c_flank_raw"] = c_raw_new
    df["c_flank_len_real"] = [len(x) for x in c_raw_new]
    df["c_flank"] = [x + "X" * p for p, x in zip(c_pad, c_raw_new)]
    df["n_pad_len"] = n_pad
    df["c_pad_len"] = c_pad
    df["full_context"] = fc_new

    widths = df["full_context"].astype(str).str.len().value_counts().to_dict()
    print(f"  full_context widths: {widths}")
    if args.expect_window and any(w != args.expect_window for w in widths):
        raise SystemExit(
            f"full_context width != {args.expect_window} for some rows: "
            f"{widths}. (Peptide lengths other than 9 with flank-size "
            f"{FS}?) — the embed tool requires exactly "
            f"{args.expect_window}."
        )

    print(f"  n_pad_len>0: {sum(1 for p in n_pad if p > 0)} rows "
          f"(max {max(n_pad)})")
    print(f"  c_pad_len>0: {sum(1 for p in c_pad if p > 0)} rows "
          f"(max {max(c_pad)})")

    # show one padded example (or a clean one if none padded)
    pad_i = next((i for i in range(n) if n_pad[i] > 0 or c_pad[i] > 0), 0)
    print(f"  example row {pad_i}: "
          f"pep={peps.iat[pad_i]} start={int(starts.iat[pad_i])} "
          f"end={int(ends.iat[pad_i])}")
    print(f"    full_context: {fc_new[pad_i]}")

    dst.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dst, index=False)
    print(f"Output: {dst}  ({len(df)} rows, same order/index as input)")


if __name__ == "__main__":
    main()
