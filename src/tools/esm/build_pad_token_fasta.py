#!/usr/bin/env python3
"""
Build the pad-token padded-protein FASTA for a df_all-style CSV.

Replicates the legacy embedding-flow input data/processed/
positives_clean_padded.fasta (which the 0201 run created ad hoc) from the
authoritative CSV columns, so src/tools/esm/embed_peptides_esmc.py can take
its pad-token sequences from THIS allele's fasta instead of silently
reusing the legacy 0201 one (its default --pad-token-fasta).

Format matches the legacy file: plain ">ACC" headers; entry =
"X"*n_pad_max + sequence + "X"*c_pad_max, where the pad counts are the
MAX n_pad_len / c_pad_len over the protein's rows (exactly what the embed
tool's fallback construction would use, but explicit and receipt-clean).

Only pad-needing proteins are written.  Proteins with no pads reuse the
full-protein embedding inside the embed tool (identical sequence -> same
vectors), so omitting them just halves the forward passes.

Usage:
    python src/tools/esm/build_pad_token_fasta.py \
        --csv data/processed/hla_a0101/df_all_win29.csv \
        --out-fasta data/processed/hla_a0101/a0101_padtoken_padded.fasta
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args():
    p = argparse.ArgumentParser(
        description="Build pad-token padded-protein FASTA from a win CSV"
    )
    p.add_argument("--csv", required=True,
                   help="df_all-style CSV with sequence/n_pad_len/c_pad_len")
    p.add_argument("--out-fasta", required=True, help="Output FASTA path")
    p.add_argument("--pad-char", default="X")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    src = Path(args.csv)
    dst = Path(args.out_fasta)
    if not src.exists():
        raise SystemExit(f"Input CSV not found: {src}")
    if dst.exists():
        raise SystemExit(f"Output exists; will not overwrite: {dst}")

    df = pd.read_csv(src)
    n_prot = df["uniprot_id"].nunique()
    print(f"Input:  {src}  ({len(df)} rows, {n_prot} proteins)")

    seqs = df.groupby("uniprot_id")["sequence"].nunique()
    if int(seqs.max()) != 1:
        raise SystemExit("uniprot_id with multiple sequences — aborting.")

    g = df.groupby("uniprot_id").agg(
        n_pad_max=("n_pad_len", "max"),
        c_pad_max=("c_pad_len", "max"),
        sequence=("sequence", "first"),
    )
    pad_needed = g[(g.n_pad_max > 0) | (g.c_pad_max > 0)]
    print(f"  pad-needing proteins: {len(pad_needed)} of {n_prot}")
    print(f"  n_pad_max range: {int(g.n_pad_max.max())}, "
          f"c_pad_max range: {int(g.c_pad_max.max())}")

    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "w") as fh:
        for acc, row in pad_needed.iterrows():
            fh.write(f">{acc}\n")
            fh.write(args.pad_char * int(row.n_pad_max)
                     + str(row.sequence)
                     + args.pad_char * int(row.c_pad_max))
            fh.write("\n")

    print(f"Output: {dst}  ({len(pad_needed)} entries)")


if __name__ == "__main__":
    main()
