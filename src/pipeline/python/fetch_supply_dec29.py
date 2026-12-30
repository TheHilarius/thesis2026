#!/usr/bin/env python3
"""fetch_supply_dec29.py — pull the fresh NetSurfP-3.0 supply outputs from
hub2 (slurm job 504213, 184 h6 proteins), flatten to
data/processed/nsp3_supply_dec29/<uid>.csv, verify each file's per-residue
sequence against the supply fasta (built from h6's own `sequence` column),
and append fresh_dec29 rows to the supply manifest.

Run AFTER the slurm job completes:
    python3 src/pipeline/python/fetch_supply_dec29.py
"""
from __future__ import annotations

import glob
import os
import shutil
import subprocess
import sys
from pathlib import Path

HUB = "hub2"
HUB_SUP = "/home/projects1/thesis_s204692_s204581/nsp3_supply_dec29"
LOCAL_TMP = Path("/tmp/opencode/nsp3_supply_out")
DEST = Path("data/processed/nsp3_supply_dec29")
MANIFEST = Path("data/processed/nsp3_supply_dec29_manifest.csv")
FASTA = Path("/tmp/opencode/supply_dec29.fasta")


def sh(cmd: list[str]) -> str:
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"FATAL: {' '.join(cmd)}\n{r.stderr[-2000:]}")
    return r.stdout


def read_fasta(p: Path) -> dict[str, str]:
    seqs, uid, buf = {}, None, []
    for line in p.read_text().splitlines():
        if line.startswith(">"):
            if uid:
                seqs[uid] = "".join(buf)
            uid, buf = line[1:].strip(), []
        else:
            buf.append(line.strip())
    if uid:
        seqs[uid] = "".join(buf)
    return seqs


def main() -> None:
    fasta = read_fasta(FASTA)
    print("fasta uids:", len(fasta))

    # sanity on hub: job gone + csvs present
    st = sh(["ssh", "-o", "BatchMode=yes", HUB,
             f"squeue -j 504213 -h -o %T 2>/dev/null | head -1"]).strip()
    n_hub = int(sh(["ssh", "-o", "BatchMode=yes", HUB,
                    f"find {HUB_SUP}/out -name '*.csv' 2>/dev/null | wc -l"]).strip())
    print(f"job state: '{st or 'finished'}' | hub csvs: {n_hub}")
    if st and st not in ("COMPLETING",):
        sys.exit("FATAL: job still running/queued — wait for it to finish")
    if n_hub == 0:
        sys.exit("FATAL: no output csvs on hub — check nsp3_supply_504213.{out,err}")

    # fetch
    if LOCAL_TMP.exists():
        shutil.rmtree(LOCAL_TMP)
    sh(["scp", "-o", "BatchMode=yes", "-r",
        f"{HUB}:{HUB_SUP}/out", str(LOCAL_TMP)])
    csvs = glob.glob(str(LOCAL_TMP / "**" / "*.csv"), recursive=True)
    print("downloaded csvs:", len(csvs))

    # map uid -> csv by sequence match (bulletproof vs folder naming)
    import pandas as pd
    DEST.mkdir(parents=True, exist_ok=True)
    mapped, bad = {}, []
    for c in csvs:
        t = pd.read_csv(c)
        t.columns = [x.strip() for x in t.columns]
        seq = "".join(t["seq"].astype(str).tolist())
        hits = [u for u, s in fasta.items() if s == seq]
        if len(hits) != 1:
            bad.append((c, len(hits)))
            continue
        mapped[hits[0]] = c
    print("mapped by exact sequence:", len(mapped), "| unmapped:", len(bad))
    if bad:
        print("  examples:", bad[:3])

    missing = sorted(set(fasta) - set(mapped))
    if missing:
        sys.exit(f"FATAL: {len(missing)} fasta uids have no output: {missing[:8]}")

    # flatten + verify length
    for uid, src in mapped.items():
        t = pd.read_csv(src)
        if len(t) != len(fasta[uid]):
            sys.exit(f"FATAL: {uid}: {len(t)} residues != fasta {len(fasta[uid])}")
        shutil.copy(src, DEST / f"{uid}.csv")

    # append manifest rows
    import csv as csvmod
    have = set()
    if MANIFEST.exists():
        with open(MANIFEST) as f:
            have = {row["uid"] for row in csvmod.DictReader(f)}
    new_rows = [{"uid": u, "path": str(DEST / f"{u}.csv"),
                 "source": "fresh_dec29"} for u in sorted(fasta) if u not in have]
    with open(MANIFEST, "a", newline="") as f:
        w = csvmod.DictWriter(f, fieldnames=["uid", "path", "source"])
        w.writerows(new_rows)
    print(f"manifest: appended {len(new_rows)} fresh_dec29 rows")
    with open(MANIFEST) as f:
        total = sum(1 for _ in csvmod.DictReader(f))
    print(f"manifest total rows: {total}")
    print("DONE — ready for 09_extract_structural_width5.R")


if __name__ == "__main__":
    main()
