# Assarsson external-validation prep — session-2 manifest

Status: **COMPLETE** (2027-01-01). Handcrafted + AA-encoding tables for the
Assarsson 9-mer external-validation campaign, built against the **width-5
champion contract** `xgb_handcrafted_blosum50_flat_xgblr0p02n5000`
(`runs/xgb_optuna_validation_full_hc_width5/models/flat/`).

## Deliverables (all on hub2, `data/processed/`)

| file | content |
|---|---|
| `df_assarsson.csv` | meta table: 104 rows, fold = -1, 19-mer (20 for 10-mers), all 14-required meta cols |
| `df_blosum50_assarsson.csv` | peptide + label + 399 BLOSUM50 features (N5..N1/P1..P9/C1..C5 × 21) |
| `df_handcrafted_assarsson.csv` | peptide + label + EXACTLY the 56 handcrafted contract columns, contract order |

Row counts (asserted in the build + re-validated independently):
104 rows = **73 9-mers + 31 10-mers (PARKED)**; labels 65 pos / 39 neg;
104 unique peptides (14's `validate="one_to_one"` join holds).

## 9-mer / 10-mer parking note

Scoring is **9-mers only** for now (73 rows, 47 pos / 26 neg at scoring
time via `pep_length == 9`). The 31 10-mers are parked but SURVIVE in every
table for a later pass. 10-mer peptide-side aggregates use the first 9
residues (`extract_nsp3_windows` hardcoded `target_len = 9` — shared-code
semantics kept verbatim); flanks/Q8 use their true coordinates.

## Conventions (exact-training-parity)

- Structural values computed by the **same extractors over the same width-5
  geometry as the spliced h6 training table**: `11_assarsson_handcrafted.R`
  is a thin adaptation of `09_extract_structural_width5.R` (the Phase-1
  splice extractor that produced the champion's training values) — same
  `functions.R` calls (`extract_nsp3_windows`, `extract_nsp3_q8_features`,
  `extract_plddt_imputed`) at `FLANK_SIZE = 5`, same P1/P9 fallbacks, same
  sequence-position gate (peptide == seq[start..end], passed for all 98
  covered rows).
- `n_pad` / `c_pad`: **width-5 formula of the fixed `04_modelling`**
  (`n_pad = 5 - min(5, start-1)`, `c_pad = 5 - min(5, protein_length-end)`)
  — the formula the champion trained under. Zero mismatches on re-check.
  (Original gotcha: pre-fix runs synthesized these at hardcoded 10 —
  documented in `docs/r_pipeline_flank_flag_plan.md`; the old locked M6
  carries that convention, which is why the campaign scores the NEW
  champion.)
- `n_pad_len`/`c_pad_len`/`n_flank_len_real`/`c_flank_len_real`/
  `rel_distance_from_c_terminus`: passthrough from `df_assarsson.csv`
  (verified byte-consistent). No NetMHCpan columns, no
  `rel_distance_from_n_terminus` — per the contract.
- Contract check: 56 handcrafted columns present, ordered per the
  champion's `feature_names.json` (455 = 56 + 399; names identical to the
  old champion's contract).

## NSP3 (NetSurfP-3.0)

- Input: `data/raw/fasta/assarsson_proteins.fasta` built from
  `df_assarsson.csv`'s own `sequence` column (34 proteins, pipe headers) →
  alignment-exact residue numbering.
- Clean: `nsp3_clean_fasta.sh assarsson` — training-identical 130–5000 aa
  filter: **33 kept / 1 skipped (Q76ZQ3, 90 aa)**.
- Run: job **517872**, compute05 (H100), 33 sequences in 8.1 s.
  Receipts: `logs/netsurfp/assarsson_nsp3_517872.{out,err}`.
  Outputs: `data/processed/nsp3/assarsson_batch_/` (shared root,
  assarsson-prefixed dir).
- **Env note**: the legacy `nsp3_gpu` conda env (partner ENTER) was deleted
  in the Dec-28 home cleanup. The run used the recipe proven by
  `nsp3_supply_v5.sh` (Dec-29): `env_nsp3_supply` overlay (fair-esm 2.0.0 +
  torchvision 0.26) over `env_esmc6b` (torch 2.11.0+cu130) via `PYTHONPATH`,
  exposed to `run_netsurfp3.sh` through the new `NSP3_PYTHON` override;
  GPU pinned to H100 (cu130 carries no sm_89/L40S image).
- Lookup guard: one or more vaccinia accessions ALSO appear in the
  `a0101_batch_*` outputs (a0101 IEDB pull included viral proteins) — the
  build excludes allele dirs from the lookup and hard-asserts no a0101
  path serves the Assarsson set; the sequence gate is the alignment proof.
- **NA policy (training convention)**: proteins without NSP3 coverage get
  NA structural features — Q76ZQ3 only (6 rows), imputed downstream by the
  saved fold artifacts at scoring. Ledger:
  `data/processed/assarsson_handcrafted_missing_ledger.csv`.

## AlphaFold pLDDT

- 34/34 proteins have models; `mean_plddt_*` complete for ALL 104 rows
  (0 NA, 0 partial coverage). Pool:
  `data/processed/structures/assarsson_af/alphafold/` (writable, own tree;
  shared legacy pool covers 0/34 as predicted).
- **fetch_structures.sh was updated** (both machines, committed): the 2026
  AFDB release migrated files to entity-ID naming (`AF-<numeric>-model_v1.pdb`)
  and the files edge rejects the default curl UA (403) — the script now
  sends a browser UA, uses `--compressed` (API responses arrive gzipped)
  and falls back to the prediction API for migrated entries. 34/34 fetched.
- **Convention caveat (documented deviation)**: the fetched models are the
  2026 AFDB release (ColabFold v1.6.2 / AlphaFold-PTM, provider NVDA). The
  v4-era files the training pool was built from are no longer served by
  AFDB (object store returns NoSuchKey), so pLDDT values carry
  release-generation drift vs training-time models. Best-available
  convention match; scorer treats them identically (CA B-factor parsing).

## Reproduction / receipts

- Code (committed both sides): `src/pipeline/r/11_assarsson_handcrafted.R`,
  `src/run/run_nsp3_assarsson_slurm.sh`, `src/tools/netsurfp/`
  `{nsp3_clean_fasta,prepare_nsp3_batches,run_netsurfp3}.sh` (assarsson
  cases + `NSP3_PYTHON` override), `src/fetch/fetch_structures.sh`
  (AFDB-2026 fixes).
- NSP3 receipts: `logs/netsurfp/assarsson_nsp3_517872.*`
- AF receipts: `data/processed/structures/assarsson_af/logs/`
  (`fetch_log_assarsson.tsv`, fetch lists; missing ledger empty)
- NA ledger: `data/processed/assarsson_handcrafted_missing_ledger.csv`
  (single row: Q76ZQ3, no_nsp3, 6 rows)

## Hand-off (session 3)

Scoring the hc arm (E):

```bash
THESIS_ALLELE unset; hub2 repo root
python src/pipeline/python/14_predict_external.py --dataset assarsson \
  --run-tag xgb_handcrafted_blosum50_flat_xgblr0p02n5000 \
  --model xgb --features handcrafted_blosum50
```

Prereqs all present: `df_assarsson.csv` (meta),
`df_blosum50_assarsson.csv` (blosum50 component),
`df_handcrafted_assarsson.csv` (handcrafted component). 14 joins per
component CSV `one_to_one` on peptide, takes feature columns verbatim
from the run's `feature_names.json`, filters to 9-mers at scoring.
Then rerun `17_assarsson_package.py` for the final 6-model table.
