#!/usr/bin/env Rscript
# 09_extract_structural_width5.R
#
# Phase-1 splice extraction (flank-aggregate width fix): recompute the 49
# structural columns of the h6 split table at FLANK_SIZE=5 by re-running the
# pipeline's own extractors (functions.R) against the h6 table's already
# 5-based coordinates.
#
# Why a splice instead of a pipeline rerun: the h6 split (rows, folds,
# homology, full_context, positional cols) must stay byte-identical; only the
# structural values change. Dedup/homology never sees structural values, so
# per-row re-extraction cannot disturb the split.
#
# Per-residue sources:
#   * data/processed/nsp3/batch_{1,2,3}  — the sole surviving h0201
#     NetSurfP-3.0 outputs (Mar-16 run; the Sep-9 H100 outputs were deleted
#     cluster-wide). Short-name folders only, exactly what
#     build_nsp3_path_lookup() keys on. NOTE: never point this script at a
#     hub2 checkout — data/processed/nsp3 there contains a0101_batch_* allele
#     outputs that would contaminate the lookup.
#   * supply manifest (CSV: uid,path,source) — per-residue csvs for h6
#     proteins missing from the Mar batches:
#       - long_local: 45 isoform accessions whose Mar output lives in
#         long-name folders (seq-verified: peptide == seq[start..end])
#       - fresh_dec29: 184 proteins re-run through NetSurfP-3.0 on hub2
#         (job 504199), fasta built from this table's own `sequence` column
#         so residue numbering is guaranteed to align.
#   * data/processed/structures/alphafold/*.pdb — pLDDT pool, md5-identical
#     to the hub2 pool, byte-exact for pLDDT features.
#
# Inputs : data/processed/df_all_with_folds_flank5_rmdup_updated_h6_pepcut1.csv
#          data/processed/nsp3_supply_dec29_manifest.csv
# Output : data/processed/hc_width5_extract_h6.csv
#          (row_index + key + 49 structural cols; NO table is modified here —
#           the Python merge performs validation + in-place write.)
#
# Usage (repo root):
#   Rscript src/pipeline/R/09_extract_structural_width5.R

suppressPackageStartupMessages(library(tidyverse))
suppressPackageStartupMessages(library(data.table))

Sys.setenv(FLANK_SIZE = "5")
FLANK_SIZE <- 5L

source("src/pipeline/r/functions.R")

stopifnot(
  dir.exists("data/processed"),
  file.exists("data/processed/df_all_with_folds_flank5_rmdup_updated_h6_pepcut1.csv")
)

H6   <- "data/processed/df_all_with_folds_flank5_rmdup_updated_h6_pepcut1.csv"
MAN  <- "data/processed/nsp3_supply_dec29_manifest.csv"
OUT  <- "data/processed/hc_width5_extract_h6.csv"

t0 <- Sys.time()
cat("=== 09_extract_structural_width5 | FLANK_SIZE =", FLANK_SIZE, "===\n")

# ── 1. Load h6 (keys + coords only) ─────────────────────────────────────────
tab <- fread(
  H6,
  select = c(
    "peptide", "uniprot_id", "start", "end", "pep_length",
    "n_flank_len_real", "c_flank_len_real",
    "nflank_start", "nflank_end", "cflank_start", "cflank_end",
    "full_context"
  )
) |>
  as_tibble() |>
  mutate(row_index = row_number() - 1L)   # 0-based, matches the Python merge

stopifnot(nrow(tab) == 45278L)
stopifnot(all(tab$pep_length == 9L))
stopifnot(all(nchar(tab$full_context) == 2L * FLANK_SIZE + 9L))
stopifnot(all(tab$n_flank_len_real <= FLANK_SIZE),
          all(tab$c_flank_len_real <= FLANK_SIZE))
stopifnot(!any(duplicated(tab[, c("uniprot_id", "start", "end", "peptide")])))
stopifnot(all(tab$nflank_start == tab$start - tab$n_flank_len_real),
          all(tab$nflank_end   == tab$start - 1L),
          all(tab$cflank_start == tab$end + 1L),
          all(tab$cflank_end   == tab$end + tab$c_flank_len_real))
cat("h6 loaded:", nrow(tab), "rows |",
    n_distinct(tab$uniprot_id), "proteins | asserts OK\n")

# ── 2. NSP3 per-residue pool (Mar batches + supply) ─────────────────────────
cat("\nScanning NSP3 outputs...\n")
path_df <- build_nsp3_path_lookup()
stopifnot(!any(grepl("a0101", path_df$path)))   # hub allele outputs must never leak in
cat("NSP3 csvs found:", nrow(path_df), "\n")

needed <- unique(tab$uniprot_id)

path_needed <- path_df |> filter(uniprot_id %in% needed)
if (anyDuplicated(path_needed$uniprot_id)) {
  dup <- path_needed$uniprot_id[duplicated(path_needed$uniprot_id)]
  stop("Duplicate NSP3 entries for: ", paste(unique(dup), collapse = ", "),
       " — would double-count residues; investigate before extracting")
}
nsp3_data <- path_needed |>
  mutate(data = map2(path, uniprot_id, read_nsp3_csv)) |>
  select(data) |>
  unnest(data)
cat("Mar-batch residues loaded:", nrow(nsp3_data), "\n")

# supply: manifest entries OVERRIDE the Mar pool. Every manifest csv was
# built from THIS table's own `sequence` column (or sequence-verified), so it
# is alignment-exact; the Mar pool contains 2 sequence-version-drift proteins
# (Q8WX92, Q13421) whose peptides misalign at the table's coordinates.
covered <- unique(nsp3_data$uniprot)
cat("Covered by Mar batches:", length(covered), "/",
    length(needed), "\n")

stopifnot(file.exists(MAN))
man <- fread(MAN, colClasses = "character") |> as_tibble()
stopifnot(all(c("uid", "path", "source") %in% names(man)))
sup <- man |> filter(uid %in% needed)
if (nrow(sup) == 0L) {
  stop("manifest has no entries for the needed proteins")
}
cat("Supplying", nrow(sup), "proteins from manifest (",
    paste(unique(sup$source), collapse = ", "), ") — overriding Mar pool for these uids...\n")
sup_data <- sup |>
  mutate(data = map2(path, uid, read_nsp3_csv)) |>
  select(data) |>
  unnest(data)
nsp3_data <- nsp3_data |> filter(!uniprot %in% sup$uid)
nsp3_data <- bind_rows(nsp3_data, sup_data)

nsp3_split <- split(nsp3_data, nsp3_data$uniprot)
stopifnot(all(needed %in% names(nsp3_split)))
cat("NSP3 pool complete:", length(nsp3_split), "proteins\n")

# ── 3. Sequence-position gate (source-uid alignment proof) ──────────────────
# For every row: the NSP3 per-residue sequence at [start..end] must equal the
# peptide. Guards against any uid being mapped to the wrong protein's data
# (especially across the long-name / fresh-supply entries).
cat("\nSequence-position gate (peptide == seq[start..end])...\n")
seq_ok <- tab |>
  mutate(ok = pmap_lgl(
    list(uniprot_id, start, end, peptide),
    function(uid, s, e, pep) {
      res <- nsp3_split[[uid]]
      rows <- res[res$n >= s & res$n <= e, ]
      nrow(rows) == (e - s + 1L) &&
        paste0(rows$seq, collapse = "") == pep
    }
  )) |> pull(ok)
bad_seq <- tab$peptide[!seq_ok]
if (length(bad_seq) > 0L) {
  stop("Sequence gate FAILED for ", length(bad_seq), " rows; first: ",
       paste(head(bad_seq, 6), collapse = ", "))
}
cat("Sequence gate passed for all", nrow(tab), "rows\n")

# ── 4. pLDDT pool ────────────────────────────────────────────────────────────
cat("\nBuilding pLDDT lookup from AlphaFold PDBs...\n")
plddt_lookup_split <- build_plddt_lookup(
  proteins_needed = needed,
  dir = "data/processed/structures/alphafold/"
)
stopifnot(all(needed %in% names(plddt_lookup_split)))

# ── 5. Extraction (06/07 mirrors, FLANK_SIZE = 5) ───────────────────────────
cat("\nRSA / disorder (extract_nsp3_windows)...\n")
rsa_dis <- tab |>
  mutate(feats = pmap(
    list(uniprot_id, nflank_start, nflank_end, start, end,
         cflank_start, cflank_end),
    extract_nsp3_windows,
    nsp3_split = nsp3_split, flank_size = FLANK_SIZE,
    .progress = TRUE
  )) |>
  unnest(feats)

cat("\nQ8 points + transitions (extract_nsp3_q8_features)...\n")
q8 <- tab |>
  mutate(q8 = pmap(
    list(uniprot_id, nflank_start, nflank_end, start, end,
         cflank_start, cflank_end),
    extract_nsp3_q8_features,
    nsp3_split = nsp3_split, flank_size = FLANK_SIZE,
    .progress = TRUE
  )) |>
  unnest(q8)

cat("\npLDDT (extract_plddt_vector / _imputed, 07 mirror)...\n")
plddt <- tab |>
  mutate(
    p1 = pmap(
      list(uniprot_id, start, start),
      extract_plddt_vector, lookup_split = plddt_lookup_split
    ),
    p9 = pmap(
      list(uniprot_id, end, end),
      extract_plddt_vector, lookup_split = plddt_lookup_split
    ),
    vec_peptide = pmap(
      list(uniprot_id, start, end),
      extract_plddt_vector, lookup_split = plddt_lookup_split
    ),
    vec_nflank = pmap(
      list(uniprot_id, nflank_start, nflank_end, p1),
      function(uid, s, e, fb)
        extract_plddt_imputed(uid, s, e, plddt_lookup_split,
                              FLANK_SIZE, "left", fb)
    ),
    vec_cflank = pmap(
      list(uniprot_id, cflank_start, cflank_end, p9),
      function(uid, s, e, fb)
        extract_plddt_imputed(uid, s, e, plddt_lookup_split,
                              FLANK_SIZE, "right", fb)
    ),
    mean_plddt_peptide = map_dbl(vec_peptide, ~ mean(.x, na.rm = TRUE)),
    mean_plddt_nflank  = map_dbl(vec_nflank,  ~ mean(.x, na.rm = TRUE)),
    mean_plddt_cflank  = map_dbl(vec_cflank,  ~ mean(.x, na.rm = TRUE))
  ) |>
  select(mean_plddt_peptide, mean_plddt_nflank, mean_plddt_cflank)

# ── 6. Assemble + write ──────────────────────────────────────────────────────
out <- bind_cols(
  tab |> select(row_index, uniprot_id, start, end, peptide),
  rsa_dis |> select(
    mean_rsa_peptide, mean_disorder_peptide,
    mean_rsa_nflank, mean_disorder_nflank,
    mean_rsa_cflank, mean_disorder_cflank
  ),
  q8 |> select(starts_with("q8point_"), starts_with("q8trans_")),
  plddt
)
stopifnot(nrow(out) == 45278L, ncol(out) == 5L + 49L)
stopifnot(!any(duplicated(out$row_index)))

readr::write_csv(out, OUT)
cat("\nWrote", OUT, ":", nrow(out), "rows x", ncol(out), "cols\n")
cat("Elapsed:", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1),
    "min\n")
cat("DONE. Next: python splice merge (validation + in-place write).\n")
