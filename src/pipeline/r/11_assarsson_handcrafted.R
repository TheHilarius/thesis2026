#!/usr/bin/env Rscript
# 11_assarsson_handcrafted.R
#
# Assarsson external-validation HANDCRAFTED feature table (session 2 of the
# external-validation campaign). Produces:
#   data/processed/df_handcrafted_assarsson.csv
#     = peptide + label + EXACTLY the 56 handcrafted columns of the width-5
#       champion contract
#       runs/xgb_optuna_validation_full_hc_width5/models/flat/
#       xgb_handcrafted_blosum50_flat_xgblr0p02n5000_feature_names.json
#       (455 = 56 handcrafted + 399 blosum50; the blosum50 component is the
#       existing df_blosum50_assarsson.csv).
#   data/processed/assarsson_handcrafted_missing_ledger.csv
#     = missing-source protein ledger (NA provenance).
#
# EXACT-TRAINING-PARITY GUARANTEE: structural values are computed by the
# SAME extractors over the SAME width-5 geometry as the spliced h6 training
# table that produced the champion — this script is a thin adaptation of
# 09_extract_structural_width5.R (the Phase-1 splice extractor): same
# functions.R extract_nsp3_windows / extract_nsp3_q8_features /
# extract_plddt_imputed calls at FLANK_SIZE = 5, same P1/P9 fallbacks,
# same sequence-position gate (peptide == seq[start..end]).
#
# Differences vs 09 (forced by the external-set guards, documented here
# and in the manifest):
#   * Input = df_assarsson.csv (104 rows, fold = -1, 9- AND 10-mers; the
#     31 10-mers are PARKED — session 3 filters pep_length == 9 at scoring).
#   * Rows must survive: proteins without NSP3 coverage (130-5000 aa
#     training filter) or without an AlphaFold model get NA structural
#     features + a ledger row — NOT dropped (06's left-join NA convention
#     for missing sources; 07's row-drop never applies to the external set).
#   * n_pad / c_pad use the width-5 formula of the FIXED 04_modelling
#     (flank width inferred from full_context; 19 -> 5):
#     n_pad = 5 - min(5, start - 1); c_pad = 5 - min(5, protein_length - end).
#   * 10-mers: extract_nsp3_windows hardcodes the peptide aggregate at
#     target_len 9 (mean over the first 9 residues) — shared-code semantics
#     kept VERBATIM; deviation recorded in the ledger notes.
#
# Per-residue sources:
#   * NSP3: data/processed/nsp3/assarsson_batch_* (fresh hub2 run; fasta
#     built from df_assarsson.csv's own `sequence` column, so residue
#     numbering is alignment-exact). The shared root also holds
#     a0101_batch_* dirs; the needed-uid filter makes contamination
#     impossible (vaccinia accessions are disjoint from the human set)
#     and a hard assert re-verifies it.
#   * pLDDT: data/processed/structures/assarsson_af/alphafold/ (fresh
#     AFDB fetch) with the shared legacy pool as fallback dir.
#
# Usage (repo root, hub2 login node — R + tidyverse verified there):
#   Rscript src/pipeline/r/11_assarsson_handcrafted.R

suppressPackageStartupMessages(library(tidyverse))
suppressPackageStartupMessages(library(data.table))

Sys.setenv(FLANK_SIZE = "5")
FLANK_SIZE <- 5L

source("src/pipeline/r/functions.R")

IN      <- "data/processed/df_assarsson.csv"
OUT     <- "data/processed/df_handcrafted_assarsson.csv"
LEDGER  <- "data/processed/assarsson_handcrafted_missing_ledger.csv"
CONTRACT <- paste0(
  "runs/xgb_optuna_validation_full_hc_width5/models/flat/",
  "xgb_handcrafted_blosum50_flat_xgblr0p02n5000_feature_names.json")
AF_DIRS <- c(
  "data/processed/structures/assarsson_af/alphafold/",  # fresh AFDB fetch
  "data/processed/structures/alphafold/"                # shared legacy pool (fallback)
)

stopifnot(file.exists(IN), file.exists(CONTRACT))

t0 <- Sys.time()
cat("=== 11_assarsson_handcrafted | FLANK_SIZE =", FLANK_SIZE, "===\n")

# ── 0. Contract (champion feature_names.json) ───────────────────────────────
raw_txt <- paste(readLines(CONTRACT), collapse = "\n")
contract_names <- regmatches(raw_txt, gregexpr('"[^"]+"', raw_txt))[[1]]
contract_names <- gsub('"', "", contract_names, fixed = TRUE)
hc_names <- contract_names[!grepl("^(N|P|C)\\d+_", contract_names)]
stopifnot(length(contract_names) == 455L, length(hc_names) == 56L)
cat("Contract: 455 features | handcrafted block:", length(hc_names), "\n")

# ── 1. Load the Assarsson table (keys + coords) ─────────────────────────────
tab <- fread(
  IN,
  select = c(
    "peptide", "label", "pep_length", "uniprot_id", "start", "end",
    "protein_length", "n_flank_len_real", "c_flank_len_real",
    "full_context", "rel_distance_from_c_terminus", "n_pad_len", "c_pad_len"
  )
) |>
  as_tibble()

# 06/09 coordinate identities (df_assarsson.csv does not carry the
# *flank_* columns; 06 computes them from the same formulas).
tab <- tab |>
  mutate(
    nflank_start = start - n_flank_len_real,
    nflank_end   = start - 1L,
    cflank_start = end + 1L,
    cflank_end   = end + c_flank_len_real
  )

stopifnot(nrow(tab) == 104L)
stopifnot(all(tab$pep_length %in% c(9L, 10L)))
stopifnot(all(nchar(tab$full_context) %in%
                c(2L * FLANK_SIZE + 9L, 2L * FLANK_SIZE + 10L)))
stopifnot(all(tab$n_flank_len_real <= FLANK_SIZE),
          all(tab$c_flank_len_real <= FLANK_SIZE))
stopifnot(!any(duplicated(tab$peptide)))   # 14 joins one_to_one on peptide
stopifnot(sum(tab$label == 1L) == 65L, sum(tab$label == 0L) == 39L)
cat("Assarsson loaded:", nrow(tab), "rows |",
    n_distinct(tab$uniprot_id), "proteins |",
    "9-mers:", sum(tab$pep_length == 9L),
    "| 10-mers (parked):", sum(tab$pep_length == 10L), "\n")
cat("Labels: pos =", sum(tab$label == 1L), "| neg =", sum(tab$label == 0L), "\n")

# ── 2. NSP3 per-residue pool (assarsson batches, shared root) ────────────────
cat("\nScanning NSP3 outputs...\n")
path_df <- build_nsp3_path_lookup() |>
  # allele outputs (a0101_batch_*) never serve the assarsson set — one or
  # more vaccinia accessions also appear in the a0101 IEDB pull; the
  # assarsson fresh run is the alignment-gated source (sequence gate below)
  filter(!grepl("a0101_batch", path))
needed  <- unique(tab$uniprot_id)
path_needed <- path_df |> filter(uniprot_id %in% needed)
stopifnot(!any(grepl("a0101", path_needed$path)))
if (anyDuplicated(path_needed$uniprot_id)) {
  dup <- path_needed$uniprot_id[duplicated(path_needed$uniprot_id)]
  stop("Duplicate NSP3 entries for: ", paste(unique(dup), collapse = ", "))
}
cat("NSP3 entries for needed proteins:", nrow(path_needed), "/",
    length(needed), "\n")

nsp3_data <- path_needed |>
  mutate(data = map2(path, uniprot_id, read_nsp3_csv)) |>
  select(data) |>
  unnest(data)
nsp3_split <- split(nsp3_data, nsp3_data$uniprot)
nsp3_missing <- setdiff(needed, names(nsp3_split))
if (length(nsp3_missing) > 0L) {
  cat("NSP3 MISSING (training length-filter 130-5000 or no run):",
      paste(nsp3_missing, collapse = ", "), "\n")
}

# ── 3. Sequence-position gate (covered rows only) ────────────────────────────
cat("\nSequence-position gate (peptide == seq[start..end])...\n")
gate <- tab |>
  filter(uniprot_id %in% names(nsp3_split)) |>
  mutate(ok = pmap_lgl(
    list(uniprot_id, start, end, peptide),
    function(uid, s, e, pep) {
      res <- nsp3_split[[uid]]
      rows <- res[res$n >= s & res$n <= e, ]
      nrow(rows) == (e - s + 1L) &&
        paste0(rows$seq, collapse = "") == pep
    }
  )) |> pull(ok)
if (!all(gate)) stop("Sequence gate FAILED for ", sum(!gate), " rows")
cat("Sequence gate passed for all", length(gate), "covered rows\n")

# ── 4. pLDDT pool (fresh AFDB fetch + shared pool fallback) ─────────────────
cat("\nBuilding pLDDT lookup from AlphaFold PDBs...\n")
plddt_lookup_split <- list()
for (d in AF_DIRS) {
  plddt_lookup_split <- c(
    plddt_lookup_split,
    build_plddt_lookup(proteins_needed = needed, dir = d)
  )
}
plddt_missing <- setdiff(needed, names(plddt_lookup_split))
cat("pLDDT covered:", length(names(plddt_lookup_split)), "/", length(needed))
if (length(plddt_missing) > 0L) {
  cat(" | MISSING (no AFDB model):", paste(plddt_missing, collapse = ", "))
}
cat("\n")

# ── 5. Extraction (06/07 mirrors, FLANK_SIZE = 5 — verbatim 09 blocks) ──────
cat("\nRSA / disorder (extract_nsp3_windows)...\n")
rsa_dis <- tab |>
  mutate(feats = pmap(
    list(uniprot_id, nflank_start, nflank_end, start, end,
         cflank_start, cflank_end),
    extract_nsp3_windows,
    nsp3_split = nsp3_split, flank_size = FLANK_SIZE
  )) |>
  unnest(feats)

cat("\nQ8 points + transitions (extract_nsp3_q8_features)...\n")
q8 <- tab |>
  mutate(q8 = pmap(
    list(uniprot_id, nflank_start, nflank_end, start, end,
         cflank_start, cflank_end),
    extract_nsp3_q8_features,
    nsp3_split = nsp3_split, flank_size = FLANK_SIZE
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

# ── 6. n_pad / c_pad (width-5 formula of the FIXED 04_modelling) ────────────
tab <- tab |>
  mutate(
    n_pad = FLANK_SIZE - pmin(FLANK_SIZE, as.integer(start) - 1L),
    c_pad = FLANK_SIZE - pmin(FLANK_SIZE,
                              as.integer(protein_length) - as.integer(end))
  )

# ── 7. Assemble (peptide + label + the 56 contract cols, contract order) ─────
hc <- bind_cols(
  tab |> select(peptide, label,
               n_flank_len_real, c_flank_len_real,
               rel_distance_from_c_terminus, n_pad_len, c_pad_len,
               n_pad, c_pad),
  rsa_dis |> select(
    mean_rsa_peptide, mean_disorder_peptide,
    mean_rsa_nflank, mean_disorder_nflank,
    mean_rsa_cflank, mean_disorder_cflank
  ),
  q8 |> select(starts_with("q8point_"), starts_with("q8trans_")),
  plddt
)

# missing-protein rows carry NaN from the all-NA pLDDT imputation —
# normalize to NA (06's na_row convention)
hc <- hc |> mutate(across(where(is.numeric), ~ ifelse(is.nan(.x), NA, .x)))

stopifnot(nrow(hc) == 104L)
stopifnot(setequal(names(hc), c("peptide", "label", hc_names)))
hc <- hc[, c("peptide", "label", hc_names)]
cat("\nContract check: 56 handcrafted cols present, ordered per",
    "feature_names.json — OK\n")

# ── 8. NA ledger ─────────────────────────────────────────────────────────────
na_counts <- hc |>
  summarise(across(where(is.numeric), ~ sum(is.na(.x)))) |>
  pivot_longer(everything(), names_to = "column", values_to = "n_na") |>
  filter(n_na > 0)
cat("\nNA counts per column (allowed ONLY from missing NSP3/AF sources):\n")
if (nrow(na_counts) == 0L) cat("  none\n") else print(as.data.frame(na_counts))

n_rows <- function(u) sum(tab$uniprot_id == u)
ledger <- bind_rows(
  tibble(uniprot_id = nsp3_missing,
         reason = "no_nsp3 (130-5000 aa training filter or no run)",
         n_rows = map_int(nsp3_missing, n_rows)),
  tibble(uniprot_id = setdiff(plddt_missing, nsp3_missing),
         reason = "no_afdb_model (pLDDT only)",
         n_rows = map_int(setdiff(plddt_missing, nsp3_missing), n_rows))
)
write_csv(ledger, LEDGER)
cat("Missing-source ledger:", nrow(ledger),
    "proteins ->", LEDGER, "\n")

# ── 9. Write + summary ──────────────────────────────────────────────────────
write_csv(hc, OUT)
cat("\nWrote", OUT, ":", nrow(hc), "rows x", ncol(hc), "cols\n")
cat("  9-mers:", sum(tab$pep_length == 9L),
    "| 10-mers (PARKED, survive for the later pass):",
    sum(tab$pep_length == 10L), "\n")
cat("  Labels: pos =", sum(hc$label == 1L), "| neg =", sum(hc$label == 0L), "\n")
cat("  10-mer note: peptide aggregates use the first 9 residues",
    "(extract_nsp3_windows target_len 9, shared-code semantics).\n")
cat("Elapsed:", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1),
    "min\n")
cat("DONE. Next: 14_predict_external --dataset assarsson --features",
    "handcrafted_blosum50 --run-tag",
    "xgb_handcrafted_blosum50_flat_xgblr0p02n5000 (session 3).\n")
