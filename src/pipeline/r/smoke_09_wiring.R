#!/usr/bin/env Rscript
# smoke_09_wiring.R — fail-fast wiring check for 09_extract_structural_width5.R
# Exercises every extractor family + the supply path on a handful of rows
# WITHOUT the full 45k-row extraction. Run before the real thing:
#   Rscript src/pipeline/R/smoke_09_wiring.R
suppressPackageStartupMessages(library(tidyverse))
suppressPackageStartupMessages(library(data.table))
Sys.setenv(FLANK_SIZE = "5")
FLANK_SIZE <- 5L
source("src/pipeline/r/functions.R")

H6 <- "data/processed/df_all_with_folds_flank5_rmdup_updated_h6_pepcut1.csv"
MAN <- "data/processed/nsp3_supply_dec29_manifest.csv"

tab <- fread(H6, select = c("peptide", "uniprot_id", "start", "end",
                            "n_flank_len_real", "c_flank_len_real",
                            "nflank_start", "nflank_end",
                            "cflank_start", "cflank_end")) |>
  as_tibble()

path_df <- build_nsp3_path_lookup()
cat("lookup rows:", nrow(path_df),
    "| dashed-isoform keys present:",
    sum(grepl("-", path_df$uniprot_id)), "\n")

# probe rows: 1 canonical Mar protein + isoform rows (dashed keys)
iso_uids <- unique(tab$uniprot_id)[grepl("-",
  unique(tab$uniprot_id))][1:2]
rows <- tab |>
  filter(
    (uniprot_id == "O14730" & peptide == "KLSNHVFNA") |
    uniprot_id %in% iso_uids
  ) |>
  distinct(uniprot_id, start, end, peptide, .keep_all = TRUE) |>
  head(5)
cat("probe rows:\n"); print(as.data.frame(rows))

mini <- path_df |>
  filter(uniprot_id %in% rows$uniprot_id) |>
  mutate(data = map2(path, uniprot_id, read_nsp3_csv)) |>
  select(data) |>
  unnest(data)
nsp3_split <- split(mini, mini$uniprot)
cat("mini pool proteins:", paste(names(nsp3_split), collapse = ", "), "\n")

ok_seq <- rows |>
  mutate(ok = pmap_lgl(list(uniprot_id, start, end, peptide),
    function(uid, s, e, pep) {
      res <- nsp3_split[[uid]]
      r <- res[res$n >= s & res$n <= e, ]
      nrow(r) == (e - s + 1L) && paste0(r$seq, collapse = "") == pep
    })) |> pull(ok)
cat("seq gate on probes:", all(ok_seq), "\n")

rsa <- rows |>
  mutate(feats = pmap(list(uniprot_id, nflank_start, nflank_end, start, end,
                           cflank_start, cflank_end),
                      extract_nsp3_windows,
                      nsp3_split = nsp3_split, flank_size = FLANK_SIZE)) |>
  unnest(feats)
q8 <- rows |>
  mutate(q8 = pmap(list(uniprot_id, nflank_start, nflank_end, start, end,
                        cflank_start, cflank_end),
                   extract_nsp3_q8_features,
                   nsp3_split = nsp3_split, flank_size = FLANK_SIZE)) |>
  unnest(q8)

plddt_lookup_split <- build_plddt_lookup(
  proteins_needed = rows$uniprot_id,
  dir = "data/processed/structures/alphafold/")
pl <- rows |>
  mutate(
    p1 = pmap(list(uniprot_id, start, start), extract_plddt_vector,
              lookup_split = plddt_lookup_split),
    p9 = pmap(list(uniprot_id, end, end), extract_plddt_vector,
              lookup_split = plddt_lookup_split),
    mean_plddt_peptide = pmap_dbl(list(uniprot_id, start, end),
      function(uid, s, e) mean(extract_plddt_vector(uid, s, e,
                                                    plddt_lookup_split),
                                na.rm = TRUE)),
    mean_plddt_nflank = pmap_dbl(list(uniprot_id, nflank_start, nflank_end, p1),
      function(uid, s, e, fb) mean(extract_plddt_imputed(uid, s, e,
                                    plddt_lookup_split, FLANK_SIZE, "left", fb),
                                   na.rm = TRUE)),
    mean_plddt_cflank = pmap_dbl(list(uniprot_id, cflank_start, cflank_end, p9),
      function(uid, s, e, fb) mean(extract_plddt_imputed(uid, s, e,
                                    plddt_lookup_split, FLANK_SIZE, "right", fb),
                                   na.rm = TRUE))
  ) |> select(mean_plddt_peptide, mean_plddt_nflank, mean_plddt_cflank)

res <- bind_cols(rows |> select(uniprot_id, peptide, start),
                 rsa |> select(-peptide, -uniprot_id, -start, -end,
                               -n_flank_len_real, -c_flank_len_real,
                               -nflank_start, -nflank_end,
                               -cflank_start, -cflank_end),
                 q8 |> select(starts_with("q8point_"), starts_with("q8trans_")),
                 pl)
cat("\n=== smoke extraction result ===\n")
print(as.data.frame(res[, c("uniprot_id", "peptide", "start",
                            "mean_rsa_peptide", "mean_rsa_nflank",
                            "mean_plddt_nflank",
                            "q8point_H_peptide", "q8point_H_nflank",
                            "q8trans_H_n_pep")]))
stopifnot(!anyNA(res$mean_rsa_peptide), !anyNA(res$mean_plddt_nflank))
cat("\nSMOKE OK — wiring verified (extractors, dashed-isoform keys, pLDDT).\n")
