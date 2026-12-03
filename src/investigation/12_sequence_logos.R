#!/usr/bin/env Rscript

# =============================================================================
# 12_sequence_logos.R — Sequence logo set (overall results, not run-specific)
#
# Usage:
#   Rscript src/investigation/12_sequence_logos.R
#   Rscript src/investigation/12_sequence_logos.R \
#     --data   data/processed/hla_a0101/df_all_with_folds.csv \
#     --prefix a0101_ --allele "HLA-A*01:01"
#
#   --data    input CSV with label + N*/P*/C* window columns
#             (default: 0201 df_all_with_folds.csv, N10..N1|P1..P9|C1..C10)
#             a0101 flank5 layout (N5..N1|P1..P9|C1..C5) auto-detected
#   --prefix  filename prefix for outputs (default "" = exact 0201 names)
#   --allele  tag prepended to plot titles (default "" = original titles)
#
# Outputs (all results/figures/logo/, no overwrites of existing files):
#   [prefix]differential_logo_<L>mer.png    diff PPM (Presented - Not Presented)
#   [prefix]differential_logo_<L>mer_trim5.png  same, flanks trimmed to ±5
#                                             (only when window > 19 cols)
#   [prefix]logo_presented_<L>mer.png       bits logo, label=1 only
#   [prefix]logo_not_presented_<L>mer.png   bits logo, label=0 only
#   [prefix]differential_logo_by_fold.png   multi-panel diff logo (fold QC,
#                                             only when a fold column exists)
#
# PPM math copied verbatim from 10_categorical_residue_analysis.R (sec. 6):
# per-column NA drop so terminus gaps don't skew probabilities.
# Fold panels come from df_all_with_folds.csv (homology-aware folds 0-5).
# =============================================================================

library(tidyverse)
library(ggseqlogo)
source("src/pipeline/r/functions.R")
set_working_directory()

dir.create("results/figures/logo", showWarnings = FALSE, recursive = TRUE)

# -----------------------------------------------------------------------------
# 0. CLI args — defaults reproduce the original 0201 run exactly
# -----------------------------------------------------------------------------
args <- commandArgs(trailingOnly = TRUE)
get_arg <- function(flag, default) {
  i <- match(flag, args)
  if (!is.na(i) && i < length(args)) args[i + 1] else default
}
data_path  <- get_arg("--data",   "data/processed/df_all_with_folds.csv")
out_prefix <- get_arg("--prefix", "")    # filename prefix, e.g. "a0101_"
allele_tag <- get_arg("--allele", "")    # prepended to plot titles

# -----------------------------------------------------------------------------
# 1. Data
# -----------------------------------------------------------------------------
df_folds <- read_csv(data_path, show_col_types = FALSE)

# Window columns auto-detected from the file so both layouts work:
#   0201 df_all_with_folds.csv — N10..N1 | P1..P9 | C1..C10 (29 cols)
#   a0101 df_all_with_folds.csv — N5..N1 | P1..P9 | C1..C5 (19 cols)
col_num <- function(cols) as.integer(sub("^[NPC]", "", cols))
n_flank_features <- grep("^N[0-9]+$", names(df_folds), value = TRUE)
n_flank_features <- n_flank_features[order(-col_num(n_flank_features))]
peptide_features <- grep("^P[0-9]+$", names(df_folds), value = TRUE)
peptide_features <- peptide_features[order(col_num(peptide_features))]
c_flank_features <- grep("^C[0-9]+$", names(df_folds), value = TRUE)
c_flank_features <- c_flank_features[order(col_num(c_flank_features))]
all_pos_features <- c(n_flank_features, peptide_features, c_flank_features)
window_len        <- length(all_pos_features)
mer_tag           <- paste0(window_len, "mer")
has_folds         <- "fold" %in% names(df_folds)

cat("Data:", data_path, "\n")
cat("Window:", window_len, "cols (",
    paste(n_flank_features[1], "…", n_flank_features[length(n_flank_features)],
          "| P1…P", length(peptide_features), "|",
          c_flank_features[1], "…", c_flank_features[length(c_flank_features)],
          ")\n", sep = ""))

aa_alphabet <- c("A","C","D","E","F","G","H","I","K","L",
                 "M","N","P","Q","R","S","T","V","W","Y")

df_clean <- df_folds %>%
  filter(!is.na(label)) %>%
  mutate(label = factor(label, levels = c(0, 1),
                        labels = c("Not Presented", "Presented"))) %>%
  mutate(across(all_of(all_pos_features), as.character))

cat("Rows:", nrow(df_clean), "\n")
if (has_folds) {
  print(table(df_clean$label, df_clean$fold))
} else {
  print(table(df_clean$label))
}

# -----------------------------------------------------------------------------
# 2. PPM helper (verbatim from script 10)
# -----------------------------------------------------------------------------
get_ppm_for_label <- function(df, label_val, cols, alphabet) {
  sub_df <- df |> filter(label == label_val)
  ppm <- sapply(cols, function(col) {
    vals <- na.omit(sub_df[[col]])
    counts <- table(factor(vals, levels = alphabet))
    counts / sum(counts)
  })
  rownames(ppm) <- alphabet
  return(ppm)
}

theme_logo_slide <- function() {
  theme_logo() +
    theme(
      plot.title = element_text(face = "bold", size = 16, hjust = 0.5),
      plot.subtitle = element_text(size = 12, hjust = 0.5, color = "grey30"),
      axis.text.x = element_text(size = 11, face = "bold", angle = 0),
      panel.grid.major.y = element_line(color = "grey90")
    )
}

lab_slide <- function(title, subtitle, y) {
  labs(title = title, subtitle = subtitle, y = y,
       x = "Sequence Position (N-Flank → Peptide → C-Flank)")
}

# Allele tag helper: no-op with default "" (original 0201 titles unchanged)
tt <- function(x) if (allele_tag == "") x else paste0(allele_tag, " — ", x)

# N|P and P|C divider positions, derived from the detected window layout
pep_start_x <- length(n_flank_features) + 0.5
pep_end_x   <- length(n_flank_features) + length(peptide_features) + 0.5

pos_dividers <- list(
  geom_hline(yintercept = 0, linetype = "solid", color = "black", linewidth = 0.5),
  geom_vline(xintercept = pep_start_x, linetype = "dashed", color = "grey50"),
  geom_vline(xintercept = pep_end_x,   linetype = "dashed", color = "grey50"),
  scale_x_continuous(breaks = seq_len(window_len), labels = all_pos_features)
)

# Figure width follows the window: 29 cols → 20 in (original), 19 cols → 14 in
fig_width <- if (window_len > 19) 20 else 14

# -----------------------------------------------------------------------------
# 3. Full-data PPMs
# -----------------------------------------------------------------------------
ppm_1 <- get_ppm_for_label(df_clean, "Presented",    all_pos_features, aa_alphabet)
ppm_0 <- get_ppm_for_label(df_clean, "Not Presented", all_pos_features, aa_alphabet)

# 3a. Differential logo (regeneration of the original, same math)
diff_ppm <- ppm_1 - ppm_0

p_diff <- ggseqlogo(diff_ppm, method = "custom") +
  pos_dividers +
  theme_logo_slide() +
  lab_slide(
    tt("Differential Sequence Logo: Presented vs. Not Presented"),
    "Top (Positive) = Enriched in Presented | Bottom (Negative) = Depleted in Presented",
    "Difference in Probability")

diff_fname <- paste0(out_prefix, "differential_logo_", mer_tag, ".png")
ggsave(file.path("results/figures/logo", diff_fname),
       plot = p_diff, width = fig_width, height = 5, dpi = 300)
cat("Saved:", file.path("results/figures/logo", diff_fname), "\n")

# 3a-2. Trimmed diff logo for slides: N5-N1 | P1-P9 | C1-C5 (19 ticks)
#       Only when the window is wider than 19 (at 19 cols it IS the full logo).
if (window_len > 19) {
  trim_feats <- c(paste0("N", 5:1), paste0("P", 1:9), paste0("C", 1:5))
  diff_trim <- diff_ppm[, trim_feats]

  p_diff_trim <- ggseqlogo(diff_trim, method = "custom") +
    geom_hline(yintercept = 0, linetype = "solid", color = "black", linewidth = 0.5) +
    geom_vline(xintercept = 5.5,  linetype = "dashed", color = "grey50") +
    geom_vline(xintercept = 14.5, linetype = "dashed", color = "grey50") +
    scale_x_continuous(breaks = 1:19, labels = trim_feats) +
    theme_logo_slide() +
    lab_slide(
      tt("Differential Sequence Logo: Presented vs. Not Presented"),
      "Top = Enriched in Presented | Bottom = Depleted in Presented (flanks trimmed to ±5)",
      "Difference in Probability")

  trim_fname <- paste0(out_prefix, "differential_logo_", mer_tag, "_trim5.png")
  ggsave(file.path("results/figures/logo", trim_fname),
         plot = p_diff_trim, width = 14, height = 5, dpi = 300)
  cat("Saved:", file.path("results/figures/logo", trim_fname), "\n")
}

# 3b. Per-class bits logos (absolute 0-2 bit scale)
p_pos <- ggseqlogo(ppm_1, method = "bits") +
  pos_dividers +
  theme_logo_slide() +
  lab_slide(
    tt("Sequence Logo: Presented Peptides (label = 1)"),
    "Bits of conservation within the presented class",
    "Bits")

pos_fname <- paste0(out_prefix, "logo_presented_", mer_tag, ".png")
ggsave(file.path("results/figures/logo", pos_fname),
       plot = p_pos, width = fig_width, height = 5, dpi = 300)
cat("Saved:", file.path("results/figures/logo", pos_fname), "\n")

p_neg <- ggseqlogo(ppm_0, method = "bits") +
  pos_dividers +
  theme_logo_slide() +
  lab_slide(
    tt("Sequence Logo: Not Presented Peptides (label = 0)"),
    "Bits of conservation within the not-presented class",
    "Bits")

neg_fname <- paste0(out_prefix, "logo_not_presented_", mer_tag, ".png")
ggsave(file.path("results/figures/logo", neg_fname),
       plot = p_neg, width = fig_width, height = 5, dpi = 300)
cat("Saved:", file.path("results/figures/logo", neg_fname), "\n")

# -----------------------------------------------------------------------------
# 4. Per-fold differential logo (fold-stability QC)
#    ~1/6 the counts per panel -> noisier by construction; this checks that
#    no single fold drives the residue signal, not per-position precision.
#    Skipped when the input has no fold column (e.g. external-only data).
# -----------------------------------------------------------------------------
if (has_folds) {
  fold_ids <- sort(unique(df_clean$fold))
  diff_list <- lapply(fold_ids, function(f) {
    sub <- df_clean |> filter(fold == f)
    get_ppm_for_label(sub, "Presented", all_pos_features, aa_alphabet) -
      get_ppm_for_label(sub, "Not Presented", all_pos_features, aa_alphabet)
  })
  names(diff_list) <- paste0("Fold ", fold_ids)

  fold_breaks <- seq(2, window_len - 1, by = 3)

  p_folds <- ggseqlogo(diff_list, method = "custom") +
    facet_wrap(~seq_group, ncol = 2) +
    geom_hline(yintercept = 0, linetype = "solid", color = "black", linewidth = 0.4) +
    geom_vline(xintercept = pep_start_x, linetype = "dashed", color = "grey65") +
    geom_vline(xintercept = pep_end_x,   linetype = "dashed", color = "grey65") +
    scale_x_continuous(breaks = fold_breaks,
                       labels = all_pos_features[fold_breaks]) +
    theme_logo() +
    theme(
      plot.title = element_text(face = "bold", size = 16, hjust = 0.5),
      plot.subtitle = element_text(size = 12, hjust = 0.5, color = "grey30"),
      axis.text.x = element_text(size = 8, face = "bold"),
      strip.text = element_text(face = "bold", size = 11)
    ) +
    labs(title = tt("Differential Logo by Fold (stability check)"),
         subtitle = "Presented - Not Presented per homology-aware CV fold; panels should look alike",
         x = "Sequence Position (N-Flank → Peptide → C-Flank)",
         y = "Difference in Probability")

  fold_fname <- paste0(out_prefix, "differential_logo_by_fold.png")
  ggsave(file.path("results/figures/logo", fold_fname),
         plot = p_folds, width = 14, height = 12, dpi = 300)
  cat("Saved:", file.path("results/figures/logo", fold_fname), "\n")
}

cat("\n--- All logos done ---\n")
