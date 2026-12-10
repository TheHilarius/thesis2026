#!/usr/bin/env Rscript
# 51_cross_allele_heatmap.R
#
# Thesis figures from the cross-allele performance matrix
# (results/tables/cross_allele_matrix.{csv,json}, collected by
#  49_cross_allele_matrix.py — all-default models, no Optuna).
#
# Figure A  results/figures/cross_allele/cross_allele_heatmap.{png,pdf}
#   The ORIGINAL-13 "table plot": rows = modelling allele, cols =
#   prediction data. Diagonal = within-allele nested-CV AUC (bold
#   border + bold text); off-diagonal = external ensemble AUC.
#   CANONICAL SCALE (user pick 2026-12-10): single classic viridis
#   0.50-0.90, one legend — the diagonal reads as the saturated
#   "native ceiling". The mako_rocket two-scale variant lost the
#   showdown and its code is deleted (ggnewscale no longer needed).
#
# Figure C  results/figures/cross_allele/a02_family_heatmap.{png,pdf}
#   Within-A02-supertype comparison (user-requested 2026-12-10): the
#   8 A02-family allomorphs (A*02:01 .. A*02:11) as their own 8x8
#   table plot, same viridis scale + bold-diagonal style. This figure
#   REPLACES the a02_supertype_transfer bar panel, which was dropped
#   the same day (the DeLong numbers from 52_a02_delong.py —
#   results/tables/a02_delong.csv — remain quotable in the text).
#
# The matrix may hold MORE alleles than either figure shows (19 after
# the A02-family extension); each figure renders its own complete
# block and hard-fails on unscored cells inside it.
#
# Usage (repo root, project-local conda R):
#   Rscript --vanilla src/investigation/51_cross_allele_heatmap.R

library(tidyverse)

CSV    <- "results/tables/cross_allele_matrix.csv"
OUTDIR <- "results/figures/cross_allele"
dir.create(OUTDIR, recursive = TRUE, showWarnings = FALSE)
if (!file.exists(CSV)) stop("Run from the repo root — cannot find ", CSV)

# ── data ────────────────────────────────────────────────────────────────
wide <- read_csv(CSV, show_col_types = FALSE)
names(wide)[1] <- "model"

# collector naming quirk: the a0201 tags lack the underscore
norm <- function(x) ifelse(x == "hla0201", "hla_a0201", x)
wide$model <- norm(wide$model)
names(wide) <- norm(names(wide))

# supertype-clustered order (A01 | A02 | A03 | A24 | B07 | other B) —
# Figure A keeps the original-13 axes until a full-19 grid is scored
ORDER <- c("hla_a0101", "hla_a2902",
           "hla_a0201", "hla_a0207",
           "hla_a0301", "hla_a3001",
           "hla_a2402",
           "hla_b0702", "hla_b0801",
           "hla_b1501", "hla_b2705", "hla_b4402", "hla_b5701")

# A02 family, allele-number order (Figure C)
ORDER_A02 <- c("hla_a0201", "hla_a0202", "hla_a0203", "hla_a0204",
               "hla_a0205", "hla_a0206", "hla_a0207", "hla_a0211")

pretty <- function(tag) {
  s <- sub("^hla_", "", tag)  # a0201 -> A*02:01
  paste0(toupper(substr(s, 1, 1)), "*", substr(s, 2, 3), ":", substr(s, 4, 5))
}

# complete rows+cols for the given tags; hard-fail on unscored cells
block <- function(tags) {
  miss <- union(setdiff(tags, wide$model), setdiff(tags, names(wide)[-1]))
  if (length(miss))
    stop("Matrix lacks alleles: ", paste(miss, collapse = ", "),
         " — extend 49's ALLELES list / rerun the collector")
  s <- wide[wide$model %in% tags, c("model", tags)]
  if (anyNA(s[-1]))
    stop("Unscored (NA) cells inside block {", paste(tags, collapse = ", "),
         "} — run the scoring grid first")
  s
}

hm_theme <- theme_minimal(base_size = 11) +
  theme(axis.text.x     = element_text(angle = 45, hjust = 1, size = 8.3),
         axis.text.y     = element_text(size = 8.3),
         panel.grid      = element_blank(),
         plot.title      = element_text(face = "bold", size = 12.5),
         legend.position = "right")

# shared table plot: single viridis 0.5-0.9, bold diagonal, .3f labels.
# Off-diagonal text flips white->black at 0.62 (readability on viridis).
heatmap_plot <- function(w, tags, title) {
  # y reversed so the first allele sits top-left and the diagonal runs
  # top-left -> bottom-right like the printed matrix
  long <- w |>
    pivot_longer(-model, names_to = "dataset", values_to = "auc") |>
    mutate(model   = factor(model,   levels = rev(tags)),
           dataset = factor(dataset, levels = tags))
  diag    <- filter(long, model == dataset)
  offdiag <- filter(long, model != dataset)
  ggplot(long, aes(x = dataset, y = model, fill = auc)) +
    geom_tile(color = "grey25", linewidth = 0.4) +
    geom_tile(data = diag, fill = NA, color = "black", linewidth = 1.1) +
    geom_text(data = diag,
              aes(label = sprintf("%.3f", auc)), size = 2.3,
              fontface = "bold", color = "black") +
    geom_text(data = filter(offdiag, auc <= 0.62),
              aes(label = sprintf("%.3f", auc)), size = 2.3, color = "white") +
    geom_text(data = filter(offdiag, auc > 0.62),
              aes(label = sprintf("%.3f", auc)), size = 2.3, color = "black") +
    scale_fill_viridis_c("AUC", option = "D",
                         limits = c(0.5, 0.9), breaks = seq(0.5, 0.9, 0.1)) +
    scale_x_discrete(labels = pretty) +
    scale_y_discrete(labels = pretty(rev(tags))) +
    coord_fixed() +
    labs(title = title, x = "Prediction data", y = "Modelling allele") +
    hm_theme
}

# ── Figure A: original-13 cross-allele heatmap (canonical) ──────────────
pA <- heatmap_plot(block(ORDER), ORDER,
                   "Cross-allele generalization of HLA binder models")
ggsave(file.path(OUTDIR, "cross_allele_heatmap.png"), pA,
       width = 9.2, height = 7.8, dpi = 300)
ggsave(file.path(OUTDIR, "cross_allele_heatmap.pdf"), pA,
       width = 9.2, height = 7.8)

# ── Figure C: within-A02-supertype family heatmap (8x8) ─────────────────
pC <- heatmap_plot(block(ORDER_A02), ORDER_A02,
                   "Cross-allele generalization within the A02 supertype")
ggsave(file.path(OUTDIR, "a02_family_heatmap.png"), pC,
       width = 7.2, height = 6.5, dpi = 300)
ggsave(file.path(OUTDIR, "a02_family_heatmap.pdf"), pC,
       width = 7.2, height = 6.5)

# ── receipt: the A02 block (audit control — the a0201<->a0207 cells
#    must equal the values the 13x13 matrix already had) ─────────────────
cat("\n=== A02 family 8x8 block (rounded) ===\n")
print(block(ORDER_A02) |> mutate(across(-model, ~ round(.x, 4))), width = Inf)
cat("\nSaved:\n",
    file.path(OUTDIR, "cross_allele_heatmap.png"), "\n",
    file.path(OUTDIR, "cross_allele_heatmap.pdf"), "\n",
    file.path(OUTDIR, "a02_family_heatmap.png"), "\n",
    file.path(OUTDIR, "a02_family_heatmap.pdf"), "\n", sep = "")
