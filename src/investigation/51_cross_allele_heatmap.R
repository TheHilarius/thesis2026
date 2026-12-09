#!/usr/bin/env Rscript
# 51_cross_allele_heatmap.R
#
# Thesis figures for the 13x13 cross-allele performance matrix
# (results/tables/cross_allele_matrix.{csv,json}, collected by
#  49_cross_allele_matrix.py — all-default models, no Optuna).
#
# Figure A  results/figures/cross_allele/cross_allele_heatmap_*.{png,pdf}
#   Full "table plot": rows = modelling allele, cols = prediction data.
#   Diagonal = within-allele nested-CV AUC (bold border + bold text);
#   off-diagonal = external ensemble AUC. TWO variants are rendered for
#   side-by-side choice; the winner becomes the canonical
#   cross_allele_heatmap.{png,pdf}, the loser is deleted:
#     _mako_rocket — two viridis-family scales (ggnewscale): mako over
#                   the transfer range 0.50-0.70, rocket over the
#                   native range 0.70-0.90; every value fully resolved
#     _viridis     — single classic viridis 0.50-0.90, one legend;
#                   the diagonal reads as the saturated "native ceiling"
#
# Figure B  results/figures/cross_allele/a02_supertype_transfer.{png,pdf}
#   Modelling within the A02 supertype, both directions: facets =
#   prediction data, bars = the two A02 models (native + partner),
#   repo identity colours (A*02:01 Tol indigo #332288 — the h6/def
#   identity colour; A*02:07 Tol sand #DDCC77). Paired DeLong per
#   facet (two models on the SAME rows) from results/tables/
#   a02_delong.csv, produced by 52_a02_delong.py — run that first.
#   Significance drawn as brackets with stars (*** p < 0.001).
#
# Usage (repo root, project-local conda R):
#   env_esmc_server/bin/python src/investigation/52_a02_delong.py
#   env_r/bin/Rscript --vanilla src/investigation/51_cross_allele_heatmap.R

library(tidyverse)
if (!requireNamespace("ggnewscale", quietly = TRUE))
  stop("Run install.packages('ggnewscale') — needed for the two-scale heatmap variant")
library(ggnewscale)

CSV    <- "results/tables/cross_allele_matrix.csv"
DL_CSV <- "results/tables/a02_delong.csv"
OUTDIR <- "results/figures/cross_allele"
dir.create(OUTDIR, recursive = TRUE, showWarnings = FALSE)
if (!file.exists(CSV))    stop("Run from the repo root — cannot find ", CSV)
if (!file.exists(DL_CSV)) stop("Run 52_a02_delong.py first — cannot find ", DL_CSV)

# ── data ────────────────────────────────────────────────────────────────
wide <- read_csv(CSV, show_col_types = FALSE)
names(wide)[1] <- "model"

# collector naming quirk: the a0201 tags lack the underscore
norm <- function(x) ifelse(x == "hla0201", "hla_a0201", x)
wide$model <- norm(wide$model)
names(wide) <- norm(names(wide))

# supertype-clustered order (A01 | A02 | A03 | A24 | B07 | other B)
ORDER <- c("hla_a0101", "hla_a2902",
           "hla_a0201", "hla_a0207",
           "hla_a0301", "hla_a3001",
           "hla_a2402",
           "hla_b0702", "hla_b0801",
           "hla_b1501", "hla_b2705", "hla_b4402", "hla_b5701")
if (!setequal(ORDER, wide$model) || !setequal(ORDER, names(wide)[-1]))
  stop("Matrix does not contain the expected 13 alleles")

pretty <- function(tag) {
  s <- sub("^hla_", "", tag)  # a0201 -> A*02:01
  paste0(toupper(substr(s, 1, 1)), "*", substr(s, 2, 3), ":", substr(s, 4, 5))
}

# y reversed so the first allele sits top-left and the diagonal runs
# top-left -> bottom-right like the printed matrix
long <- wide |>
  pivot_longer(-model, names_to = "dataset", values_to = "auc") |>
  mutate(model   = factor(model,   levels = rev(ORDER)),
         dataset = factor(dataset, levels = ORDER))

# ── Figure A: 13x13 heatmap — two variants, side-by-side choice ──────
diag    <- filter(long, model == dataset)
offdiag <- filter(long, model != dataset)

hm_theme <- theme_minimal(base_size = 11) +
  theme(axis.text.x     = element_text(angle = 45, hjust = 1, size = 8.3),
         axis.text.y     = element_text(size = 8.3),
         panel.grid      = element_blank(),
         plot.title      = element_text(face = "bold", size = 12.5),
         legend.position = "right")

# Variant 1 — mako (transfer range) + rocket (native range), both
# options of scale_fill_viridis_c; every value fully resolved. mako
# direction = -1 so the transfer scale ENDS dark, meeting rocket's
# dark start — a continuous dark seam across the value gap
pA1 <- ggplot() +
  geom_tile(data = offdiag, aes(x = dataset, y = model, fill = auc),
            color = "grey30", linewidth = 0.4) +
  scale_fill_viridis_c("Cross-allele AUC", option = "mako", direction = -1,
                       limits = c(0.5, 0.7), breaks = seq(0.5, 0.7, 0.05),
                       oob = scales::oob_squish) +
  new_scale_fill() +
  geom_tile(data = diag, aes(x = dataset, y = model, fill = auc),
            color = "black", linewidth = 1.1) +
  scale_fill_viridis_c("Same-allele AUC", option = "rocket",
                       limits = c(0.7, 0.9), breaks = seq(0.7, 0.9, 0.05)) +
  geom_text(data = filter(offdiag, auc <= 0.6),
            aes(x = dataset, y = model, label = sprintf("%.3f", auc)),
            size = 2.3, color = "black") +
  geom_text(data = filter(offdiag, auc > 0.6),
            aes(x = dataset, y = model, label = sprintf("%.3f", auc)),
            size = 2.3, color = "white") +
  geom_text(data = filter(diag, auc <= 0.82),
            aes(x = dataset, y = model, label = sprintf("%.3f", auc)),
            size = 2.3, fontface = "bold", color = "white") +
  geom_text(data = filter(diag, auc > 0.82),
            aes(x = dataset, y = model, label = sprintf("%.3f", auc)),
            size = 2.3, fontface = "bold", color = "black") +
  scale_x_discrete(labels = pretty) +
  scale_y_discrete(labels = pretty(rev(ORDER))) +
  coord_fixed() +
  labs(title = "Cross-allele generalization of HLA binder models",
       x = "Prediction data", y = "Modelling allele") +
  hm_theme

# Variant 2 — single classic viridis 0.5-0.9, one legend; the
# diagonal saturates toward the top as the "native ceiling"
pA2 <- ggplot(long, aes(x = dataset, y = model, fill = auc)) +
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
  scale_y_discrete(labels = pretty(rev(ORDER))) +
  coord_fixed() +
  labs(title = "Cross-allele generalization of HLA binder models",
       x = "Prediction data", y = "Modelling allele") +
  hm_theme

ggsave(file.path(OUTDIR, "cross_allele_heatmap_mako_rocket.png"), pA1,
       width = 10.2, height = 7.8, dpi = 300)
ggsave(file.path(OUTDIR, "cross_allele_heatmap_mako_rocket.pdf"), pA1,
       width = 10.2, height = 7.8)
ggsave(file.path(OUTDIR, "cross_allele_heatmap_viridis.png"), pA2,
       width = 9.2, height = 7.8, dpi = 300)
ggsave(file.path(OUTDIR, "cross_allele_heatmap_viridis.pdf"), pA2,
       width = 9.2, height = 7.8)

# ── Figure B: A02-supertype modelling bars ─────────────────────────────
val <- function(m, d) long |> filter(model == m, dataset == d) |> pull(auc)

SC_NATIVE  <- "Native model"
SC_PARTNER <- "A*02-partner\ndonor"
M_A0201 <- "XGBoost BLOSUM50 A*02:01"
M_A0207 <- "XGBoost BLOSUM50 A*02:07"

bars <- tribble(
  ~dataset,    ~model,      ~role,       ~auc,
  "hla_a0201", "hla_a0201", SC_NATIVE,   val("hla_a0201", "hla_a0201"),
  "hla_a0201", "hla_a0207", SC_PARTNER,  val("hla_a0207", "hla_a0201"),
  "hla_a0207", "hla_a0207", SC_NATIVE,   val("hla_a0207", "hla_a0207"),
  "hla_a0207", "hla_a0201", SC_PARTNER,  val("hla_a0201", "hla_a0207")
) |>
  mutate(role       = factor(role, levels = c(SC_NATIVE, SC_PARTNER)),
         model_label = if_else(model == "hla_a0201", M_A0201, M_A0207),
         facet      = paste0(pretty(dataset), " data"))

# paired DeLong per facet (two models, SAME rows): native vs partner —
# drawn as significance brackets with stars (exact numbers in the caption)
dl <- read_csv(DL_CSV, show_col_types = FALSE)
star <- function(p) ifelse(p < 0.001, "***",
                    ifelse(p < 0.01, "**",
                    ifelse(p < 0.05, "*", "ns")))
brk <- dl |>
  transmute(facet = paste0(pretty(dataset), " data"), sig = star(p_delong)) |>
  mutate(x0 = 1, x1 = 2, y = 0.88, tick = 0.04)

pB <- ggplot(bars, aes(x = role, y = auc, fill = model_label)) +
  geom_col(width = 0.62, color = "grey25", linewidth = 0.3) +
  geom_text(aes(label = sprintf("%.3f", auc)), vjust = -0.5, size = 3.0) +
  geom_segment(data = brk, aes(x = x0, xend = x0, y = y - tick, yend = y),
               inherit.aes = FALSE, linewidth = 0.35, color = "grey30") +
  geom_segment(data = brk, aes(x = x1, xend = x1, y = y - tick, yend = y),
               inherit.aes = FALSE, linewidth = 0.35, color = "grey30") +
  geom_segment(data = brk, aes(x = x0, xend = x1, y = y, yend = y),
               inherit.aes = FALSE, linewidth = 0.35, color = "grey30") +
  geom_text(data = brk, aes(x = (x0 + x1) / 2, y = y + 0.025, label = sig),
            inherit.aes = FALSE, size = 4.2, fontface = "bold", vjust = 0.4) +
  scale_y_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.25),
                     expand = expansion(mult = c(0, 0.01))) +
  scale_fill_manual(values = setNames(c("#332288", "#DDCC77"),
                                      c(M_A0201, M_A0207)),
                    name = NULL) +
  facet_grid(. ~ facet) +
  labs(title = "Modelling within the A02 supertype",
       x = NULL, y = "CV-AUC") +
  theme_minimal(base_size = 11) +
  theme(axis.text.x   = element_text(size = 8.6),
         strip.text   = element_text(face = "bold", size = 10),
         plot.title   = element_text(face = "bold", size = 12),
         legend.position = "bottom")

ggsave(file.path(OUTDIR, "a02_supertype_transfer.png"), pB,
       width = 8, height = 4.6, dpi = 300)
ggsave(file.path(OUTDIR, "a02_supertype_transfer.pdf"), pB,
       width = 8, height = 4.6)

# ── receipt: computed panel values (verify against the JSON) ───────────
cat("\n=== A02-supertype panel values (from the matrix) ===\n")
print(bars |> transmute(facet, role = as.character(role), model,
                        auc = round(auc, 4)))
cat("\n=== DeLong per facet (52_a02_delong) ===\n")
print(dl |> transmute(facet = paste0(pretty(dataset), " data"),
                      n = n_rows, delta = round(delta_auc, 4),
                      sig = star(p_delong), p = signif(p_delong, 2),
                      ci95 = sprintf("[%.4f, %.4f]", ci95_lo, ci95_hi)))
cat("\nSaved:\n",
    file.path(OUTDIR, "cross_allele_heatmap_mako_rocket.png"), "\n",
    file.path(OUTDIR, "cross_allele_heatmap_mako_rocket.pdf"), "\n",
    file.path(OUTDIR, "cross_allele_heatmap_viridis.png"), "\n",
    file.path(OUTDIR, "cross_allele_heatmap_viridis.pdf"), "\n",
    file.path(OUTDIR, "a02_supertype_transfer.png"), "\n",
    file.path(OUTDIR, "a02_supertype_transfer.pdf"), "\n", sep = "")
