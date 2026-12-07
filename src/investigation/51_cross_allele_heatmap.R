#!/usr/bin/env Rscript
# 51_cross_allele_heatmap.R
#
# Thesis figures for the 13x13 cross-allele performance matrix
# (results/tables/cross_allele_matrix.{csv,json}, collected by
#  49_cross_allele_matrix.py — all-default models, no Optuna).
#
# Figure A  results/figures/cross_allele/cross_allele_heatmap.{png,pdf}
#   Full "table plot": rows = model allele (trained on), cols = dataset
#   (evaluated on). Diagonal = within-allele nested-CV AUC (bold border
#   + bold text); off-diagonal = external ensemble AUC. Alleles ordered
#   by supertype cluster so within-supertype pairs hug the diagonal.
#
# Figure B  results/figures/cross_allele/a02_supertype_transfer.{png,pdf}
#   A02-supertype transfer, both directions: facets = evaluated dataset,
#   bars = native model vs A*02-partner donor vs mean of the 11 non-A02
#   donor models; chance line at 0.5.
#
# Usage (repo root, project-local conda R):
#   env_r/bin/Rscript --vanilla src/investigation/51_cross_allele_heatmap.R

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

# ── Figure A: 13x13 heatmap ────────────────────────────────────────────
pA <- ggplot(long, aes(x = dataset, y = model, fill = auc)) +
  geom_tile(color = "grey25", linewidth = 0.4) +
  geom_tile(data = filter(long, model == dataset), fill = NA,
            color = "black", linewidth = 1.1) +
  geom_text(data = filter(long, model == dataset),
            aes(label = sprintf("%.3f", auc)), size = 2.3,
            fontface = "bold", color = "black") +
  geom_text(data = filter(long, model != dataset, auc <= 0.65),
            aes(label = sprintf("%.3f", auc)), size = 2.3, color = "white") +
  geom_text(data = filter(long, model != dataset, auc > 0.65),
            aes(label = sprintf("%.3f", auc)), size = 2.3, color = "black") +
  scale_fill_viridis_c(limits = c(0.5, 0.9), breaks = seq(0.5, 0.9, 0.1),
                       oob = scales::oob_squish, name = "AUC") +
  scale_x_discrete(position = "top", labels = pretty) +
  scale_y_discrete(labels = pretty(rev(ORDER))) +
  coord_fixed() +
  labs(title = "Cross-allele generalization of HLA binder models",
       subtitle = paste0("Default XGB + BLOSUM50, 30-model ensembles  |  ",
                         "diagonal = within-allele nested-CV AUC (bold)  |  ",
                         "off-diagonal = external AUC  |  colour floor = 0.5 (chance)"),
       x = NULL, y = NULL) +
  theme_minimal(base_size = 11) +
  theme(axis.text.x.top = element_text(angle = 45, hjust = 0, vjust = 0.5,
                                       size = 8.3),
         axis.text.y     = element_text(size = 8.3),
         panel.grid      = element_blank(),
         plot.title      = element_text(face = "bold", size = 12.5),
         plot.subtitle   = element_text(size = 8.3),
         legend.position = "right")

ggsave(file.path(OUTDIR, "cross_allele_heatmap.png"), pA,
       width = 9.2, height = 7.8, dpi = 300)
ggsave(file.path(OUTDIR, "cross_allele_heatmap.pdf"), pA,
       width = 9.2, height = 7.8)

# ── Figure B: A02-supertype transfer bars ─────────────────────────────
val <- function(m, d) long |> filter(model == m, dataset == d) |> pull(auc)
others <- function(d) {
  long |>
    filter(dataset == d, !model %in% c("hla_a0201", "hla_a0207")) |>
    pull(auc) |> mean()
}

SC_NATIVE  <- "Native model"
SC_PARTNER <- "A*02-partner\ndonor"
SC_OTHERS  <- "Non-A02\ndonors (mean)"

bars <- tribble(
  ~dataset,    ~scenario,   ~auc,
  "hla_a0201", SC_NATIVE,   val("hla_a0201", "hla_a0201"),
  "hla_a0201", SC_PARTNER,  val("hla_a0207", "hla_a0201"),
  "hla_a0201", SC_OTHERS,   others("hla_a0201"),
  "hla_a0207", SC_NATIVE,   val("hla_a0207", "hla_a0207"),
  "hla_a0207", SC_PARTNER,  val("hla_a0201", "hla_a0207"),
  "hla_a0207", SC_OTHERS,   others("hla_a0207")
) |>
  mutate(scenario  = factor(scenario,
                            levels = c(SC_NATIVE, SC_PARTNER, SC_OTHERS)),
         facet     = paste0("Evaluated on ", pretty(dataset), " data"))

pB <- ggplot(bars, aes(x = scenario, y = auc, fill = scenario)) +
  geom_col(width = 0.62, color = "grey25", linewidth = 0.3) +
  geom_hline(yintercept = 0.5, linetype = "dashed", color = "grey35") +
  annotate("text", x = 0.55, y = 0.507, label = "chance (0.5)",
           hjust = 0, size = 2.4, color = "grey30") +
  geom_text(aes(label = sprintf("%.3f", auc)), vjust = -0.45, size = 2.9) +
  coord_cartesian(ylim = c(0.46, 0.83)) +
  scale_y_continuous(breaks = seq(0.5, 0.8, 0.05)) +
  scale_fill_manual(values = setNames(c("#35978f", "#d6604d", "grey70"),
                                      c(SC_NATIVE, SC_PARTNER, SC_OTHERS)),
                    guide = "none") +
  facet_grid(. ~ facet) +
  labs(title = "Transfer within the HLA-A02 supertype (both directions)",
       subtitle = paste0("Native = within-allele nested-CV AUC; donor bars = ",
                         "external AUC; y-axis truncated at 0.46"),
       x = NULL, y = "AUC") +
  theme_minimal(base_size = 11) +
  theme(axis.text.x  = element_text(size = 8.6),
         strip.text   = element_text(face = "bold", size = 10),
         plot.title   = element_text(face = "bold", size = 12),
         plot.subtitle = element_text(size = 8.3))

ggsave(file.path(OUTDIR, "a02_supertype_transfer.png"), pB,
       width = 8, height = 4.3, dpi = 300)
ggsave(file.path(OUTDIR, "a02_supertype_transfer.pdf"), pB,
       width = 8, height = 4.3)

# ── receipt: computed panel values (verify against the JSON) ───────────
cat("\n=== A02-supertype panel values (computed from the matrix) ===\n")
print(bars |> mutate(scenario = as.character(scenario),
                     dataset = pretty(dataset),
                     auc = round(auc, 3)))
gap_a0201 <- (val("hla_a0207", "hla_a0201") - others("hla_a0201")) /
             (val("hla_a0201", "hla_a0201") - others("hla_a0201"))
gap_a0207 <- (val("hla_a0201", "hla_a0207") - others("hla_a0207")) /
             (val("hla_a0207", "hla_a0207") - others("hla_a0207"))
cat(sprintf("\nPartner donor gap recovery: A*02:01 data %.0f%% | A*02:07 data %.0f%%\n",
            100 * gap_a0201, 100 * gap_a0207))
cat("\nSaved:\n",
    file.path(OUTDIR, "cross_allele_heatmap.png"), "\n",
    file.path(OUTDIR, "cross_allele_heatmap.pdf"), "\n",
    file.path(OUTDIR, "a02_supertype_transfer.png"), "\n",
    file.path(OUTDIR, "a02_supertype_transfer.pdf"), "\n", sep = "")
