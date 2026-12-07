#!/usr/bin/env Rscript
# 51_cross_allele_heatmap.R
#
# Thesis figures for the 13x13 cross-allele performance matrix
# (results/tables/cross_allele_matrix.{csv,json}, collected by
#  49_cross_allele_matrix.py — all-default models, no Optuna).
#
# Figure A  results/figures/cross_allele/cross_allele_heatmap.{png,pdf}
#   Full "table plot": rows = modelling allele, cols = prediction data.
#   Diagonal = within-allele nested-CV AUC (bold border + bold text);
#   off-diagonal = external ensemble AUC. Viridis scale floor 0.5
#   (chance), cap 0.75 — the diagonal (>= 0.74) saturates the scale so
#   the off-diagonal differences get the full colour resolution.
#
# Figure B  results/figures/cross_allele/a02_supertype_transfer.{png,pdf}
#   Modelling within the A02 supertype, both directions: facets =
#   prediction data, bars = the two A02 models (native + partner),
#   repo identity colours (A*02:01 Tol indigo #332288 — the h6/def
#   identity colour; A*02:07 Tol sand #DDCC77). Paired DeLong per
#   facet (two models on the SAME rows) from results/tables/
#   a02_delong.csv, produced by 52_a02_delong.py — run that first.
#
# Usage (repo root, project-local conda R):
#   env_esmc_server/bin/python src/investigation/52_a02_delong.py
#   env_r/bin/Rscript --vanilla src/investigation/51_cross_allele_heatmap.R

library(tidyverse)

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
  # floor = chance; cap 0.75 so the diagonal saturates and the transfer
  # range (0.53-0.67) gets the full palette resolution
  scale_fill_viridis_c(limits = c(0.5, 0.75), breaks = seq(0.5, 0.75, 0.05),
                       oob = scales::oob_squish, name = "AUC") +
  scale_x_discrete(labels = pretty) +
  scale_y_discrete(labels = pretty(rev(ORDER))) +
  coord_fixed() +
  labs(title = "Cross-allele generalization of HLA binder models",
       x = "Prediction data", y = "Modelling allele") +
  theme_minimal(base_size = 11) +
  theme(axis.text.x     = element_text(angle = 45, hjust = 1, size = 8.3),
         axis.text.y     = element_text(size = 8.3),
         panel.grid      = element_blank(),
         plot.title      = element_text(face = "bold", size = 12.5),
         legend.position = "right")

ggsave(file.path(OUTDIR, "cross_allele_heatmap.png"), pA,
       width = 9.2, height = 7.8, dpi = 300)
ggsave(file.path(OUTDIR, "cross_allele_heatmap.pdf"), pA,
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

# paired DeLong per facet (two models, SAME rows): native vs partner
dl <- read_csv(DL_CSV, show_col_types = FALSE)
ann <- dl |>
  mutate(lab = sprintf("\u0394AUC = %+.3f [%.3f, %.3f], DeLong %s",
                        delta_auc, ci95_lo, ci95_hi,
                        if_else(p_delong < 2.2e-16,
                                "p < 2.2e-16",
                                sprintf("p = %.2g", p_delong))),
         facet = paste0(pretty(dataset), " data"))

pB <- ggplot(bars, aes(x = role, y = auc, fill = model_label)) +
  geom_col(width = 0.62, color = "grey25", linewidth = 0.3) +
  geom_text(aes(label = sprintf("%.3f", auc)), vjust = -0.5, size = 3.0) +
  geom_text(data = ann, aes(x = 1.5, y = 0.965, label = lab),
            inherit.aes = FALSE, size = 2.9, hjust = 0.5) +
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
                      n = n_rows, auc_native, auc_donor,
                      delta = round(delta_auc, 4),
                      p = signif(p_delong, 2),
                      ci95 = sprintf("[%.4f, %.4f]", ci95_lo, ci95_hi)))
cat("\nSaved:\n",
    file.path(OUTDIR, "cross_allele_heatmap.png"), "\n",
    file.path(OUTDIR, "cross_allele_heatmap.pdf"), "\n",
    file.path(OUTDIR, "a02_supertype_transfer.png"), "\n",
    file.path(OUTDIR, "a02_supertype_transfer.pdf"), "\n", sep = "")
