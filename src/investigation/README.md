# src/investigation/ — Script Overview

Exploratory, diagnostic, and one-off analysis scripts supporting the MHC-I antigen-processing pipeline. Not part of the numbered pipeline run order — these investigate data quality, embedding behaviour, and model results around it.

33 scripts (6 R, 27 Python), grouped by function. Numbering is chronological, not semantic — there are two 09s, two 10s, and two 11s covering different topics.

## Run conventions

- **Two Python environments, not interchangeable:**
  - **ESM-C env** — `esm` 3.x package (EvolutionaryScale), Windows anaconda. From WSL: `/mnt/c/Users/olive/anaconda3/python.exe <script>`. See `requirements_esmc_working.txt`.
  - **ESM-IF env** — `fair-esm` 2.0.0, conda `esm_gpu` on the H100 cluster. `No module named 'esm.inverse_folding'` = wrong env. See `requirements_esmif_working.txt`.
  - Inspection/QA scripts (group E) and most analysis scripts need only h5py/pandas/matplotlib/sklearn — run in either env.
- **Config import gotcha:** `05_model_analysis.py`, `06_feature_importance.py` insert only `src/investigation` into `sys.path` yet `from config import ...` (config lives in `src/pipeline/python/`) → run with `PYTHONPATH=src/pipeline/python` or from that dir. `02_datasplit_analysis.py`, `08_pca_variance_analysis.py`, `09_padmode_subset_auc.py`, `10_pad_subset_auc.py`, `29_build_cluster_map.py` bootstrap correctly; `07`, `09_sequence_consistency_audit`, `10_dynamic_coordinate_translation`, `11_isoform_structure_audit`, `12_indexing_audit` don't need config.
- **R scripts:** `04`, `09_numeric`, `10`, `11` `source("src/pipeline/r/functions.R")` → launch from repo root; `set_working_directory()` then hard-`setwd`s per username (`olive` → Windows path) and **stops on unknown users** (WSL `olivers` fails). `01`, `02` use plain relative paths, no `source()` — run from repo root.
- Most scripts resolve `data/`, `models/`, `results/` relative to CWD → run from repo root unless noted.
- **BLOSUM naming (changed 2026-10-12):** every run, filename, `features_key`, TSV entry, or annotation dated **before 2026-10-12** that says `blosum` or `handcrafted_blosum` refers to **BLOSUM50** — nothing else existed. New runs must use an explicit encoding key: `blosum50` / `blosum62` / `blosum80` / `kidera` / `atchley` (`get_feature_set_config("blosum")` now raises). `config.canonical_feature_set()` and the alias table in `extract_model_metrics.py` map legacy labels to `blosum50` when reading old results. Analysis scripts matching historical filenames (e.g. `15_padmode_significance.py`, `plot_padmode_data_compare.py`, `14_plot_grid_auc.py`, `16_esmc300_vs_600.py`) intentionally keep the old `blosum` strings — on-disk artifacts are unchanged.

---

## R analysis & figure scripts (6)

### `01_structural_filtering_plots.R`
**Purpose** — Diagnose the structural filtering stage: how many proteins/peptides each filter removed (length cutoff, missing AF PDB, out-of-range), and why hard-to-replace positive peptides were lost.
**Input** — `data/processed/exclusion_ledger.csv` (protein flags: `excluded`, `too_long`, `no_pdb`, `out_of_range`, `has_pdb`, `seq_length`), `sankey_counts.csv` (stage→count, from pipeline `r/04_evaluate_netmhcpan_sensitivity.R`), `df_all_old.csv` (pre-filter snapshot — orphaned, no producer in repo), `df_all.csv` (post-filter). ⚠ None of the 4 exist on disk today.
**Output** — 6 PNGs → `results/figures/filtering/`: `filtering_venn_protein`, `protein_length_alphaFold_comparison`, `filtering_stacked_bar`, `filtering_missing_comparison`, `filtering_venn_peptide_positives`, `filtering_positives_breakdown`.
**How** — `eulerr` Euler diagrams from ledger flag overlaps; ggplot2 log-scale length densities; stacked bar from sankey stages; NA counts in 6 structural columns old vs new; removed positives classified by missing pLDDT/RSA.
**Notes** — Run from repo root (getwd-relative, no `source()`). Outputs exist → run historically. Hardcoded "1,782 positives removed" in one title will silently lie if data changes. `df_all_old.csv` is an orphaned snapshot.

### `02_pca_optimization_analysis.R` — ⚠ superseded
**Purpose** — Sensitivity of joint per-region PCA component counts (peptide/N-flank/C-flank, 5×5×5 = 125 combos) for model AUC, ESM-C vs ESM-IF, RF vs LR.
**Input** — `results/figures/models/pca_optimization/joint_pca_results_handcrafted_sparse_{esmc,esmif}.json` (125 pooled AUCs + per-fold winners) — missing today.
**Output** — Single combined PNG `pca_sensitivity_analysis.png` (same dir): heatmaps, per-fold winner bars, ranked distribution, marginals, one-region sensitivity.
**How** — `jsonlite` parse → ggplot2 + `patchwork` 20×35 in composite.
**Notes** — Superseded by `08_pca_variance_analysis.py` + `09_padmode_subset_auc.py` + `10_pad_subset_auc.py` (pad-mode work). Not re-runnable. Assumes exactly 6 outer folds (hardcoded 0:5).

### `04_data_overview_figures.R`
**Purpose** — Thesis data-overview figures: positives/negatives pipeline Sankeys, NetMHCpan-vs-IEDB Venn, methods schematic.
**Input** — `data/processed/sankey_counts.csv` — missing today (produced by pipeline `r/04_evaluate_netmhcpan_sensitivity.R`).
**Output** — `results/sankey/sankey_{positives,negatives}.html` (+ dep dirs); `results/figures/overview/venn_diagram_overlap.png`, `methods_generation_pipeline.png`.
**How** — `networkD3` 20-node/19-link Sankey with 8 `stopifnot` cascade-arithmetic checks; 5-node negatives Sankey; `eulerr` Venn; hand-built ggplot2 4-box schematic.
**Notes** — `functions.R` setwd gotcha (Windows-R-only as written). `results/figures/overview/` not created by script. Hardcoded "9,995 FASTA sequences" / "Rank < 2% (N = 271,428)" in schematic.

### `09_numeric_feature_analysis.R`
**Purpose** — Univariate association of numeric/binary structural features (RSA, disorder, pLDDT, Q8 point/transition indicators) with presentation; PCA/UMAP views; protein-length and terminus-distance bias diagnostics.
**Input** — `data/processed/df_all_sparse.csv` (file-top constant `dataset_type`: `"base"` → `df_all.csv`, `"sparse"`/`"blosum50"` → suffixed variants; outputs get matching suffix).
**Output** — ~40 files → `results/numeric_9mer_sparse/`: Wilcoxon per-region CSVs+PNGs, binary proportions + Fisher, PCA loadings/scree/scatter, UMAP, logistic ORs (raw + scaled, all + top-30), volcano, per-region forests, correlation heatmaps, ~16 per-feature boxplot/ECDF pairs, terminus-distance diagnostics, quadratic pLDDT GLM; plus `no_pl_no_pc/` filtered rerun excluding `protein_length` and PCs.
**How** — Fisher exact + BH; Wilcoxon (`exact=FALSE`) + SMD 95% CI; `glm(binomial)` via broom; `prcomp(center, scale)` with NA→median imputation; `uwot` UMAP (optional, guarded); `ks.test` + `cliff_delta_sampled` (helper in functions.R).
**Notes** — `functions.R` setwd gotcha; edit file top to switch dataset. Heaviest R script (~1000 lines). The `no_pl_no_pc/` pass isolates results from leakage-prone derived features — deliberate two-view design.

### `10_categorical_residue_analysis.R`
**Purpose** — Per-position amino-acid composition across the full 29-mer context (N10..N1, P1..P9, C1..C10) vs presentation.
**Input** — `data/processed/df_all.csv` (29 positional AA columns).
**Output** — `results/categorical/`: `categorical_feature_tests.csv` (chi-square, BH p, Cramér's V), `residue_enrichment_tables.csv` (log2 enrichment, Haldane–Anscombe OR), 29 grouped-bar + 29 stacked PNGs (`residue_bars/`, `residue_stacked/`), `log2_enrichment_heatmap_all.png`, `odds_ratio_dotplot_all.png`, `differential_logo_29mer.png`.
**How** — Per-position chi-square + Cramér's V (magnitude bands); per position×residue proportions per label, log2 ratio, OR (0.5-corrected); `ggseqlogo` differential logo (PPM₁ − PPM₀).
**Notes** — `residue_bars/` and `residue_stacked/` are never created by the script — must pre-exist. Stale "17 positions" comments (older N4:N1/C1:C4 scope). Output root (`results/categorical/`) differs from script 11's (`results/figures/categorical/`) — easy to confuse.

### `11_structural_preference_logo.R`
**Purpose** — Structural pseudo-logo: Q8 secondary-structure states × 5 regions (N-flank, N→pep boundary, peptide, pep→C boundary, C-flank), enrichment pattern.
**Input** — `data/processed/df_all.csv` (40 `q8point_*`/`q8trans_*` binary columns).
**Output** — `results/figures/categorical/structural_differential_logo.png` (10×5 in @300dpi).
**How** — 8×5 difference matrix = mean(label 1) − mean(label 0) per state×region column; `ggseqlogo(method="custom")` with custom color scheme (helix blues, strand reds, turn/bend greens, coil grey).
**Notes** — No significance tests — descriptive only; pair with `09_numeric_feature_analysis.R` Fisher/logit results. Missing columns only `warning()` → silent zeros possible. `functions.R` setwd gotcha.

### `12_sequence_logos.R`
**Purpose** — Sequence logo set for presented vs not-presented peptides: differential logo (PPM₁ − PPM₀), per-class bits logos, per-fold differential stability QC.
**Input** — `data/processed/df_all_with_folds.csv` by default (29-col 0201 window). Args: `--data` (any folds CSV with `label` + `N*/P*/C*` window columns — flank depth auto-detected, a0101 flank5 19-col works), `--prefix` (output filename prefix, default `""` = exact 0201 names), `--allele` (tag prepended to titles).
**Output** — `results/figures/logo/`: `[prefix]differential_logo_<L>mer.png`, `[prefix]logo_presented_<L>mer.png`, `[prefix]logo_not_presented_<L>mer.png`, `[prefix]differential_logo_by_fold.png` (only if a `fold` column exists); `…_trim5.png` slide variant only when window > 19 cols.
**How** — PPM per column with per-column NA drop (math verbatim from script 10 sec. 6); `ggseqlogo(method="custom")` for differential, `method="bits"` for per-class; window columns auto-detected from column names (N descending → peptide → C ascending).
**Notes** — a0101 run (2026-11-30): `--data data/processed/hla_a0101/df_all_with_folds.csv --prefix a0101_ --allele "HLA-A*01:01"` → 4 PNGs `a0101_*_19mer` + fold panel; motif check confirms A\*01:01 anchors (P2 T/S, P3 D/E, P9 Y) vs A\*02:01 (P2 hydrophobic, P9 V/L). `functions.R` setwd gotcha. Multi-line `Rscript -e` from WSL→Windows fails silently — use a temp `.R` file for ad-hoc checks.

---

## Data & structure audits (Python, 6)

### `02_datasplit_analysis.py`
**Purpose** — Post-split data-quality report: fold validity, label balance, feature dtypes, NaN/Inf audit per label and per fold, constant columns, plus fold-difficulty audit (Analysis A). Run after `01_datasplit.py`, before CV.
**Input** — `data/processed/df_all_with_folds.csv` (fold column: 5 CV folds + held-out bucket 5); `data/processed/cluster_map_peptide.csv` (from `29_build_cluster_map.py`; audit section skipped with instructions if missing).
**Output** — `logs/02_datasplit_analysis_log_<ts>.txt` (tee'd stdout); `results/tables/fold_audit_cluster.csv` (per-fold rows/pos%/dup-frac/n-clusters/mean-size/largest-share vs 1000-rep cluster-preserving permutation null, OUTLIER flags).
**How** — Pandas: fold validation vs `config.N_CV_FOLDS`; positional-AA audit vs canonical 20-AA set; NaN/Inf % by label (leakage warning when concentrated in one class); per-fold NaN totals; constant cols; `describe()`; cluster-preserving null re-deals whole homology clusters to folds with prob = observed fold row shares (seed 42), held-out reported observed-only.
**Notes** — sys.path bootstrap fixed (runs from repo root, no PYTHONPATH needed). Stale "17 columns" docstring (config has 29). Exit 1 on fold validation failure. First run 2026-11-05: all CV-fold stats inside null 95% — no fold stands out on size/composition. Held-out mean_cl_size/largest_share computed from the cluster map since 2026-12-04 (were NaN before). PITFALL: a 2026-11-06 13:53 run on the h2 split WITHOUT `--audit-out`/`--cluster-map` defaulted to the h1 paths and overwrote `fold_audit_cluster.csv` with a mismatched h2-split/h1-map audit (4 spurious OUTLIERs, log `02_datasplit_analysis_log_20261106_135346.txt`); corrected 2026-12-04 by re-running the true h1 inputs (reproduces the 2026-11-05 log exactly: 0 OUTLIERs, held-out pos 46.3). Non-default splits MUST pass `--audit-out` + `--cluster-map`.

### `29_build_cluster_map.py`
**Purpose** — Reconstruct peptide-homology clusters with `01_datasplit.cluster_by_hamming` (Hamming ≤1 Union-Find) and save a reusable peptide → cluster map. One-time build; consumed by `02_datasplit_analysis.py` fold-difficulty audit and future B/C/D analyses.
**Input** — `data/processed/df_all_with_folds.csv` (`peptide`, `fold`).
**Output** — `data/processed/cluster_map_peptide.csv` (`peptide, cluster_id, cluster_size, cluster_rows, fold`; id 0 = largest cluster).
**How** — Imports `cluster_by_hamming` from `01_datasplit` (no logic duplication); stable IDs sorted by (−size, min peptide); asserts no peptide split across folds (FATAL if violated) and reports homology clusters spanning folds (leakage check on the saved split).
**Notes** — 2026-11-05 build: 44,504 peptides → 43,164 clusters (97.4% singletons, largest 14 peptides), zero cross-fold clusters — saved split is homology-clean.

### `30_plot_fold_audit.py`
**Purpose** — Visualize Analysis A results: (1) point-range panels of observed per-bucket stats vs cluster-preserving permutation-null 95% whiskers — ALL 6 buckets: CV folds blue with whiskers, held-out black observed-only (its clusters never entered the CV re-deal, so no null exists); (2) per-bucket homology-cluster size distributions (log-y, held-out included).
**Input** — any `fold_audit_*.csv` (from `02`) + the matching cluster map (from `29`); e.g. `results/tables/fold_audit_cluster.csv` + `data/processed/cluster_map_peptide.csv` (h1), `runs/r19_rmdup/results/fold_audit_context_h6_pepcut1.csv` + `data/processed/cluster_map_context_h6_pepcut1.csv` (h6+pepcut1).
**Output** — `<outdir>/<prefix>fold_audit_intervals.png`, `<prefix>cluster_size_dist.png`; report pair `results/figures/fold_audit/{h1_,h6_pepcut1_}*.png`.
**How** — Matplotlib (Agg); one point color, no outlier highlighting, no value annotations; figure legend: blue = observed (CV folds), whisker = 95% permutation-null interval, black = held-out (observed only); CLI `--prefix`, `--tag-label` (suptitle qualifier), `--skip-cluster-dist`; held-out mean_cl_size/largest_share are NaN in the audit CSV → empty panel slots.
**Notes** — 2026-12-04 restyle: 6 buckets (held-out observed-only), red OUTLIER coloring + value annotations removed. First render 2026-11-06: 0 OUTLIER cells; fold 0 largest-share at null upper edge; size-14 cluster in fold 1. 2026-12-04: h1 figures re-rendered from the corrected `fold_audit_cluster.csv` — the committed 2026-11-06 figure had consumed an overwritten CSV (h2 split + h1 map mismatch → 4 spurious OUTLIERs; true h1 audit: 0 OUTLIERs).

### `41_flank_duplicate_leakage_audit.py`
**Purpose** — Read-only thesis-discussion audit: (A) duplicate 9-mers across proteins — flank identity, all-pos/all-neg/mixed label composition, fold containment; (B) mechanism of identical-flank mixed-label groups (annotation artifact vs sequence conflict); (C) flank-context leakage across folds (split uses peptide Hamming ≤1 only, flanks ignored) — exact flank-pair / one-sided n_flank / c_flank overlap, held-out-vs-train overlap, Hamming distances of cross-fold flank-sharing pairs.
**Input** — `data/processed/df_all_with_folds.csv` (read-only; pipeline never touched).
**Output** — `logs/41_flank_duplicate_leakage_audit_<ts>.txt` (tee'd stdout); `results/tables/41_flank_leakage/{dup_peptide_summary.csv, identical_flank_mixed_groups.csv, cross_fold_flank_pairs.csv, flank_overlap_by_scope.csv}`.
**How** — config import bootstrap (like `29_build_cluster_map.py`); pandas groupbys per section; cross-fold flank pairs get Hamming distance, `ham <= HAMMING_CUTOFF` flagged as homology violations; verdict block with PASS/FAIL lines.
**Notes** — First run 2026-11-09: 1,690 dup peptides all fold-contained (0 cross-fold); 476 mixed-label, 260 with identical input context (annotation artifact, 581 rows = 1.25%); flank-pair cross-fold overlap 20 pairs / 43 rows (0.09%); held-out rows sharing a train flank pair = 5 (4 pos); 0 ham ≤1 violations. Exact-window overlap only — no sub-string flank similarity.

### `31_fold_similarity.py`
**Purpose** — Fold-to-fold sequence similarity. Measure registry (extensible): `blosum-nn` (implemented) = mean over x in fold i of max BLOSUM50 similarity to any peptide in fold j; asymmetric matrix, self excluded on diagonal, all 6 buckets incl. held-out. Future slots: `jsd`, `protein`.
**Input** — `data/processed/df_all_with_folds.csv` (unique 9-mers per fold; BLOSUM50 embedded verbatim from `functions.R`).
**Output** — `results/tables/fold_similarity_blosum_nn.csv` (fold_i, fold_j, similarity); per-run subfolders under `results/figures/fold_similarity/`: `peptide/` (this measure) with `similarity_heatmap.png` (A: absolute + B: drop-vs-within-fold panels, shared dendrogram order), `similarity_mds.png` (2D MDS map annotated with n/pos%).
**How** — Int-encoded peptides + 20×20 lookup, chunked (1000-row) score blocks; per unordered pair one matrix gives both directions; `--reuse-table` skips recompute for plot tweaks.
**Notes** — 2026-11-06: diagonal ≈0.619–0.621, off-diagonal 0.603–0.606 flat; drop panel uniformly −0.013…−0.017, no near-zero cell — no leaky pair; dendrogram near-star. Pairs with H2-as-a-pairwise-problem; difficulty differences must come from elsewhere (label/context, Analysis B).

### `32_fold_scatter.py`
**Purpose** — Per-peptide UMAP scatter colored by fold (visual companion to 31). `--context peptide` (unique 9-mers → 180-dim) and `--context full` (aligned 29-mers from N10..C10, NaN→X → 609-dim, 21-letter alphabet with X row = −1, R-pipeline convention).
**Input** — `data/processed/df_all_with_folds.csv`; BLOSUM matrix imported from `31_fold_similarity` (no duplication).
**Output** — Per-context subfolders `results/figures/fold_similarity/{peptide,full}/`: `umap_<ctx>_all.png` (all points, fold colors), `umap_<ctx>_facets.png` (2×3 highlight panels); `results/tables/umap_<ctx>.csv` (x, y, fold, seq).
**How** — Concatenated BLOSUM50 rows, euclidean UMAP (`n_neighbors=30, min_dist=0.3, seed=42`); `s=1, alpha=0.25`, rasterized; `--n-sample` cap available.
**Notes** — 2026-11-06: peptide UMAP = island structure with all folds mixed per island; full-context UMAP = one mixed ball + small X-padding satellites, every facet covers the full space. Requires `umap-learn` (pip-installed 2026-11-06; pulled sklearn 1.5.1→1.9.1 — note version in run logs). Full run: 46,617 seqs fit in ~110 s.

### `33_fold_descriptive.py`
**Purpose** — Field-idiom fold comparison, main-text numbers (DTU / Kim et al. 2014 style). Per-fold 9×20 frequency matrix → mean per-position entropy, per-position KLD vs pooled (pseudocount 0.5), PCC between fold matrices + vs pooled. Labels unused.
**Input** — `data/processed/df_all_with_folds.csv` (unique 9-mers) + `data/processed/cluster_map_peptide.csv` (from 29; FATAL instructions if missing).
**Output** — `results/tables/fold_descriptive.csv` (per fold obs + null bands), `fold_descriptive_kld_pos.csv` (per position obs + 99.9% null flag), `fold_descriptive_pcc.csv`, `fold_descriptive_null.npz`; `results/figures/fold_similarity/descriptive/`: `entropy_null.png`, `kld_heatmap.png`, `pcc_heatmap.png`.
**How** — Cluster-preserving null shared with 34: stratified shuffle of fold labels across clusters (within-cluster-size permutation, whole clusters move, exact per-fold counts preserved); joint permutations, `--n-perm 500` default (2000 final), `--seed 42`.
**Notes** — Built 2026-11-07, NOT RUN. Null differs from 02 (which re-deals with row-share probabilities). Verdict = inside/outside null band; no hard cutoffs.

### `34_c2st_simple.py`
**Purpose** — C2ST sensitivity check (ML-standard adversarial validation, Lopez-Paz & Oquab 2017). Hierarchical: GATE = single 6-way multiclass omnibus (balanced accuracy, obs minus null mean); LOCALIZE only if gate rejects = 6× one-vs-rest AUCs with own max-T. Pairwise/GBM/BLOSUM/flank = Phase 2, not here.
**Input** — Same split + cluster map as 33; unique 9-mers → pos-specific one-hot 180-d unstandardized; helpers (`build_cluster_table`, `stratified_perm_assignment`) imported from 33 (no duplication).
**Output** — `results/tables/c2st_multiclass.csv`, `c2st_ovr.csv` (obs, null band, raw p, maxT p); `results/figures/fold_similarity/c2st/`: `multiclass_null.png`, `ovr_null.png`.
**How** — L2 logistic C=1 balanced, 5-fold StratifiedGroupKFold by cluster (mates never split; ungrouped = leakage by construction); pooled OOF preds/scores; full CV re-run per permutation; `--n-perm 200` default for iteration (2000 final); `--controls` runs negative (half-split, expect ~0.5) + positive (P2→L 5% spike, must lift).
**Notes** — Built 2026-11-07, NOT RUN. Phase-2 expansion: 15× pairwise, B→2000, BLOSUM-profile + flank repeats, per-fold AUC spread vs re-split null.

### `09_sequence_consistency_audit.py` — audit chain step 1
**Purpose** — Global-align each protein's canonical UniProt sequence (`df_all` `sequence`) against the AlphaFold PDB SEQRES — detect silent coordinate shifts from isoform canonicalization.
**Input** — `data/processed/df_all.csv` (`uniprot_id`, `sequence`) + `data/processed/structures/alphafold/<uid>.pdb` (~11.8k PDBs).
**Output** — `data/processed/sequence_audit/alignment_audit.csv` (per-protein lengths, `pct_identity`, `status` ∈ exact_match/mismatch/no_af_structure/parse_error), `alignment_summary.txt` (top-20 worst), `results/figures/sequence_consistency/sequence_consistency_audit.png` (identity + length-diff histograms).
**How** — Parse SEQRES (3→1-letter map incl. SEC/PYL/UNK); `Bio.Align.PairwiseAligner` global, BLOSUM62, gap open −10 / extend −0.5; `exact_match` iff 100% identity AND length diff 0; ETA logging every 500 proteins.
**Notes** — Needs biopython. Portable (no config import). `alignment_audit.csv` is the **required input** of `10_dynamic_coordinate_translation.py`. Docstring claims 2 figures but writes 1 combined.

### `10_dynamic_coordinate_translation.py` — audit chain step 2
**Purpose** — For mismatched proteins: build a UniProt→AF2 residue index map from the alignment, translate IEDB peptide coordinates to AF2 coordinates, verify by re-extracting the peptide, partition df_all into cohorts.
**Input** — `df_all.csv` + AF PDBs + `alignment_audit.csv` (from step 1).
**Output** — `data/processed/sequence_audit/{cohort_clean,cohort_rescued,cohort_quarantined}.csv` + `translation_report.txt`.
**How** — Same aligner; walk alignment strings → `{uniprot 1-based pos → af 0-based pos | None}`; translate `[start, end]`; integrity check = extracted AF2 slice == peptide exactly; failures quarantined with reason (`translation_failed` / `integrity_check_failed` / `seqres_parse_error`).
**Notes** — Needs biopython. `build_index_map` depends on Biopython's alignment-string format — version-fragile. Docstring "28 mismatched proteins" is stale narrative; code processes whatever the audit reports.

### `11_isoform_structure_audit.py` — earlier-generation audit
**Purpose** — Validate that every downloaded AF2 structure carries the correct epitope context (flanking windows); investigate (via live web APIs) whether an alternative AF2 model matches the expected isoform length.
**Input** — `data/processed/pos_EL_all_epitopes_hla0201.csv` (9-mers), `data/raw/fasta/combined_full_length.fasta`, AF PDBs, `data/processed/structures/logs/fetch_log.tsv`; web APIs `rest.uniprot.org` + `alphafold.ebi.ac.uk` (cached, rate-limited).
**Output** — `data/processed/sequence_audit/{audit_summary,audit_peptide_details,audit_mismatches}.tsv`, `audit_statistics.txt`, `O43236_report.txt` (SEPT4 case), `uniprot_cache.json`.
**How** — 4 layers: (1) FASTA vs SEQRES length sanity + isoform-suffix regex; (2) primary check — 8-flank context-window equality between UniProt and AF2 sequences at same coords (mirrors R `extract_flanks_safe`); (3) full-sequence compare for failures; (4) API search for an AF2 model whose `uniprotEnd − uniprotStart + 1` matches expected length.
**Notes** — Only network-dependent audit (layers 1–2 offline; cache makes reruns cheap). `FLANK_SIZE = 8` — older convention (later scripts use 10/29). Thematically overlaps `09_sequence_consistency_audit.py` but different inputs + API search. O43236/SEPT4 is the motivating case.

### `12_indexing_audit.py`
**Purpose** — Full-row internal-consistency audit of df_all coordinate/flank/context columns against the `sequence` column — locks the dataset to the `1idx_inclusive` convention.
**Input** — `data/processed/df_all.csv` only.
**Output** — `data/processed/sequence_audit/{indexing_audit_summary.txt, indexing_audit_mismatches.tsv}` (header-only file when clean, artifact always exists).
**How** — 6 checks over ALL rows (`WINDOW_LEN=29`, `FLANK_SIZE=10`, `PEPTIDE_LEN=9`): convention detection (0idx half-open vs 1idx inclusive — `RuntimeError` on drift, message tells you to update the embedding script AND this audit); coordinate validation; raw-flank validation (terminus-aware); padded-flank X-padding to 10; `full_context` 29-mer reconstruction; per-protein pad counts.
**Notes** — Pure pandas, portable, no CLI. Deliberately brittle schema tripwire — hard fail, not a tolerant report. Validates upstream R feature extraction (not structures). Docstring: mirrors indexing logic that used to live in `tools/esm/embed_peptides_esmc.py`.

---

## Post-modelling & PCA/pad-mode analysis (Python, 8)

### `05_model_analysis.py` — ⚠ import bug
**Purpose** — Per-run deep-dive report from `04_modelling.py` cv_results JSONs: publication figures + text summary.
**Input** — `models/cv_results_*.json` (CLI `--results`, globs OK; keys: `fold_predictions`, `held_out_*`, `cv_summary`, `avg_feature_weights`, `config`).
**Output** — Per run → `results/figures/models/<model_key>_<features_key>_<ts>/`: `roc_curve`, `pr_curve`, `confusion_matrix`, `fold_metrics`, `feature_weights` (top-25), `score_distribution`, `calibration` PNGs + `summary_report_<run_tag>.txt`; if >1 run: `model_comparison.png`.
**How** — sklearn `roc_curve`/`auc` (interp mean±std band at 200 points), PR curves with prevalence baseline, threshold-0.5 CM + metrics panel (acc/F1/MCC/sens/spec/PPV/NPV), `calibration_curve` 10 bins, top-25 weight bars; matplotlib Agg @300dpi.
**Notes** — `--results` required. Broken bootstrap (PYTHONPATH workaround). Colors hardcoded per model key (rf green, lr_l2 blue, xgb red). Docstring mentions pickle models — not actually read.

### `06_feature_importance.py` — ⚠ import bug
**Purpose** — Extract/aggregate/plot feature weights from pickled per-fold models; classify features handcrafted / AA-encoding / embedding-PCA; LR direction shown via hatching.
**Input** — `models/<model_key>_<tag>_feature_names.json` + `models/<model_key>_<tag>_model_fold<0..4>.pkl`; `config.POSITION_AA_COLS`.
**Output** — `results/tables/<tag>/feature_importance_<model>_<tag>.csv`; `results/figures/models/<tag>/` top-N barh per model + pairwise comparison PNGs (`--top_compare`, `--top_big`).
**How** — Unpickle per fold; unwrap Pipeline (last step); extract: XGB `booster.get_score(importance_type)` mapped back via `f{i}` indices; `coef_` signed (multiclass → row-norm); else `feature_importances_`. Mean±std across folds; classification by name pattern (`_PC` / `esmc_`/`esmif_` prefixes / positional-AA parts).
**Notes** — CLI: `--features` (tag) required, `--models` default `lr_l2 lr_elasticnet rf`, `--top 30`, `--n_folds 5`, `--xgb_importance gain`. CWD-dependent (`models/` relative). `'PC' in name` heuristic can misclassify handcrafted features. Broken bootstrap. Stale docstring path (script moved from `pipeline/python/`).

### `07_compare_heldout_roc.py`
**Purpose** — Ad hoc cross-run ROC overlay comparison: held-out or pooled CV (out-of-fold) predictions, one combined or per-model PNGs.
**Input** — `models/cv_results_*.json` (CLI `--results` globs, `--model` filter, `--latest-per-setting` dedup).
**Output** — One PNG (`--out`) or per-model PNGs (`--out-prefix`), dpi 300.
**How** — `roc_curve`/`auc` per file, tab10 overlay + chance diagonal; legend: model, feature set, inferred embedding mode (via `component_info`, legacy n_features fallbacks 150/781/931), val/CV AUC + MCC.
**Notes** — Only fully portable py script here (no config import, no bootstrap). Complements `05` (cross-run vs per-run). `--split heldout|cv`.

### `08_pca_variance_analysis.py`
**Purpose** — How many PCA components per toolkit × pad mode for the 29-slot window embeddings; 2 PCA fit modes matching `04_modelling.py`.
**Input** — `data/processed/embeddings/esmc_context_embeddings_{zeropad,impute_boundary,impute_bos_eos,padtoken}.h5` (`window_embeddings` [N,29,1152] + `pad_mask`) and `esm-if_test_{zero,pad,boundary,eos_bos_repeat}.h5` (`window_if_struct` [N,29,512] + `pad_mask`). Existence-checked upfront.
**Output** — `results/figures/models/pca_optimization/flat/pca_variance_windows_<key>.{png,csv}` (+`_full` variants for flat-full; per-toolkit combined overlays). CSV: `component_idx, explained_variance_ratio, cumulative_variance`.
**How** — `flat`: full-memory `PCA(svd_solver="randomized", random_state=42)` on fully-real rows flattened to 29·D, capped `--flat-n-components 1024`. `flat-full`: exact full spectrum via streamed Gram matrix `XᵀX` + center correction (~18 GB peak ESM-C / ~4 GB ESM-IF). Cross-mode validation (flat-full): zero/boundary/eos_bos_repeat spectra must match within 1e-6 per toolkit. Threshold table at 50/80/85/90/95/99%.
**Notes** — CLI: `--pca-mode flat|flat-full`, `--force`. CSV caching with validity checks. matplotlib optional (CSVs still written without it).

### `09_padmode_subset_auc.py`
**Purpose** — Pad-mode comparison on the FLAT modelling grid: overall AUC cannot separate pad modes (real-slot signal identical) → recompute AUC on only the informative padded rows (~1443 terminus peptides per toolkit), XGBoost only.
**Input** — `models/flat/cv_results_xgb_*_flat_*.json` (`outer_val_predictions` per fold 0..5), `data/processed/df_all_with_folds.csv` (`label`, `fold`), `pad_mask` + `row_indices` from raw H5s (one per toolkit; masks identical across modes within toolkit).
**Output** — `results/padmode_subset_auc.csv` (per toolkit × padtype × learner × pca: `auc_padded`, `n_padded`, `auc_nonpadded`, `auc_overall`, fold std) + stdout pivot tables.
**How** — "Informative" = ≥1 pad AND ≥1 real slot (excludes all-pad notfound rows); scatter H5 row order → df order via `row_indices`; scatter fold predictions back onto full df (length + label-consistency checks, every row covered once); `roc_auc_score` on subsets.
**Notes** — No CLI; hardcoded `models/flat` (prints server rsync hint if missing). Filename regex supports lr_l2/rf but reads xgb only. Overlaps `10_pad_subset_auc.py` — see relationship map.

### `10_pad_subset_auc.py`
**Purpose** — Same question on the (now-archived) SLOT grid + pairwise probability deltas between modes. Reads archived results under `runs/slot_legacy/`; slot PCA mode has been removed from the pipeline, so no new inputs.
**Input** — `runs/slot_legacy/**/cv_results_xgb_handcrafted_sparse_esmc_win_*_pca9_*.json` (`--json-dir`, `--pattern`), `data/processed/embeddings_prepared/esmc_win_zeropad_prepared.h5` (`--pad-h5`: `pad_mask`, `folds`, `labels`, `pad_counts`), `df_all_with_folds.csv`.
**Output** — `results/tables/pad_subset_auc_<tag>/{<tag>.csv, _pivot.csv, _pairwise.csv, _rows.csv}` (`--save-rows`: per-row probabilities per mode + metadata).
**How** — `pad_row = pad_mask.any(axis=1)` (any-pad — differs from 09's informative mask); reconstruct out-of-fold probability vectors via fold scatter; pad/real/global ROC-AUC + pad PR-AUC; pairwise |Δprob| stats between modes; label checks vs H5.
**Notes** — CWD-dependent output. Generic `--json-dir`/`--pattern` could subsume `09_padmode`'s grid, but `09_padmode` stays purpose-built (flat grid, both toolkits) — both kept.

### `49_a0101_external_plots.py`
**Purpose** — Thesis figures for the HLA-A*01:01 external validation: the 30 XGB+BLOSUM50 nested-CV inner models from `runs/r19_rmdup/h6/models/flat` (run-tag `xgb_blosum50_flat`) scored with no retraining on the a0101 set by `14_predict_external.py`. Four standalone panels (one LaTeX figure each): ROC + per-model band, PR + prevalence baseline, score distributions with thresholds, per-model AUC spread by outer fold.
**Input** — `data/processed/hla_a0101/predictions/xgb_blosum50_flat_external_{metrics.json,predictions.csv}` (copied from hub1, identical layout).
**Output** — `results/figures/external_a0101/`: `a0101_{roc,pr,score_dist,per_model_auc}.png` + one `caption.txt` each (caption outside the figure, 44_/45_ convention). Ensemble AUROC recomputed from the CSV and hard-checked against the JSON before plotting.
**How** — Pure numpy ROC/PR (no sklearn); Mann-Whitney AUROC with tie-averaged ranks.
**Notes** — AUPRC 0.806 is shown against the 0.726 prevalence baseline, not quoted alone. `11_`–`48_` predate this entry and are not yet indexed here (known drift, see overnight reports).

### `plot_padmode_data_compare.py`
**Purpose** — 11-bar held-out AUC-ROC figure for the data-comparison grid: sparse one-hot AA, BLOSUM50, BLOSUM50+engineered, 4 ESM-C pad modes, 4 ESM-IF pad modes.
**Input** — `--tsv`: aggregate TSV from `extract_model_metrics.py` (e.g. `runs/<...>/results/model_matrix_*.tsv`; needs `model_key`, `feature_set`, metric column).
**Output** — `results/figures/investigation/padmode_data_compare_auc_roc.{png (dpi 200), csv}`.
**How** — Filter `--model` (default xgb); fixed `BAR_ORDER` of 11 feature keys; group colors (csv grey, esmc red, esmif blue); value labels; dashed separators after bars 3 and 7; title "embeddings @ 90% EV, held-out AUC-ROC".
**Notes** — `--metric heldout_auc_roc` default. CWD-relative out dir. Missing feature sets warned, not fatal. Pure matplotlib — either env.

---

## ESM pad-mode validation probes (Python, 4)

All four print to stdout only — no files written. These are the experiments that justified the pad-mode design in `tools/esm/embed_peptides_esmc.py` and `tools/esm/embed_peptides_esmif.py`.

### `embed_test_esmc.py`
**Purpose** — Minimal probe of the ESM-C tokenizer and pad-token embedding behaviour.
**Input** — None from disk (hardcoded 9-mer `BASE = "ACDEFGHIK"`); weights `ESMC.from_pretrained("esmc_600m")` auto-download.
**Output** — stdout only.
**How** — Decode vocab ids 0–32; encode literals `X - . | <mask> <pad> <cls> <eos> <unk>` + space; embed via `model.encode` + `logits(return_embeddings=True)` under `no_grad`; compare pad-slot vs real-residue L2 norms for pads `[X, -, <pad>, <mask>, <unk>]`; expected-id sanity checks.
**Notes** — ESM-C env (`/mnt/c/Users/olive/anaconda3/python.exe src/investigation/embed_test_esmc.py` from WSL). No CLI. Key finding encoded in the script: pad norms are ~real-residue scale → a downstream CNN cannot detect "empty" by magnitude alone → explicit `is_pad` mask channel needed. Predecessor of `embed_test_esmc_pad.py`.

### `embed_test_esmc_pad.py`
**Purpose** — Scaled ESM-C padding test with explicit attention masking on ~100 real proteins.
**Input** — `data/processed/df_all.csv` (`sequence` column); ESMC-600M.
**Output** — stdout (summary table + interpretation).
**How** — Filter to canonical-AA sequences len ≥ 40; sample `--n` (default 100, rng seed 42); per protein keep a fixed 19-residue real core (10 N-flank + 9 peptide), replace the next `--k` (default 10) tail residues with a pad char from `[<pad>, X, -, <mask>]`; 3 forwards per pad char (auto / explicit bool `sequence_id` mask / fully unmasked) under `no_grad` + bfloat16 autocast; metrics: `real_cos_auto_vs_mask` (≈1 → model already auto-masks), `real_cos_full_vs_mask` (leak), `pad_norm`, `pad_real_cos`.
**Notes** — CLI `--n`, `--k`. ESM-C env; cwd = repo root. Mask semantics from `esm/layers/attention.py` (`mask = seq_id_i == seq_id_j`) — real↔pad blocked but pad↔pad still attends (issue #299 quirk). Results fed the design of `tools/esm/embed_peptides_esmc.py` → the 4 `esmc_context_embeddings_*.h5`.

### `embed_test_esmif.py`
**Purpose** — Minimal ESM-IF probe: are NaN-coordinate "gap" residues (ESM-IF's in-distribution "no structure here" signal from span-masking training) finite and sane as a pad representation?
**Input** — `--pdb` optional (default: smallest file among `data/processed/structures/alphafold/*.pdb`); ESM-IF1 (`esm_if1_gvp4_t16_142M_UR50`).
**Output** — stdout (per-probe checks + verdict section).
**How** — `load_coords` (chain A) → `[L, 4, 3]`; build 10 all-NaN rows; append (C-flank) and prepend (N-flank); check finiteness of the full representation + gap-slot norms vs real-residue median norm.
**Notes** — fair-esm env (conda `esm_gpu`, H100 cluster). cwd = repo root. Verdict logic: both finite → NaN-coord gaps usable as the ESM-IF pad representation (mirrors AntiFold's gap tokens); NaN propagation → fall back to post-model zero-vector padding. Predecessor of `embed_test_esmif_pad.py`.

### `embed_test_esmif_pad.py`
**Purpose** — Ports `embed_test_esmc_pad.py` metrics to ESM-IF (pad = NaN-coord gap residue); validates the exact `pad_rep`/`eos_rep` constants that `tools/esm/embed_peptides_esmif.py` uses for its fill modes (esp. eos-repeat) before the full embedding run.
**Input** — `--pdb-dir data/processed/structures/alphafold` (samples the `--n` default 20 smallest structures); ESM-IF1.
**Output** — stdout (per-structure progress + summary + interpretation).
**How** — `CoordBatchConverter.forward`; representation offset check (`rep_len − L == 2`, BOS/EOS); baseline `rep_nogap`; append `--k` (default 10) NaN rows; gap-masked vs forced-unmasked reps; metrics: finite gap embeddings, `real_cos_gapmask_vs_nogap` (inertness), `real_cos_unmasked_vs_gapmask` (leak), pad/real norms + cosines, `eos_norm`/`eos_real_cos` (the eos-repeat constant).
**Notes** — fair-esm env; CLI `--n`, `--k`, `--pdb-dir`; cwd = repo root. Key conclusions: (a) gapmask ≈ nogap → safe to embed the full chain and post-fill pads; (b) never override the auto `padding_mask` (forces NaN into real positions); (c) non-finite gap embeddings → fall back to zero vectors.

---

## Embedding inspection & QA (Python, 4)

### `inspect_window_embeddings.py` — current generation
**Purpose** — Inspect and cross-compare the 8 window-mode pad-mode H5s: do the padding modes differ only in padded slots (real slots identical across modes)?
**Input** — One or more window H5s (canonical: the 8 files in `data/processed/embeddings/` + optional legacy files) + `csv_path` (`df_all.csv`, `label` column only).
**Output** — `--out_dir` (default `results/embedding_inspection/windows*`): `pairwise_mode_diffs.csv`, `comparison_table.csv`, `slot_norm_curve.png`, `pairwise_diff_hist.png`, `status_breakdown.png`, `pca_windows.png` + stdout.
**How** — Per-file probe streamed in `--chunk` (2048) row chunks — never loads a full ~2.6 GB array; schema detection (`window29` / `legacy_esmc` / `legacy_esmif` / `context2d`); attrs dump; `pad_group` from the `pad_mode` attr; `status` counts (0=primary, 1=af2, 2=missing, 3=notfound); per-slot mean norms + coverage; pad vs real slot median norms. Cross-mode (≥2 window29 files): row alignment via `row_indices`, `pad_mask` identity check, **max abs diff on REAL slots** (≈0 ⇒ modes differ only in padding), pad-constancy checks (zero-mode exact 0; padtoken per-dim std ≈ 0), pairwise per-row Frobenius diffs, cosine of mean-pooled real slots, PCA-lite (≤`--pca_n` 10k rows).
**Notes** — CLI: positional `h5_paths...` + `csv_path`, `--out_dir`, `--chunk 2048`, `--pca_n 10000`, `--seed 42`. Any subset of files OK. Either env, no GPU. Slot bands: 0–9 N-flank, 10–18 peptide, 19–28 C-flank.

### `inspect_embeddings.py` — legacy generation
**Purpose** — Summarize + visualize single-context or 3-region (peptide/N-flank/C-flank) ESM embedding H5s, positives vs negatives.
**Input** — `h5_path` (legacy keys `context_emb`/`context_if_struct` or `peptide_emb`/`n_flank_emb`/`c_flank_emb` + `*_if_struct`) + `csv_path`. Docstring example H5s no longer on disk.
**Output** — `--out_dir` (default `results/embedding_inspection/`): 8 PNGs (L2 norm distributions, per-dim mean diff, cross-region cosine (3-region only), inter-sample cosine, PCA, t-SNE, top discriminative dims, norm vs length) + `embedding_summary.csv` + per-protein zero-embedding coverage stdout.
**How** — Format auto-detect; row alignment via `row_indices`, else 1:1, else key join on peptide/uniprot; Mann-Whitney on norms and per-dim (Bonferroni-corrected, rank-biserial effect sizes); 2000 random pair inter-sample cosines; PCA ≤50 comps; t-SNE ≤`--max_tsne` 5000.
**Notes** — Either env, no GPU. For the current 29-slot window files use `inspect_window_embeddings.py` instead.

### `report_structure_coverage.py` — legacy generation
**Purpose** — Quantify structure coverage (real vs missing structure) for an ESM-IF embedding run by joining dataset CSV, embedding H5, and a known-missing list.
**Input** — `--df` (e.g. `df_all.csv`, needs `uniprot_id`), `--h5` (`uniprot_ids` + `context_if_struct`/`context_emb`), `--missing` optional TSV (no header, first column = uniprot_id; treated as empty if path doesn't exist).
**Output** — `--out` dir: `structure_coverage_report.json` (protein-level, peptide-level, protein-peptide-level) + `protein_level_missingness.csv` + stdout.
**How** — "Missing structure" = all-zero embedding row; protein-level set intersection/coverage rate; peptide-level zero-row rate; per-protein mean `ctx_missing_rate` → all/any-missing counts.
**Notes** — Assumes H5 rows positionally aligned with df rows (only valid if H5 written in df order). Legacy schema — for window files, equivalent coverage comes from the `status` dataset via `inspect_window_embeddings.py`. Either env.

### `summarize_embeddings.py` — legacy generation
**Purpose** — Quick zero-vector-rate comparison across one or more single-context embedding H5s.
**Input** — One or more H5 paths as plain positional args (needs 2D `context_if_struct` or `context_emb` keys); optional `uniprot_ids`, attrs `device`/`cache_size`.
**Output** — stdout only: per-file detail + comparison table (Rows / Embedded / Zero% / Proteins / MeanNorm).
**How** — Reads the full 2D context array; zero = L2 norm 0; unique-protein counts from `uniprot_ids`; per-file errors caught, never abort the batch.
**Notes** — No argparse (plain argv, sorted). Loads the full array — don't point it at multi-GB window tensors (would `KeyError` anyway, 2D keys only). Either env. Lightest sibling of `inspect_embeddings.py` / `report_structure_coverage.py`.

---

## Script relationships

```
Pad-probe chains (validated design → production writers):
  embed_test_esmc.py → embed_test_esmc_pad.py
      → tools/esm/embed_peptides_esmc.py → data/processed/embeddings/esmc_context_embeddings_{zeropad,padtoken,impute_bos_eos,impute_boundary}.h5
  embed_test_esmif.py → embed_test_esmif_pad.py
      → tools/esm/embed_peptides_esmif.py → data/processed/embeddings/esm-if_test_{zero,pad,boundary,eos_bos_repeat}.h5

Inspection:
  8 window H5s → inspect_window_embeddings.py (real-slot identity across pad modes)
  legacy H5s (no longer on disk) → inspect_embeddings.py / report_structure_coverage.py / summarize_embeddings.py

Modelling/analysis chain:
  window H5s → pipeline 03_prepare_embeddings.py → embeddings_prepared/ → 04_modelling.py (flat|flat_raw grids)
      → models/{flat,flat_raw}/cv_results_*.json
      → 05_model_analysis.py (per-run deep dive) / 07_compare_heldout_roc.py (cross-run overlay) / 06_feature_importance.py (from pickles)
      → 08_pca_variance_analysis.py (EV curves)
      → 09_padmode_subset_auc.py (flat grid, pad modes) / 10_pad_subset_auc.py (archived slot grid, pad modes)
      → extract_model_metrics.py TSV → plot_padmode_data_compare.py (11-bar figure)

Structure/coordinate audit chain:
  11_isoform_structure_audit.py (earlier-gen, API-based) — standalone
  09_sequence_consistency_audit.py (step 1: alignment_audit.csv)
      → 10_dynamic_coordinate_translation.py (step 2: clean/rescued/quarantined cohorts)
  12_indexing_audit.py — standalone df-internal tripwire (1idx_inclusive convention)

R analyses:
  01_structural_filtering_plots.R + 04_data_overview_figures.R — depend on pipeline r/04 artifacts
  09_numeric + 10_categorical + 11_structural logo — feature-association analyses on df_all*.csv
```

`09_padmode_subset_auc.py` vs `10_pad_subset_auc.py` — same scientific question, different grids: 09 = flat grid, both toolkits, XGB, informative mask (≥1 pad AND ≥1 real) from raw H5 + `row_indices`; 10 = archived slot grid, ESM-C prepared H5, any-pad mask, pairwise Δprob + per-row export. 10's generic CLI could cover 09's grid, but 09 stays purpose-built; both kept.

## Cross-cutting gotchas

1. **Broken config import** — `05_model_analysis.py`, `06_feature_importance.py` need `PYTHONPATH=src/pipeline/python` (their bootstrap inserts only `src/investigation`). (`02_datasplit_analysis.py` fixed 2026-11-05.) Not fixed yet for 05/06; documented workaround.
2. **R setwd double-bind** — `04`, `09_numeric`, `10`, `11` need repo-root launch for `source(functions.R)`, then `set_working_directory()` hard-setwds per username and stops for unknown users (WSL `olivers` fails; `olive` branch is a Windows path).
3. **Not re-runnable today (inputs missing)** — `01_structural_filtering_plots.R` (4 CSVs gone), `02_pca_optimization_analysis.R` (JSONs gone; also superseded), `04_data_overview_figures.R` (needs pipeline r/04 rerun for `sankey_counts.csv`).
4. **Legacy vs current H5 generation** — `inspect_embeddings.py`, `report_structure_coverage.py`, `summarize_embeddings.py` target single-context/3-region H5s no longer on disk; current generation is `inspect_window_embeddings.py` + the 8 window H5s.
5. **Numbering collisions** — two 09s, two 10s, two 11s (different topics, chronological accretion).
6. **Uncreated output dirs** — several scripts `ggsave`/`png()` into dirs they never `dir.create` (e.g. `results/categorical/residue_bars/`, `results/figures/overview/`) — must pre-exist.

## Current runnability

| Script | Input present? | Runnable as-is? |
|---|---|---|
| `01_structural_filtering_plots.R` | No (4 CSVs missing) | No |
| `02_pca_optimization_analysis.R` | No (JSONs missing) | No — superseded |
| `04_data_overview_figures.R` | No (`sankey_counts.csv`) | No — needs pipeline r/04 rerun |
| `09_numeric_feature_analysis.R` | Yes | Yes (user `olive`, Windows R, repo root) |
| `10_categorical_residue_analysis.R` | Yes | Yes (same caveat; 2 subdirs must pre-exist) |
| `11_structural_preference_logo.R` | Yes | Yes (same caveat) |
| `12_sequence_logos.R` | Yes (0201 default; a0101 folds CSV local) | Yes — `--data/--prefix/--allele` args for new alleles |
| `02_datasplit_analysis.py` | Yes | Yes |
| `29_build_cluster_map.py` | Yes | Yes |
| `30_plot_fold_audit.py` | Yes (needs 02 + 29 outputs) | Yes |
| `31_fold_similarity.py` | Yes | Yes (~2 min compute; `--reuse-table` for replots) |
| `32_fold_scatter.py` | Yes | Yes (needs `umap-learn`; ~2 min per context) |
| `33_fold_descriptive.py` | Yes | Not run (needs cluster map; ~1 min at 500 perms) |
| `34_c2st_simple.py` | Yes | Not run (needs sklearn; ~200 perms iterate, 2000 final = hours) |
| `05_model_analysis.py` | Depends on models/ JSONs | Yes, with PYTHONPATH workaround |
| `06_feature_importance.py` | Depends on models/ pickles | Yes, with PYTHONPATH workaround |
| `07_compare_heldout_roc.py` | Depends on models/ JSONs | Yes — fully portable |
| `08_pca_variance_analysis.py` | Yes (8 window H5s) | Yes |
| `09_padmode_subset_auc.py` | Needs `models/flat/` JSONs | Yes if dir present |
| `10_pad_subset_auc.py` | Needs archived `runs/slot_legacy/` JSONs | Yes |
| `plot_padmode_data_compare.py` | Needs run TSV | Yes |
| `embed_test_esmc*.py` | Yes (df_all.csv / none) | Yes — ESM-C env |
| `embed_test_esmif*.py` | Yes (PDBs) | Yes — fair-esm env |
| `inspect_embeddings.py`, `report_structure_coverage.py`, `summarize_embeddings.py` | Legacy H5s gone | Only against legacy files |
| `inspect_window_embeddings.py` | Yes (8 window H5s) | Yes |
| `09/10_dynamic`, `11_isoform`, `12_indexing` audits | Yes (df_all + PDBs) | Yes (11 partially networked) |
