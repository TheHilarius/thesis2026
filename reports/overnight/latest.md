# Thesis Overnight — 2026-12-10

## Summary

15 new commits landed since the previous report, all on 2026-12-09 (`f94d091..origin/hilarius`, tip `e8cc331`): the cross-allele 13×13 results table, the A02 DeLong comparison, cross-allele heatmap figures and 13-allele differential logos are now committed, six new A02-supertype allomorphs were registered across Python/R/shell, the UniProt FASTA fetch got retry-with-backoff plus fail-loud behaviour, and the FFNN dropout/batch-size sweep campaigns got their analysis scripts and wrappers alongside an XGB feature-importance battery and a 300M-vs-6B nested-CV compare wrapper. An invalid fake-random-binder run (h6, no X-termini flanks) was deleted from the tree (~200k lines, one 18.3 MB dump). Two previously carried items are resolved (cross-allele tables/figures now tracked; netMHCpan wrapper `mkdir -p`), while the DeLong/Holm copy count grew to 15/17 files, two scripts now both number `53`, and a new hard R dependency (`ggnewscale`) is unpinned in `renv.lock`.

## Past 7 Days

Calendar window 2026-12-04..2026-12-10: 48 commits. Commits per day (count then date):
      8 2026-12-04
     25 2026-12-07
     15 2026-12-09
0 commits on 12-05, 12-06, 12-08 and 12-10; most recent day with activity is 2026-12-09 (re-derived this run: `git log --format=%ad --date=short --since=2026-12-04 --until=2026-12-11 origin/hilarius | sort | uniq -c` → the three lines above, total 48). Theme level only (file:line detail belongs under ## Changes):

- **Allele-switch generalization across 13 HLA tags (12-04)** — tag-derived path/label helpers, a generic netMHCpan sbatch wrapper, a config allowlist, external scoring for every non-0201 tag with a never-self-score guard, and the cross-allele matrix collector.
- **Optuna campaign reliability and figure/fold-audit corrections (12-04)** — reopen-and-retry around `study.optimize` for NFS sqlite hiccups, refit jobs pinned to `--array=0`, an `05f` crash fix, fold-audit plot rework and restyled compare plots with tracked captions.
- **Cross-allele thesis figures, an A02 significance panel, and four new sweep campaigns (12-07)** — the 13×13 heatmap + A02-supertype bar panel with a paired-DeLong script, FFNN depth/lr/dropout and CNN 2-layer kernel/channel 2D grids with new pipeline flags and analysis scripts, ESM-C 6B campaign machinery (dimselect PCA mode, 6B NN baseline runner), and the fake-protein binder re-run on the thesis split.
- **Results finalization and multi-allele figure output (12-09)** — cross-allele matrix + A02 DeLong tables, cross-allele heatmap variants and the A02 transfer figure, differential logos with p-value TSVs for 13 alleles, and two further color-scheme iterations.
- **Sweep-campaign closure plus robustness and scope work (12-09)** — FFNN dropout/batch-size performance scripts closing the simple-search campaign, an XGB feature-importance battery, a 300M-vs-6B nested-CV compare wrapper, UniProt fetch retry/backoff, six new A02 allomorphs, and removal of the invalid h6 fake-binder run.

## Changes

Only `f94d091..origin/hilarius` (15 commits, all 2026-12-09); nothing here was covered by previous reports (their range was empty).

**Cross-allele results, tables and figures**
- `2a1a332` — commits `results/tables/cross_allele_matrix.csv` (14 lines, 13×13), `results/tables/cross_allele_matrix.json` (2,079 lines) and `results/tables/a02_delong.csv` (3 lines); these close the previously carried "headline cross-allele figures have no repository record" finding.
- `7926c31` — adds six figure files under `results/figures/cross_allele/` (`cross_allele_heatmap_mako_rocket.{png,pdf}`, `cross_allele_heatmap_viridis.{png,pdf}`, `a02_supertype_transfer.{png,pdf}`), 0 lines of code.
- `e8cc331` — `src/investigation/51_cross_allele_heatmap.R` rewritten to render both heatmap variants side-by-side (`pA1` at `:91` mako+rocket two-scale, `pA2` at `:123` single viridis; `ggsave` at `:142-148`), new `library(ggnewscale)` gate at `:34-36`, shared `hm_theme` extracted.
- `4eef050` — 39 figure/TSV files: `results/figures/logo/hla_*/{differential_logo_19mer_difflogo.png, differential_logo_19mer_difflogo_js.png, difflogo_pvalues.tsv}` for 13 alleles, produced by `src/investigation/13_difflogo_significance.R` (output dir is its CLI arg at `:59`).

**A02 allomorph registration (6 new tags)**
- `c1849fc` — adds `hla_a0202`–`hla_a0206` and `hla_a0211` (13 → 19 tags) in five separate copies: `src/pipeline/python/config.py:55-60` allowlist, `src/pipeline/r/functions.R:1652-1657` `ALLELE_TAGS`, `src/pipeline/python/14_predict_external.py:95-98` `REVERSE_ALLELE_PREFIXES`, and the `case` statements in `src/run/run_netmhcpan_allele_slurm.sh:45-47` and `src/run/run_train_allele_slurm.sh:55-57`; plus six new `ANCHOR_MAP` entries in `src/pipeline/r/08_aa_encoding.R:32-43`. Receipt/log dirs moved to `logs/netmhcpan_581` with an in-job `mkdir -p` (`run_netmhcpan_allele_slurm.sh:7-8,74`), closing the carried "missing sbatch output dirs for the netMHCpan wrappers" item.

**Fetch robustness**
- `b470b7b` — `src/fetch/fetch_uniprot_fastas.py`: 5-attempt exponential backoff honouring `Retry-After` (`:96-117`), then fail-loud: deletes the partial FASTA and exits 1 if any batch exhausted retries (`:135-141`), replacing the old per-batch print-and-continue.

**FFNN sweep closure (dropout, batch size)**
- `58dddda` — new `src/investigation/53_ffnn_dropout_performance.py` (517 lines; pooled OOF AUC bars + vs-anchor Holm DeLong).
- `d35fd85` — new `src/run/run_ffnn_batch_slurm.sh` (141 lines, batch size per array task, per-value subdirs).
- `dc00723` — new `src/investigation/54_ffnn_batch_performance.py` (511 lines), "closes simple-search campaign".
- `dc54e88` — optional `LR`/`DROPOUT` pass-through in `run_ffnn_batch_slurm.sh` via a `MODEL_ARGS` array (`:73-85`, call sites `:121,144`).

**Feature importance and embedding comparison**
- `527d0af` — new `src/investigation/53_xgb_feature_importance.py` (803 lines: grouped permutation + mean-ablation + gain + TreeSHAP over the four canonical h6 XGB arms, optional fake-binder pass) and `src/run/run_feature_importance_h6.sh` (33 lines).
- `e608cd3` — new `src/run/run_embedding_compare_slurm.sh` (180 lines): four nested-CV runs (CNN/FFNN × 300M/6B) with smoke/`--only`/`--hours` switches; `nvidia-smi` guarded (`:110,179`).

**Analysis-plot corrections**
- `3c4d22f` — `36_cnn_channel_performance.py`, `37_cnn_2layer_k2_performance.py`, `52_cnn_2layer_chan2d_performance.py`: data-driven kernel titles with a hard consistency check, cascade-rule anchors (previous accumulated winner, not in-sweep best), 2D baseline bar.
- `d663a38` — `37_cnn_2layer_k2_performance.py`: anchor fixed at accumulated champion `c128`, champion label on the 1-layer reference bar, and always-drawn brackets (`_champion_brackets`) so an all-ns family stays visible.

**Cleanup**
- `63e3c59` — deletes all 14 tracked files of `runs/fake_protein_netmhcpan_h6/` (200,070 lines, incl. 18,340,010-byte `scores.csv.gz`) as an invalid run (no X-termini flanks). The `_xpad` sibling run stays tracked.

## Experiments / Results

Only repository-supported results; no script executed this run (`command -v Rscript` → none; checks are `git show`/`git grep`/shell only).

New this range:

- **Cross-allele matrix** (`results/tables/cross_allele_matrix.csv`): diagonal (within-allele nested-CV AUC) ranges 0.7375 (`hla_b1501`) to 0.8595 (`hla_a3001`); off-diagonal (transfer) AUC ranges 0.5248 to 0.6710 — computed this run from the committed CSV. `hla0201` row transfers at 0.5996–0.6710; the highest transfer is `hla0201`-model → `hla_a0207` data at 0.6710.
- **A02 DeLong comparison** (`results/tables/a02_delong.csv`): on `hla_a0201` (n = 45,278, 21,127 positive) native model 0.768792 vs A02:07 donor 0.595636, delta 0.173156, z = 57.20, p reported as 0.0 (underflow), CI95 [0.167223, 0.179089]; on `hla_a0207` (n = 4,788, 2,660 positive) native 0.747130 vs A02:01 donor 0.671045, delta 0.076084, p = 1.16e-13, CI95 [0.055990, 0.096179].
- **Per-allele differential logos**: `difflogo_pvalues.tsv` for 13 alleles (e.g. `hla_a0101`: 13 of 19 positions BH-significant, `P3` and `P9` at p_BH = 0; `N5`, `N4`, `C3`–`C5` not significant), each with effect sizes (`js_divergence`, `max_abs_delta`) alongside p-values.
- **No campaign outputs committed** for the new FFNN dropout/batch sweeps, XGB importance battery or 300M-vs-6B comparison: `git ls-tree -r origin/hilarius runs/ | grep -cE 'ffnn_sweep|xgb_feature_importance|embedding_compare'` → 0. Those results exist only on the cluster.

Standing results, unchanged and re-verified at `e8cc331`: handcrafted layer on h6 (BLOSUM50 0.768816 ± 0.006517 vs 0.770352 ± 0.004892, paired DeLong delta +0.001522, p = 0.1323 — last row of `runs/r19_rmdup/plots/handcrafted_helping_h6.csv`, field mismatch still present); fake-protein binder funnel on the `_xpad` run (77,000 → 51,128,669 9-mers → 1,190,513 binders → 1,000,000 scored windows); 6B dimselect pin N = 1437 → 0.7188 ± 0.0042 vs 0.7180 ± 0.0049.

## Code Review — Shortcomings & Issues

New findings first (severity: bug | risk | maintainability | style), prioritised for redundancy/over-engineering, then carried items re-verified at `e8cc331`.

1. **RISK — new hard R dependency `ggnewscale` is unpinned and blocks the whole script** — `src/investigation/51_cross_allele_heatmap.R:34-36` `stop()`s if the package is missing, but `renv.lock` (227 packages) does not contain `ggnewscale` (`git show origin/hilarius:renv.lock | grep ggnewscale` → empty) and no other file mentions it. Why it matters: the project pins its R environment, yet a clean clone cannot run the script at all — including variant 2 (`pA1`/`pA2` at `:123`), which needs only `viridisLite`/`scales` and no new package. The lazy fix: add `ggnewscale` to `renv.lock` *or* move the `stop()` inside the variant-1 branch so the single-scale variant still renders.
2. **RISK — committed figures predate the committed code that produces them** — `7926c31` added all six `results/figures/cross_allele/*` files with 0 insertions (stat: "6 files changed, 0 insertions(+), 0 deletions(-)"); the generating script only arrived in `e8cc331`, whose message is "change color scale of the cross-allele plot". Why it matters: whether the tracked PNGs/PDFs match the tracked script cannot be verified from git; one re-render decides it (`env_r/bin/Rscript --vanilla src/investigation/51_cross_allele_heatmap.R`, per the header at `:31`) and either confirms or refreshes them.
3. **MAINTAINABILITY (carried, worsened) — DeLong/Holm logic now duplicated in 15–17 scripts** — `def holm_adjust` in 15 files, `def delong_structure` in 17 (was 13/15 at `f94d091`), the two new copies added by `58dddda` and `dc00723`, each self-documented as "Stats code copied verbatim from 39_ffnn_width_performance.py" (`53_ffnn_dropout_performance.py:44`, `54_ffnn_batch_performance.py:42`). Why it matters: a correction to the test must now land in 17 places; the repo already proves the reuse path (`50_dimselect_budget_delong.py:50-53` `importlib`-loads `18_encodings_sweep_delong.py`). One `delong.py` module plus that existing pattern is the whole fix — copy-paste is the over-engineering here.
4. **MAINTAINABILITY (carried, worsened) — the 19-tag allele list is hand-synced in five files** — `c1849fc` had to edit `config.py:55-60`, `functions.R:1652-1657`, `14_predict_external.py:95-98`, `run_netmhcpan_allele_slurm.sh:45-47` and `run_train_allele_slurm.sh:55-57` (plus comment blocks) to add six tags; `config.py:54` itself says "Keep in sync with ALLELE_TAGS in src/pipeline/r/functions.R". Why it matters: the next tag addition is a five-file edit where a missed copy fails at runtime (or silently, in a comment). A single generated list — or one source file both languages read — removes the class.
5. **MAINTAINABILITY (carried, worsened) — script-number collisions and a stale README** — two scripts now both number `53` (`53_ffnn_dropout_performance.py`, `53_xgb_feature_importance.py`), alongside existing `50`×3, `51`×2 and `52`×3 collisions; `src/investigation/README.md:5` still claims "33 scripts (6 R, 27 Python)" while the directory holds 92 files (81 `.py`, 10 `.R`). Why it matters: "run script 53" is ambiguous, and the README is the index readers trust. Renumbering is optional; fixing the count and stating the collisions is not.
6. **MAINTAINABILITY (carried) — sweep wrappers keep being cloned** — `run_ffnn_batch_slurm.sh:11` opens with "clone of run_ffnn_dropout_slurm.sh" (155 vs 143 lines, 136 differing lines), the same pattern as the nine `cnn_2layer_k19_k*` registry blocks in `05c_cnn_models.py:112-147`. Why it matters: each clone duplicates sbatch headers, log mkdirs and `nvidia-smi` handling — the guard fix had to be re-applied per file (see 8).
7. **STYLE — magic constants in new wrappers** — `run_netmhcpan_allele_slurm.sh:7-8,74` hardcodes `logs/netmhcpan_581` (an apparent job/session suffix) in three places; `run_feature_importance_h6.sh:17` sets `#SBATCH --output=runs/xgb_feature_importance/logs/%x_%j.out` while the directory is only created at `:19`, inside the job. Why it matters: the second is the same class as the previously carried "sbatch output dirs" issue (Slurm opens the output file before the script's `mkdir` runs), and the first means the next batch needs a three-site edit.
8. **BUG (carried, re-verified) — three wrappers still fatal on bare `nvidia-smi`** — `src/run/run_cnn_single_slurm.sh:25`, `run_cnn_flank_slurm.sh:26`, `run_cnn_2layer_slurm.sh:24` call bare `nvidia-smi` under `set -euo pipefail` (`git grep -n 'nvidia-smi' origin/hilarius -- src/run/` re-run this range; every other wrapper uses `|| true` or a guarded substitution). Why it matters: the documented NVML failure still kills these jobs before training; fix the class in every wrapper, not per file.
9. **MAINTAINABILITY (carried, re-verified) — handcrafted-helping CSV row/header mismatch** — `runs/r19_rmdup/plots/handcrafted_helping_h6.csv` header has 4 fields, last row `delong_hc_minus_blosum,,,0.001522,0.1323` has 5 (written by `50_handcrafted_helping_h6.py:145`). Why it matters: `pandas.read_csv` rejects the file, so the headline delta/p can only be read by hand.
10. **RISK (carried, re-verified) — ~24.6 MB of derived score dumps still tracked** — `runs/fake_protein_netmhcpan_h6_xpad/` retains `scores.csv.gz` (18,341,303 B), `top10.csv` (3,033,514 B), `bottom10.csv` (3,175,639 B); `.gitignore:188` covers only `runs/fake_protein_netmhcpan/`, so no glob protects the `_xpad` run (or a re-run of the now-deleted h6 run) from landing again. History is append-only; the lazy fix is the glob lines, not a rewrite.
11. **MAINTAINABILITY (carried, re-verified) — refit-selection leakage unchanged** — `05e_cnn_optuna_tune.py:406` and `06e_ffnn_optuna_tune.py:399` still score the outer bucket with `predict_probs(net, vl, device)` after `train_fixed_budget(..., vl, ...)` selected on that same bucket; neither file is touched by this range. Why it matters: `nested_summary.json` numbers from `--refit` remain selected-on-test until fixed.

No other findings: the new analysis/plot code (`3c4d22f`, `d663a38`, `527d0af`) is domain logic with no stdlib equivalent to reinvent, and the `b470b7b` retry loop is the minimum correct fix rather than a dependency (`urllib3.Retry` would only work if the transport were swapped).

## Potential Issues

1. **Cluster residue from mis-wired smoke jobs (process, carried)** — `93abf65` records smoke job 343601 crashing on a stale study and 343602 writing "junk into the 6B out-root"; cleanup is not visible from git. Check before trusting 6B campaign numbers.
2. **New-campaign outputs outside git (data/process)** — `runs/ffnn_sweep/`, `runs/xgb_feature_importance/`, `runs/embedding_compare_6b/` contribute 0 tracked files, so the dropout/batch verdicts, the XGB importance battery and the 300M-vs-6B comparison exist only on the cluster (verified this run by `git ls-tree -r ... runs/ | grep -cE ...` → 0).
3. **Six new allomorphs carry copied anchor sets (observation, authors' question)** — `08_aa_encoding.R:32-43` gives `hla_a0202`–`hla_a0206`, `hla_a0211` the identical `p2`/`p9` anchor residues as `hla_a0207`. Is that a sourced supertype assumption or a placeholder? Authors' call; it drives the script's sanity checks for the new tags.
4. **Per-allele data for the 6 new tags is not in git (data, carried but now 19 tags)** — `data/processed/hla_a020*/` and their H5s/predictions are gitignored, so the registration in `c1849fc` is code-only from a clone's perspective.
5. **Refit-selection leakage (carried, see Code Review 11)** — blocks trust in `nested_summary.json`.
6. **Two split files kept byte-identical by hand (data/process, carried)** — `df_all_with_folds.csv` (`config.py:99`) vs the `_updated_h6_pepcut1.csv` (`config.py:700-701`); the recipe's manual `cp` is load-bearing.
7. **Search space can change underneath persisted studies (carried)** — `load_if_exists=True` in `05e:263`/`06e:256`; this range's optional `LR`/`DROPOUT` pass-throughs (`dc54e88`) are the same hazard class.
8. **Split/vintage provenance (carried)** — no `variant`/`cv_mode` field in result JSONs or captions; sweeps can mix flat and nested runs.
9. **a0101 dataset not auditable from git (carried)** — `data/processed/hla_a0101/` matches `.gitignore:20`; folds and counts live only on the cluster.
10. **No overwrite escape hatch in `04_modelling.py:1791-1807` (carried)** — hard-exits if same-tag pickles exist; no `--force`/`--resume` for crash recovery.
11. **XGB tuning outputs uncommittable (carried)** — `.gitignore:148` plus the 6B dir rules keep them cluster-local without `-f`.
12. **Verification limits (process)** — fresh `git fetch origin hilarius` this run (remote-tracking-ref update only): tip `e8cc331`, range 15 commits; working tree clean (0 dirty files); local branch `hilarius` 301 behind / 0 ahead, verified ancestor, so all file reads used `git show origin/hilarius:<path>`; `command -v Rscript` → none; no script execution in unattended mode; GitHub data taken verbatim as supplied. `reports/overnight/` is gitignored (`.gitignore:114-115`), so this report exists only in the local working tree.

## GitHub

From the collected GitHub data (used verbatim, not re-run): no open PRs (`gh pr list` → []), no open issues (`gh issue list` → []), no workflow runs (`gh run list` → []); repository `TheHilarius/thesis2026` (`gh repo view` → `defaultBranchRef.name` = `hilarius`). From git (re-verified after a fresh fetch): `origin/hilarius` = **e8cc331**, 15 commits ahead of the previous report's tip `f94d091`; local branch `hilarius` at `26ec48d` is **301** behind, 0 ahead, clean tree, verified ancestor of the tip (no divergent local work). No CI is configured, so `git log --oneline` remains the whole index.

## Recommended Next Steps

Five items; previous report's item 5 partially resolved, items 1–4 carried, priorities reordered by what this range touched.

1. **Pin or ungate `ggnewscale` (Code Review 1)** — either `renv::snapshot()` after installing it, or move the `stop()` at `51_cross_allele_heatmap.R:34-36` inside the variant-1 branch so the viridis variant renders on a clean clone. One line either way.
2. **Re-render the cross-allele figures from the committed script (Code Review 2)** — `env_r/bin/Rscript --vanilla src/investigation/51_cross_allele_heatmap.R`, then confirm the tracked `results/figures/cross_allele/*` match (or replace them) so script and figures stop disagreeing by provenance. Also pick the winner variant and delete the loser, as the script header itself instructs.
3. **Close the refit leakage (carried, top scientific finding)** — in `src/pipeline/python/05e_cnn_optuna_tune.py:406` and `06e_ffnn_optuna_tune.py:399`, score the outer bucket from the final-epoch state instead of the state selected on it, then re-run `--refit` before trusting `nested_summary.json`.
4. **Guard `nvidia-smi` in the three remaining wrappers (Code Review 8)** — `run_cnn_single_slurm.sh:25`, `run_cnn_flank_slurm.sh:26`, `run_cnn_2layer_slurm.sh:24`; grep `src/run/` for bare `nvidia-smi` and fix the whole class rather than the files already done.
5. **Dedup + housekeeping batch (Code Review 3, 4, 5, 6, 9, 10)** — one `delong.py` module replacing the 15 `holm_adjust` / 17 `delong_structure` copies (the `d18` `importlib` pattern is the template); single-source the 19-tag list across its five copies before the next tag is added; fix `src/investigation/README.md:5` (33 → 92 files) and note the `50`/`51`/`52`/`53` collisions; add the `.gitignore` globs mirroring `:93-96` for `runs/fake_protein_netmhcpan_h6*/`; fix the 4-vs-5-field row in `runs/r19_rmdup/plots/handcrafted_helping_h6.csv`; generate the `05c` k19 registry entries with a loop and drop or document the k17 family.

Resolved since the previous report: the cross-allele matrix/A02 table and `results/figures/cross_allele/` are now committed (previous step 5, first half); the netMHCpan wrapper now `mkdir -p`s its receipt dir (previous step 5, last clause). Still open despite earlier lists: the `32:30` path typo (`fake_protein` vs `fake_peptide`), the old train wrapper's receipt double-count (`run_train_a0101_slurm.sh:165`), the h6 audit CSV regeneration, the `rewrite_h5_folds.py` decision (still gitignored at `.gitignore:187`, still absent from the tree), and `docs/hla_a0101_run_recipe.md:152`/`:198-201`.

## Reviewed Through

e8cc331
