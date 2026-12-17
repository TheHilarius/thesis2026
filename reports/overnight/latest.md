# Thesis Overnight — 2026-12-17

## Summary

The reviewed range `83fbdc2..origin/hilarius` is empty: a fresh `git fetch origin hilarius` this run confirms the tip is still `83fbdc2` (2026-12-15), so zero commits and zero files changed since the previous report, whose tip was the same commit. The 7-day window therefore contains only already-reported work and shrinks to 9 commits (2026-12-11 drops out of nothing new; 2026-12-10 drops out entirely), with 12-12 through 12-17 all at zero. Because the tip is byte-identical to what the previous report reviewed, every standing finding was re-grepped this run with headline numbers unchanged: `holm_adjust` 20 files, `delong_structure` 22, `_champion_brackets` 9, investigation tree 99 files / 88 Python, 3 unguarded `nvidia-smi` sites, 132 empty cells in the 19×19 matrix, 0 tracked `runs/cnn_*` files. No new results, figures, or model output exist in git for this run.

## Past 7 Days

Calendar window 2026-12-11..2026-12-17: 9 commits. Commits per day (count then date):
      2 2026-12-11
      7 2026-12-15
Re-derived this run (`git log --since=2026-12-11 --until=2026-12-18 --date=short --pretty=%ad origin/hilarius | sort | uniq -c` → exactly the two lines above, total 9): 0 commits on 12-12, 12-13, 12-14, 12-16, and 12-17, so the most recent activity is 2026-12-15. Theme level only (file:line detail belongs under ## Changes; this section intentionally overlaps earlier reports, and all of it was already covered by the previous report):

- **Operational fixes (12-11, 2 commits)** — the XGB 6B tuned wrapper CPU request cut from 24 to 12, and ESM embedding environment provenance corrections across four embed/run files.
- **CNN round-2 sweep campaign (12-15, 7 commits)** — dropout/pooling variants wired into the 1-layer CNN and its modelling entry point, three new sweep wrappers (dropout, LR, pooling) plus anchor pass-throughs on the LR and kernel wrappers, and four analysis scripts closing dropout → pooling → LR → kernel re-check in sequence, each with its own inlined stats block and bracket helper.

## Changes

The reviewed range `83fbdc2..origin/hilarius` contains **no commits and no file changes** (`git diff --name-only 83fbdc2..origin/hilarius` → 0 files; `git log --oneline` → empty, after a fresh fetch this run). There is nothing new to report here, and nothing to repeat: the previous report covered its own range through `83fbdc2`, which is still the tip.

## Experiments / Results

Only repository-supported results; no pipeline script was executed this run (numeric checks are `awk`/`git ls-tree`/`git grep` over `origin/hilarius` output).

- **No new results in git**: the range is empty, so no table, figure, JSON, or model artifact changed.
- **Standing results re-verified at the unchanged tip**: `results/tables/cross_allele_matrix.csv` still has 132 empty cells of 361 (awk this run); `git ls-tree -r origin/hilarius runs/ | grep -c '^runs/cnn_'` → **0**, so no round-1/round-2 CNN sweep output is tracked; `runs/fake_protein_netmhcpan_h6_xpad/` still tracks `scores.csv.gz` 18,341,303 B + `top10.csv` 3,033,514 B + `bottom10.csv` 3,175,639 B for those three alone (`git ls-tree -l` this run).
- **Round-2 AUC figures remain unverifiable from git**: the champion/anchor numbers quoted in wrapper comments (`run_cnn_dropout_slurm.sh:16-18` nominal ~0.6828 / pooled 0.6802; `run_cnn_lr_slurm.sh:30-32` meanmax arm ~0.7210 / ~0.7161) are unchanged in the tree and still rest on untracked JSONs.

## Code Review — Shortcomings & Issues

Findings re-verified at `origin/hilarius` = `83fbdc2` (identical tip to the previous report, so all carried items stand with unchanged numbers). Redundancy and over-engineering first; none are new this run — the range added no code.

1. **MAINTAINABILITY (redundancy, top finding, carried) — the copy-paste stats block** — `git grep -c` at the tip: `def holm_adjust` in **20** files, `def delong_structure` in **22**, `def _champion_brackets` in **9** (re-counted this run). The block is byte-identical across `55_cnn_dropout_performance.py:80-161`, `56_cnn_pool_performance.py:88-169`, `57_cnn_lr_performance.py:87-168`, `58_cnn_kernel_recheck_performance.py:92-173` and the earlier FFNN scripts, and the scripts say so (`# ── stats (inlined from 35_cnn_kernel_performance — proven code)`). Why it matters: a fix to the DeLong variance or Holm step lands in 20–22 places; `56_ffnn_fusion_delong.py:60-62` already shows the reuse path (`importlib`-loading `18_`). The over-engineering is the copying, not the analysis — one `delong.py` module is the whole fix.
2. **MAINTAINABILITY (redundancy, carried) — `_champion_brackets` in nine copies under two signatures** — five copies take `(ax, fam, tag_key, t_to_x, anchor_x, values, …)` (`37:379`, `39:294`, `51:251`, `53:254`, `54:265`), four take `(ax, fam, x_of, anchor_x, values, …)` (`55:258`, `56:268`, `57:272`, `58:273`); `58:49` documents the chain ("mirrors 37/55/56/57's `_champion_brackets`") rather than sharing it. One helper with a callable `x_of` covers both shapes.
3. **RISK (carried) — swept values are not in `run_tag`, so collision avoidance lives only in wrapper comments** — `05a_cnn_modelling.py:306-311` (re-read this run) builds `run_tag` from model + channels + features only; `--dropout`/`--pool`/`--lr` go to the JSON but not the filename. The three round-2 wrappers work around it with one `--out-root` subtree per value (`run_cnn_dropout_slurm.sh:23-33`); a bare local run with a shared out-root still clobbers `cv_results_<same_tag>_<same second>.json` and `<run_tag>_val<vb>.pt`. Lazy fix: one line in the f-string when an override is present.
4. **RISK (carried) — reproduction-anchor globs point at out-roots the wrappers never use** — `55:71-72`, `56:79-80`, `57:77-78`, `58:78-79` default to `runs/cnn_sweep/channels/...` while `run_cnn_channel_slurm.sh:63` defaults `OUT` to `runs/cnn_channels`; `runs/cnn_sweep` has 0 tracked files. Missing anchors degrade to a warning (`57:513`, `58:509`), silently dropping the caption's reproduction line. Question for the authors: which out-root did the channel sweep actually use?
5. **RISK (interpretation, carried) — the meanmax-vs-max sign test picks its direction after seeing the data** — `56:461-467` calls `sign_p_greater(wins, n) if wins >= losses else sign_p_greater(losses, n)` and prints it as "one-sided sign-test p"; with 6 folds that returns half the two-sided value in the majority direction. DeLong `p_adj` is reported alongside, so this is a caption question: two-sided, or directional with the direction fixed in advance?
6. **RISK (carried, top scientific finding) — refit-selection leakage** — `05e_cnn_optuna_tune.py:406-411` (re-read this run): `train_fixed_budget(net, tl, vl, …)` selects state on `vl`, then `predict_probs(net, vl, device)` is scored against the outer labels; `06e_ffnn_optuna_tune.py:401-405` is identical there. `refit_predictions.json` and the tuning figures rest on those vectors.
7. **MAINTAINABILITY (carried) — allele lists hand-synced across eight files** — `git grep -l hla_a0211 origin/hilarius` → the four cross-allele scripts, `config.py`, two R files, two run wrappers plus `results/tables/cross_allele_matrix.csv`; a tag added to some but not all silently shortens the matrix.
8. **BUG (carried) — three wrappers still fatal on bare `nvidia-smi`** — re-grepped this run, exactly `run_cnn_single_slurm.sh:25`, `run_cnn_flank_slurm.sh:26`, `run_cnn_2layer_slurm.sh:24`; every other wrapper uses `nvidia-smi || true`. One `|| true` per site.
9. **MAINTAINABILITY (carried) — the investigation README counts** — `src/investigation/README.md:5` still says "33 scripts (6 R, 27 Python)"; `git ls-tree` this run → **99 files / 88 `.py`**; "two 09s/two 10s" are three each and colliding numeric prefixes stand at 26 (including 55 and 56). Same stale claim at `README.md:327`.
10. **MAINTAINABILITY (carried) — provenance fix stops short of four files** — 10 stale `env_esmc/bin` lines remain in `15_padmode_significance.py:65-69`, `16_esmc300_vs_600.py:24`, `run_all_feature_importance.sh:5`, `runs/padmode_choice/README.md:109-118`. Question for the authors stands: run only where `env_esmc` exists, or re-point?
11. **STYLE (carried) — load-bearing notes that read contradictory or stale** — `run_xgb_6b_tuned_slurm.sh:25-28` "cpu nodes are 8-12 cores (node07 28, node12 32)" (the same file's `:41` hardcodes the 12-CPU ceiling while `run_dimselect_sweep.sh:75` / `run_encodings_sweep.sh:64` forward `--cpus-per-task` unchecked); `56_ffnn_fusion_delong.py:19-20` still says "Holm over the 8-arm family" while `ARM_ORDER` (`:70-71`) has 7; `32_fake_protein_netmhcpan_logo.py:30` still points Rscript at `runs/fake_protein_netmhcpan`.
12. **MAINTAINABILITY / RISK (carried) — receipt glob double-count and tracked derived dumps** — `run_train_a0101_slurm.sh:165-166` counts `a0101_*_outer*_inner*.pkl`, which also matches `*_artifacts.pkl` counted again at `:166`; `runs/fake_protein_netmhcpan_h6_xpad/` still tracks ~24.6 MB of derived scores (`.gitignore:188` covers only `runs/fake_protein_netmhcpan/`).

No new findings: the range added no code, so there is nothing new to flag for stdlib reinvention beyond items 1–2. Re-checked and clean: the DeLong block uses `numpy`/`scipy.stats.norm` correctly, the sign test uses stdlib `math.comb`, and no new dependency, config, or data path appeared.

## Potential Issues

1. **Round-2 outputs are uncommittable (data/process, carried)** — `.gitignore:165` (`runs/cnn_*/`, re-confirmed this run) and 0 tracked `runs/cnn_*` files: every round-2 sweep result stays cluster-local, so wrapper-comment AUCs cannot be audited from a clone. Authors' decision: force-add summary CSVs/TSVs or accept cluster-local evidence.
2. **Reproduction anchors unverifiable from git (data, carried)** — the four `DEFAULT_ORIG_GLOB` defaults and the pool/LR/kernel reference globs name directories with 0 tracked files.
3. **Cluster residue from mis-wired smoke jobs (process, carried)** — a previous range recorded smoke jobs writing junk into the 6B out-root; cleanup not visible from git. Check before trusting 6B campaign numbers.
4. **Campaign outputs outside git (data/process, carried)** — fusion campaign, XGB 6B tuned runs, refit dumps, and figure outputs remain cluster-local; the CPU-starvation fix evidence is the commit message and inline comment only.
5. **Default-variant flip changes bare invocations repo-wide (process, carried)** — `config.py:76` resolves `flank5_rmdup_updated_h6_pepcut1` by default; `run_cross_allele_grid.sh` documents that readers must pin `THESIS_VARIANT=flank5_rmdup`. Question for the authors: which other scripts/recipes/docs assume the old default?
6. **Partial 19×19 matrix can be misread as complete (data, carried)** — 132 of 361 cells empty (awk this run); `49:44-46` defers the rest to "any future full-19 grid run" — is that run planned?
7. **Six new allomorphs carry copied anchor sets (authors' question, carried)** — `08_aa_encoding.R:30-44`: `hla_a0202`–`hla_a0206` and `hla_a0211` repeat `hla_a0207`'s exact `p2`/`p9` anchors while `hla_a0301` differs. Sourced supertype assumption or placeholder?
8. **Refit-selection leakage (carried, see Code Review 6)** — `05e:410` / `06e:403` score the outer bucket with the state selected on it.
9. **Per-allele data not in git (data, carried)** — `.gitignore:20` (`data/processed/hla_*/`) keeps the a020* dirs and their H5s out; registration and grid cells are code-only from a clone's perspective.
10. **Two split files kept byte-identical by hand (data/process, carried)** — the manual `cp` at `docs/hla_a0101_run_recipe.md:173-175` pairs `df_all_with_folds_updated_h6_pepcut1.csv` with the canonical `df_all_with_folds.csv` that `config.py:108` reads.
11. **Search space can change underneath persisted studies (carried)** — `load_if_exists=True` at `05e:271` / `06e:261`; registry edits in `config.py:1214-1251` are the same hazard class.
12. **Split/vintage provenance (carried)** — no `variant`/`cv_mode` field in result JSONs or captions; sweeps can mix flat and nested runs.
13. **a0101 dataset not auditable from git (carried)** — `.gitignore:20` keeps `data/processed/hla_a0101/` out; folds and counts live only on the cluster.
14. **No overwrite escape hatch in `04_modelling.py` (carried)** — refuse-overwrite guard at `:1793` hard-exits if same-tag pickles exist; no `--force`/`--resume` for crash recovery.
15. **Embedding job IDs in docstrings are commit-asserted (observation, carried)** — `src/tools/esm/embed_peptides_esmc6b.py:8-15` cites jobs 36981/41706/63675/83833 as SLURM-accounting-verified; not checkable from the repository.
16. **Verification limits (process)** — fresh `git fetch origin hilarius` this run: tip `83fbdc2`, **0 new commits** vs the previous report; range 0 commits / 0 files; working tree clean (0 dirty files); local branch `hilarius` at `26ec48d` is **323** behind / 0 ahead (`git rev-list --left-right --count hilarius...origin/hilarius` → `0\t323`), verified ancestor, so all reads used `git show origin/hilarius:<path>`; numeric checks are `awk`/`git ls-tree`/`git grep` over `origin/hilarius` output; no pipeline script executed; GitHub data taken verbatim as supplied. `reports/overnight/` is gitignored (`.gitignore:135`), so this report exists only in the local working tree.

## GitHub

From the collected GitHub data (used verbatim, not re-run): no open PRs (`gh pr list` → []), no open issues (`gh issue list` → []), no workflow runs (`gh run list` → []); repository `TheHilarius/thesis2026` (`gh repo view` → `defaultBranchRef.name` = `hilarius`). From git (re-verified after a fresh fetch this run): `origin/hilarius` = **83fbdc2** — unchanged from the previous report's tip, 0 commits added; local branch `hilarius` at `26ec48d` is **323** behind, 0 ahead, clean tree, verified ancestor of the tip (no divergent local work). No CI is configured, so `git log --oneline` remains the whole index.

## Recommended Next Steps

Five items; all carried from the previous report — none resolved, because the range was empty (no new commits to close anything).

1. **Close the refit leakage before the new figures are quoted (Code Review 6, carried, top scientific finding)** — in `src/pipeline/python/05e_cnn_optuna_tune.py:410` and `06e_ffnn_optuna_tune.py:403`, score the outer bucket from the final-epoch state instead of the state selected on `vl`, re-run `--submit src/run/run_6b_refit_dump_slurm.sh`, regenerate the `55` figures; until then flag `refit_predictions.json` as selected-on-test.
2. **Guard `nvidia-smi` in the three remaining wrappers (Code Review 8, carried)** — `run_cnn_single_slurm.sh:25`, `run_cnn_flank_slurm.sh:26`, `run_cnn_2layer_slurm.sh:24`; one `|| true` per site, matching every other wrapper.
3. **Dedup batch (Code Review 1, 2, 9, carried)** — extract one `delong.py` (`56_ffnn_fusion_delong.py:60-62` is the in-repo template) and one `_champion_brackets(x_of=…)` shared by the 20/22/9 copies before the next sweep is written; update `src/investigation/README.md:5` (33 → 99 files, 88 Python; "two 09s/two 10s" → three; colliding prefixes 26) and `README.md:327`; also single-source the 8 allele-list files.
4. **Decide the round-2 evidence policy (Code Review 3, 4; Potential Issues 1, 2, carried)** — one line in `05a:306-311` to put `--dropout`/`--pool`/`--lr` into `run_tag` (or an explicit decision to keep the per-out-root convention), confirm or re-point the four `DEFAULT_ORIG_GLOB` defaults against `run_cnn_channel_slurm.sh:63`, and choose whether the sweep CSVs/TSVs get force-added past `.gitignore:165`.
5. **Finish the provenance/scheduling pass (Code Review 10, 11, 12, carried)** — re-point or annotate the four `env_esmc` files (10 lines); clarify the `8-12 cores (node07 28, node12 32)` comment and decide whether the `--arm` spec wrappers need a 12-CPU clamp; fix the `32:30` path to `runs/fake_protein_netmhcpan`; then the `56_ffnn_fusion_delong.py` 8-arm docstring decision and the `THESIS_VARIANT` bare-invocation sweep.

Resolved since the previous report: none — the range was empty. Still open despite earlier lists (re-verified this run): the `run_train_a0101_slurm.sh:165-166` receipt glob double-count, the h6 audit CSV regeneration, the `rewrite_h5_folds.py` decision (still gitignored at `.gitignore:187`, still absent from the tree), the orphaned `results/figures/cross_allele/cross_allele_heatmap_viridis.{png,pdf}` (both still tracked), and the deferred reverse-scoring note at `docs/hla_a0101_run_recipe.md:198-200`.

## Reviewed Through

83fbdc2
