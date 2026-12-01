# Thesis Overnight — 2026-12-01

## Summary

`origin/hilarius` moved for the first time in five reports: `b0d3908` → `14cee14`, three commits all dated 2026-11-30, so `## Changes` has content again. The range enables HLA-A\*01:01 **training** (dual-mode allele config, a class-weight ablation flag, a refuse-overwrite guard, two Slurm wrappers, two ESM input builders, a figure script and four new tracked figure/caption pairs), narrows the CNN/FFNN Optuna search space, and re-points the XGB significance script at a joint 9-parameter Optuna campaign while deleting the only tracked tuning figure. The seven-day window holds 13 commits (10 on 11-26, 3 on 11-30). Every open finding from the 2026-11-30 report was re-verified against the new tip and none was closed; this run adds 8 new findings on top of the 12 carried ones.

## Past 7 Days

Calendar window 2026-11-25..2026-12-01: 13 commits. Commits per day (count then date):

     10 2026-11-26
      3 2026-11-30

0 commits on 11-25, 11-27, 11-28, 11-29 and 12-01; most recent day with activity is 2026-11-30 (re-derived from `git log --format=%ad --date=short origin/hilarius | sort | uniq -c` plus a `--since/--until` count of 13 — both match the stated figures). Theme level only (file:line detail belongs under ## Changes):

- **Neural-net family and protocol switch (11-26)** — an FFNN family added beside the CNN family, stage files renamed, default CV switched to nested on a rewritten fold assignment, Optuna tuners/plotter/launchers for both neural nets, and a `--full-space` mode moving `learning_rate`/`n_estimators` inside the study.
- **Result and figure hygiene (11-26)** — the first tracked model-comparison result tables (4 models × 2 encodings), a tuned-vs-default DeLong figure, caption sidecars with stable dataset colors, a ggseqlogo clipping fix, and ignore rules for multi-GB artifacts.
- **Fake-protein logo tooling (11-26)** — netMHCpan fake-protein logo scripts with an sbatch wrapper.
- **HLA-A\*01:01 training enablement (11-30)** — the allele config becomes dual-mode (training folds + external scoring), a class-weight ablation flag and an overwrite guard land in the trainer, training/embedding Slurm wrappers plus staging-CSV and pad-FASTA builders are added, and a figure script produces four external-validation panels; the run recipe gains a "Stage D — TRAINING" section.
- **Optuna method and space changes (11-30)** — CNN/FFNN epochs and batch-size spaces are narrowed with anchors moved to batch size 256, and the XGB significance script is re-pointed at a joint 9-parameter campaign with a searched-ranges column in its params table.

## Changes

Only `b0d3908..origin/hilarius` (3 commits: `5b44562`, `9868328`, `14cee14`); nothing here was covered by earlier reports.

**HLA-A\*01:01 training enablement [`9868328`]**

- `src/pipeline/python/config.py:38-49`, `:88-99` — the external-allele split alias is removed: `SPLIT_DATA_PATH = _variant(_allele(DATA_DIR / "df_all_with_folds.csv"))` is now one expression for both alleles, and the comment block switches from "no CV folds" to dual-mode (training folds + external scoring via `RAW_DATA_PATH`); `:1369` validation print updated to match.
- `src/pipeline/python/04_modelling.py:1563-1571` — new `--class-weights {auto,none}` flag; `:1622-1637` the `none` branch pops `scale_pos_weight` / sets `class_weight=None` (no resampling in either mode); `:1767-1772` `a0101_` run-tag prefix so a0101 artifacts cannot collide with 0201 ones; `:1791-1807` refuse-overwrite guard on `{run_tag}_outer*_inner*.pkl`.
- `src/pipeline/python/14_predict_external.py:662-666`, `:681-683` — a0101 predictions/metrics filenames now carry a timestamp (no more silent clobbering); `:502-506` TODO marking the deliberately deferred reverse-scoring mode.
- `docs/hla_a0101_run_recipe.md:155-202` — new "Stage D — TRAINING on the a0101 allele": folds build, canonical-copy `cp`, three `--submit` invocations (xgb+blosum50, rf+handcrafted, class-weights-none ablation), embedding pre-requisites, DEFERRED reverse scoring.
- `src/run/run_train_a0101_slurm.sh` (new, 187 lines) — pre-flight split/feature checks (`:74-116`), `mkdir -p` **before** `sbatch` (`:122`, explicitly citing the overnight finding), worker receipt with artifact counts (`:162-186`).
- `src/run/run_esmc300m_a0101_slurm.sh` (new, 148 lines) — L40S-pinned ESM-C 300M pad-token job with row-count, FASTA and post-hoc H5 verification receipts.
- `src/tools/esm/build_context_csv.py` (new, 188 lines) and `src/tools/esm/build_pad_token_fasta.py` (new, 85 lines) — staging 29-mer CSV and allele-specific pad FASTA, both refusing to overwrite (`build_context_csv.py:72`, `build_pad_token_fasta.py:52`).
- `src/investigation/49_a0101_external_plots.py` (new, 300 lines) plus its index entry at `src/investigation/README.md:198-204`; the four figures and captions are committed under `results/figures/external_a0101/`.

**CNN/FFNN Optuna search space [`5b44562`]**

- `src/pipeline/python/05e_cnn_optuna_tune.py:40-47` (docstring rationale), `:141` `epochs` `{10,15,20,30}` (was `{20,30,40,60}`), `:146` `batch_size` `{64,128,256}` (was `{32,64}`), `:156-167` both seeded anchors moved to `batch_size: 256`.
- `src/pipeline/python/06e_ffnn_optuna_tune.py:34-44`, `:133`, `:139`, `:148-157` — the same four changes for FFNN.

**Joint 9-parameter XGB Optuna method [`14cee14`]**

- `src/investigation/48_xgb_optuna_delong.py:5-11` — docstring now states the thesis method (TPE, 100 trials, lr and n inside the space); `:68-81` `RUNS`/`BEST_PARAMS` re-pointed to `runs/xgb_optuna_validation_full[_hc]/…_20261130_1847*.json` and `best_params_full.json`; `:95-106` new `RANGES` dict; `:243-252` params table gains a "searched range" column (widths loop `:268` → `range(6)`); `:201-206` caption rewritten around the joint search; `:279-282` default out-dir → `runs/xgb_tuning_joint`.
- Deletion from tracking: `runs/xgb_tuning_final/plots/tuning_delong_comparison.png` and `runs/xgb_tuning_final/plots/caption.txt`.

## Experiments / Results

Repository-supported results only; nothing was re-executed this run (`command -v Rscript` → none; script execution blocked in unattended mode).

- **New tracked results — A\*02:01 → A\*01:01 transfer** (`results/figures/external_a0101/`, 4 PNGs + 4 caption files): ensemble AUROC **0.612** on n=4,634 (3,364 presented / 1,270 non-presented), per-model AUROC **0.597 ± 0.011** (min 0.577, max 0.620 across the 30 nested-CV inner models), AUPRC **0.806** against a prevalence baseline of **0.726**, at t=0.5 accuracy **0.62** / MCC **0.13** / specificity **0.47**, Youden-optimal threshold **0.718** (MCC **0.15**). The generating script hard-checks its recomputed ensemble AUROC against the input JSON before plotting (`49_a0101_external_plots.py:147-149`).
- **Observation vs interpretation** — the numbers above are the measured values recorded in the tracked captions; the same captions and figure titles additionally carry interpretive claims ("per-model transfer is uniformly weak, not fold-specific", "apparent precision is mostly class balance", "No threshold separates the classes"). Flagged for the authors rather than adjudicated here.
- **A tuning figure is no longer tracked anywhere** — after `14cee14` deleted `runs/xgb_tuning_final/plots/*`, `git ls-tree -r origin/hilarius | grep -i tuning` returns nothing. The new inputs (`runs/xgb_optuna_validation_full[_hc]/…20261130_*.json`, `best_params_full.json`) and the new outputs (`runs/xgb_tuning_joint/`) all sit under `.gitignore:148` (`runs/xgb_*`), so `48_` cannot run from a clean clone and its figure is absent from the repository.
- **The new external-validation figures are not regenerable from a clean clone either** — `49_`'s inputs under `data/processed/hla_a0101/predictions/` match `.gitignore:20` (`data/processed/hla_*/`); only the PNGs and captions are committed.
- Unchanged and still tracked: `runs/modelcompare_29mer_46617/` (2 result TSVs + 3 plots).

## Code Review — Shortcomings & Issues

New findings first — redundancy / over-engineering / reinvention of installed features at the top — then carried findings re-verified against `14cee14`. Severity legend: bug | risk | maintainability | style. Cites are `[commit]`.

**New in this range**

1. **`49_` hand-rolls the metric stack scikit-learn already ships (maintainability — top redundancy)** — `49_a0101_external_plots.py:64-115` implements `roc_curve`, Mann-Whitney `auc_roc`, `pr_curve` and `auc_pr` in ~50 lines of numpy while `scikit-learn==1.9.0` is pinned in both environment files (`requirements_esmc_working.txt:70`, `requirements_esmif_working.txt:88`) and used throughout the pipeline. `49:114` computes AUPRC with `np.trapz` (deprecated in numpy ≥ 2.0) via trapezoidal integration, which is not `average_precision_score`, so this script can report a different AUPRC than sklearn-based scripts for identical predictions. Lazy fix: four sklearn calls — or one `# ponytail:` comment naming the ceiling if the no-sklearn constraint is deliberate. [9868328]
2. **The search ranges are now a second hand-typed copy (maintainability)** — `48_xgb_optuna_delong.py:95-106` re-types what `46_xgb_optuna_tune.py:152-166` defines (`max_depth 3-10`, `reg_lambda 1e-3-100`, `lr 0.01-0.3`, `n_estimators 200-5000`); they agree today and nothing enforces it, yet this is thesis-facing table text. The same commit hardcodes four `20261130` JSON paths at `48:68-77` that exist only on the cluster. [14cee14]
3. **BUG — the a0101 training receipt double-counts pickles** — `run_train_a0101_slurm.sh:165` globs `a0101_*_outer*_inner*.pkl`, which also matches the `…_artifacts.pkl` written at `04_modelling.py:2171`, so `:170` prints e.g. 60 next to its own "(expect 30: 6 outer x 5 inner)" while `N_ARTI` (`:166`) counts the same 30 again. The failure tests are `-eq 0` only, so no job fails — but the receipt's stated invariant is wrong. One `! -name '*_artifacts.pkl'` fixes it. [9868328]
4. **BUG — fourth instance of the sbatch output-directory defect, in a brand-new file** — `run_esmc300m_a0101_slurm.sh:7` declares `--output=logs/embeddings/…%j.out` while the only `mkdir -p logs/embeddings` is at `:52`, inside the job body, and the documented usage at `:36` is a bare `sbatch`; `git ls-tree -r origin/hilarius logs/` shows 29 tracked files and nothing under `logs/embeddings/`, so on a fresh checkout slurmd cannot open the output file and the job dies at launch. The sibling `run_train_a0101_slurm.sh:122` got this right in the same commit (mkdir before `sbatch`, citing the overnight finding). [9868328]
5. **BUG (low) — missing inputs crash `49_` with `AttributeError` instead of its own FATAL message** — `49:47-52` `newest()` returns `None` on an empty glob, then `49:128` / `:130` call `METRICS.exists()` / `PREDS.exists()`. [9868328]
6. **STYLE — a guard that guards nothing** — `run_train_a0101_slurm.sh:134` `: "${CWEIGHTS:-auto}"` sits between two `:?` assertions but uses `:-`, so it can never fail; the later `set -u` expansion at `:157` is what would actually catch an unset variable. `:?` or delete. [9868328]
7. **MAINTAINABILITY — comments left stale by the dual-mode switch** — `03_prepare_embeddings.py:727-733` still says the a0101 allele "has no CV folds" and explains the dummy-fold path it no longer takes by default; `config.py:697` still says `SPLIT_DATA_PATH` "stays the 01_datasplit write target", but with `--group-by context` `01` writes the marked name (`01_datasplit.py:942-953`). [9868328]
8. **MAINTAINABILITY — the flank convention is now implemented in at least four places** — `src/pipeline/r/functions.R` and `05_protein_features.R`, `src/pipeline/python/reduce_29mer_to_19mer.py`, and the new `src/tools/esm/build_context_csv.py:9-17` (the exact inverse of `reduce_29mer_to_19mer`, restating the padding rules in its own docstring). Each copy can drift from the others; the new one at least validates hard (`build_context_csv.py:16-23`). [9868328]

**Carried, re-verified at `14cee14` (line numbers updated)**

9. **FFNN family is a near-verbatim copy of the CNN family (maintainability — largest standing cost)** — `05a_cnn_modelling.py` 496 lines vs `06a_ffnn_modelling.py` 501 (`git diff --numstat` → 83+/78−); `05e` vs `06e` → 90+/98−; every fix lands twice, while `05d_plotting.py` (shared by both modelling scripts) and `05f_cnn_optuna_plot.py` (shared via `--model`) already demonstrate the lazier pattern. [66c2de5, b0d3908]
10. **`open_study` race-retry body copied three times (maintainability)** — `46_xgb_optuna_tune.py:171`, `05e_cnn_optuna_tune.py:263`, `06e_ffnn_optuna_tune.py:253`.
11. **`39_ffnn_width_performance.py` re-inlines the DeLong/Holm/stats stack (maintainability)** — `39:45-47` says the code is "copied verbatim from `18_` … its import chain is broken upstream"; `git grep -l 'def holm_adjust'` → 10 files; `48:54-63` shows the `importlib` alternative that deletes ~150 lines.
12. **`--study-db study_smoke.db` points at a file the NN tuners never create (maintainability)** — claims at `05f_cnn_optuna_plot.py:42`, `06e_ffnn_optuna_tune.py:21`, `run_cnn_optuna_slurm.sh:63`, `run_ffnn_optuna_slurm.sh:62`; both tuners hardcode `study.db` (`05e:266`, `06e:256`); the XGB side is correct (`46:216` really writes `study_smoke{sfx}.db`).
13. **Four sweep scripts still document the protocol the range inverted (maintainability)** — flat-CV notes at `35:30`/`:542`, `36:30`/`:545`, `37:35`/`:691`, `38:35`/`:724` (plus `39:573`) against `05a_cnn_modelling.py:235` default `--cv-mode nested`.
14. **BUG — `--refit` selects the checkpoint on the outer-test bucket it then scores** — `05e:375-390` (`va_idx = folds == outer` → `train_fixed_budget`, which keeps the highest-AUC epoch on that bucket → `roc_auc_score(y_ou, …)` on the same bucket); identical at `06e:367-382`. So `nested_summary.json`'s "honest nested estimate" and every `winner_stability.csv` row are max-over-epochs scores on the test bucket. [b0d3908]
15. **BUG — three pre-existing sbatch output-directory instances** — `run_netmhcpan_fake_slurm.sh:23` (`--output=runs/fake_protein_netmhcpan/slurm/…`) with its only `mkdir` at `:33` inside the job, and the a0101 pair submitted bare at `docs/hla_a0101_run_recipe.md:56` and `:93`. See finding 4 for the fourth instance.
16. **RISK — array size and batch count are two independent numbers** — `run_netmhcpan_fake_slurm.sh:19` hardcodes `--array=0-153%20` while batch count is `ceil(N/500)` from `--generate N`.
17. **RISK — split/vintage is not recorded in the artifacts** — `git grep -c variant` on `05a`/`06a` → 0 hits, while `39:324-325` pools `runs/ffnn_width_*/` under a hardcoded `flank5-rmdup-19mer flat (L*D)` label; the same gap now applies to the new a0101 artifacts.
18. **RISK — `optuna` is in no requirements file and unpinned** — `git grep -i optuna -- requirements_esmc_working.txt requirements_esmif_working.txt` → empty; launchers fall back to unpinned installs.
19. **MAINTAINABILITY — docs drifted** — `src/investigation/README.md:5` still says "33 scripts (6 R, 27 Python)" while `git ls-tree` counts **69 `.py` + 9 `.R` = 78** (the new `49_` entry at `:198-204` was added without touching the count); `src/README.md` still has no `05e`/`05f`/`06e` (`git grep` → none).
20. **STYLE — path typo and asymmetric ignore rules** — `32_fake_protein_netmhcpan_logo.py:30` still sends the logo step to `runs/fake_peptide_netmhcpan` while the script writes `runs/fake_protein_netmhcpan` (`:61`) — the file is untouched in this range, so the earlier finding stands; `.gitignore:165` `runs/cnn_*/` has no `runs/ffnn_*` counterpart; `46_xgb_optuna_tune.py:296-298` still folds a legitimate `std == 0.0` to `None` via `… and float(...) or None`.

**Passed the ladder (still true)** — `config.py:99` collapses two allele-specific expressions into one; `48:54-63` imports the proven stats instead of copying them; `run_train_a0101_slurm.sh:122` mkdirs before `sbatch`; `49:147-149` hard-checks its recomputed AUROC against the source JSON; both new ESM builders refuse to overwrite (`build_context_csv.py:72`, `build_pad_token_fasta.py:52`).

**Not reproduced (carried)** — the fetch-resume finding stays withdrawn: `src/fetch/fetch_structures.sh:66` and `:100-109` read the shared legacy pool.

## Potential Issues

1. **Two split files must be kept byte-identical by hand (data/process, authors' question)** — `03_prepare_embeddings` reads the canonical `df_all_with_folds.csv` (`config.py:99`) while `04_modelling` reads the marked `_updated_h6_pepcut1.csv` (`04:1824` → `config.py:700-701`), so the recipe's manual `cp` (`docs/hla_a0101_run_recipe.md:170-175`) is load-bearing; the submit wrapper only warns on mismatch (`run_train_a0101_slurm.sh:96-100`), it does not fail. Should `03` read `DEFAULT_SPLIT_PATH` too, removing the sync step?
2. **The search space changed underneath studies that persist (observation + authors' question)** — `5b44562` narrows `epochs`/`batch_size`, but `open_study` reopens the arm's `study.db` with `load_if_exists=True` (`05e:266`, `06e:256`), so any resumed study mixes old-space trials (batch 32/64, epochs up to 60) with new-space ones, and any NN Optuna number produced before 2026-11-30 is on a different space than one produced after. Fresh study per space, or accept the mixture?
3. **Nothing the repository can show for the XGB tuning campaign (data) — now worse than carried** — the only tracked tuning figure was deleted in this range, and `.gitignore:148` (`runs/xgb_*`) makes `runs/xgb_tuning_joint/` plus `48_`'s four input JSONs and `best_params_full.json` uncommittable without `-f`; the joint-search figure cannot be regenerated from a clean clone.
4. **Split/vintage provenance (carried, authors' decision)** — findings 13 and 17 interact: the 35–38 sweeps and the FFNN width curve can mix flat/old-fold and nested/new-fold runs, and neither the result JSONs nor the captions carry the fold assignment. A `variant`/`cv_mode` field per result dict plus one sentence per caption settles it — and the same field is now needed for the a0101 artifacts.
5. **The a0101 dataset itself is not auditable from git (data)** — `data/processed/hla_a0101/` matches `.gitignore:20`, so the folds file, the 3,364/1,270 label counts and the raw H5s exist only on the cluster; the tracked captions are the repository's only record of those numbers. Provenance is not asserted here — only that it cannot be checked from the repository.
6. **The new overwrite guard has no escape hatch (observation)** — `04_modelling.py:1791-1807` hard-exits if any `{run_tag}_outer*_inner*.pkl` exists, so an interrupted same-tag resubmission can only proceed after the run is moved by hand; there is no `--force`/`--resume`. Intentional per the recipe, worth confirming it is not needed for crash recovery.
7. **Verification limits (process)** — local branch `hilarius` sits at `26ec48d`, **249** behind `origin/hilarius`, with an empty `git status --porcelain`, so every cite above comes from `git show` / `git grep` / `git ls-tree` against the tip; `command -v Rscript` → none; script execution blocked in unattended mode. `reports/overnight/` is gitignored (`.gitignore:115`, "published only to the `reports` branch"), so this report exists only in the local working tree.

## GitHub

From the collected GitHub data (used verbatim, not re-run): no open PRs (`gh pr list` → []), no open issues (`gh issue list` → []), no workflow runs (`gh run list` → []); repository `TheHilarius/thesis2026`, default branch `hilarius`. From git: `origin/hilarius` = **14cee14**, i.e. **3 commits ahead of the previous report's anchor** (`git log --oneline b0d3908..origin/hilarius` → `5b44562`, `9868328`, `14cee14`, all dated 2026-11-30). Local branch `hilarius` at `26ec48d` is **249** behind, 0 ahead, with a clean working tree (an ancestor of the tip, no divergent local work). No CI is configured, so `git log --oneline` remains the whole index.

## Recommended Next Steps

Carried from the 2026-11-30 report, updated with this range, prioritized, maximum five:

1. **Close the refit leakage (finding 14)** — in `05e_cnn_optuna_tune.py:375-390` and `06e_ffnn_optuna_tune.py:367-382`, score the outer bucket from the final-epoch state instead of the state selected on it (one flag in `train_fixed_budget`), then re-run `--refit` before trusting `nested_summary.json`.
2. **Make every sbatch job submittable on a fresh checkout (findings 4, 15, 16)** — `mkdir -p logs/embeddings` before `sbatch src/run/run_esmc300m_a0101_slurm.sh` (or move the existing `:52` mkdir into a submit wrapper), the three carried `mkdir -p` lines for the fake-protein and a0101 pair submits, and derive `--array=0-$((n_batches-1))` from `--generate N` instead of hardcoding `0-153`.
3. **Dedup / guard batch (findings 1, 2, 10, 11, 12, 18)** — swap `49_`'s hand-rolled ROC/PR/AUC for sklearn (or annotate the deliberate ceiling); drop `48_`'s `RANGES` copy in favour of importing `46_`'s space; one shared `open_study` helper for `46`/`05e`/`06e`; load `18_encodings_sweep_delong` from `39_` the way `48:54-63` does; either write NN smoke trials to `study_smoke.db` or delete the three claims; pin `optuna` (+ `sqlalchemy`) and drop the `|| pip install optuna` fallbacks.
4. **Split/vintage + split-file sync (findings 7, 13, 17; Potential Issues 1, 4)** — add `variant` + `cv_mode` to the `05a`/`06a` result dicts and assert a single variant in `39_`'s loader; correct the flat-CV notes at `35:30`, `36:30`, `37:35`, `38:35` and their in-code twins; decide whether `03` should read `DEFAULT_SPLIT_PATH` (removing the manual `cp`); refresh the stale comments at `03:727-733` and `config.py:697`; exclude `_artifacts.pkl` from the receipt glob at `run_train_a0101_slurm.sh:165`.
5. **Results traceability + standing doc/style batch (findings 3, 6, 19, 20; Potential Issue 3)** — restore or `-f`-commit a tuning figure under a tracked path (or track `runs/xgb_tuning_joint/` outputs); `src/investigation/README.md:5` → "78 scripts (9 R, 68 Python)"; index `05e`/`05f`/`06e` in `src/README.md`; fix `32:30`'s `fake_peptide` → `fake_protein`; fix `46:296-298`'s falsy-zero `or None`; pick one ignore policy for `runs/cnn_*/` vs `runs/ffnn_*`; `:?` at `run_train_a0101_slurm.sh:134`; the one-sided CLES rule at `04_evaluate_netmhcpan_sensitivity.R:849` with the 53.1% anchor provenance; `source "$NSP3_CONDA_SH" || exit 1` at `run_netsurfp3.sh:26`.

Resolved since previous reports and still closed: the fetch resume reads the shared legacy pool (`fetch_structures.sh:66`, `:100-109`); `runs/modelcompare_29mer_46617/` tracks results and plots; the two optuna launchers `mkdir -p` their log dirs before `sbatch`; `src/README.md` no longer lists `01b_datasplit_protein_level.py`; the stage rename is documented with no stale references. Newly fixed by this range: `14_predict_external.py` a0101 outputs are timestamped (no clobbering), `04_modelling.py` refuses to overwrite same-tag pickles, `run_train_a0101_slurm.sh` mkdirs before `sbatch`, and `config.py` collapses the a0101 split alias into one expression. Still open despite being on the list: the `32:30` path typo (file untouched in this range).

## Reviewed Through

14cee14
