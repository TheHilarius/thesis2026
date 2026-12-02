# Thesis Overnight — 2026-12-02

## Summary

`origin/hilarius` did not move: the reviewed range `14cee14..origin/hilarius` contains **0 commits**, and the tip was verified live (`git ls-remote origin refs/heads/hilarius` → `14cee1453e…`) as identical to the previous report's anchor. `## Changes` is therefore empty and every finding, result and next step is carried forward unchanged; this run adds no new code-review findings and closes none. The seven-day window still holds the same 13 commits (10 on 11-26, 3 on 11-30), with no activity on 12-01 or 12-02. A fresh batch of spot-checks against the tip re-confirms the top findings (hand-rolled metrics in the external-plot script, the stale script count, the sbatch output-directory defect, the receipt double-count).

## Past 7 Days

Calendar window 2026-11-26..2026-12-02: 13 commits. Commits per day (count then date):

     10 2026-11-26
      3 2026-11-30

0 commits on 11-27, 11-28, 11-29, 12-01 and 12-02; most recent day with activity is 2026-11-30 (re-derived from `git log --format=%ad --date=short --since=2026-11-26 --until=2026-12-03 origin/hilarius | sort | uniq -c` → 13 total, matching the stated figures). Theme level only (file:line detail belongs under ## Changes):

- **Neural-net family and protocol switch (11-26)** — an FFNN family added beside the CNN family, stage files renamed, default CV switched to nested on a rewritten fold assignment, Optuna tuners/plotter/launchers for both neural nets, and a `--full-space` mode moving `learning_rate`/`n_estimators` inside the study.
- **Result and figure hygiene (11-26)** — the first tracked model-comparison result tables (4 models × 2 encodings), a tuned-vs-default DeLong figure, caption sidecars with stable dataset colors, a ggseqlogo clipping fix, and ignore rules for multi-GB artifacts.
- **Fake-protein logo tooling (11-26)** — netMHCpan fake-protein logo scripts with an sbatch wrapper.
- **HLA-A\*01:01 training enablement (11-30)** — the allele config becomes dual-mode (training folds + external scoring), a class-weight ablation flag and an overwrite guard land in the trainer, training/embedding Slurm wrappers plus staging-CSV and pad-FASTA builders are added, a figure script produces four external-validation panels, and the run recipe gains a "Stage D — TRAINING" section.
- **Optuna method and space changes (11-30)** — CNN/FFNN epochs and batch-size spaces narrowed with anchors moved to batch size 256, and the XGB significance script re-pointed at a joint 9-parameter campaign with a searched-ranges column in its params table (the only tracked tuning figure deleted).

## Changes

**Zero changes: the reviewed range `14cee14..origin/hilarius` is empty** (`git log --oneline 14cee14..origin/hilarius | wc -l` → 0; `git ls-remote` confirms the remote tip is still `14cee14`). Nothing new to report and nothing to repeat — all changes covered by the 2026-12-01 report (`b0d3908..14cee14`) stand as written there, byte-identical at this tip.

## Experiments / Results

No new repository-supported results this run (no new commits; nothing was re-executed — script execution blocked in unattended mode, `command -v Rscript` → none). Existing tracked results re-verified as present at the tip:

- **A\*02:01 → A\*01:01 transfer** — `results/figures/external_a0101/` still tracks 8 files (4 PNGs + 4 captions) with the measured values recorded there: ensemble AUROC **0.612** on n=4,634 (3,364 presented / 1,270 non-presented), per-model AUROC **0.597 ± 0.011** (min 0.577, max 0.620 across 30 nested-CV inner models), AUPRC **0.806** vs prevalence baseline **0.726**, t=0.5 accuracy **0.62** / MCC **0.13** / specificity **0.47**, Youden-optimal threshold **0.718** (MCC **0.15**). The captions additionally carry interpretive claims ("uniformly weak, not fold-specific", "apparent precision is mostly class balance", "No threshold separates the classes") — flagged for the authors, not adjudicated here.
- **Still untracked / not regenerable from a clean clone** (re-confirmed this run): `git ls-tree -r origin/hilarius runs/ | grep -i tuning` → 0 hits (the tuning figure deleted in `14cee14` remains gone), while `.gitignore:20` (`data/processed/hla_*/`) and `.gitignore:148` (`runs/xgb_*`) keep the external-prediction inputs and the joint-campaign inputs/outputs out of the repository. `runs/modelcompare_29mer_46617/` (2 result TSVs + 3 plots) remains the other tracked result set.

## Code Review — Shortcomings & Issues

No new findings — the range has no commits, so nothing new can have introduced anything. All 20 findings from the 2026-12-01 report are carried against the identical tip; line numbers below were spot-checked with fresh `git show origin/hilarius:<path>` calls this run (redundancy findings first; severity legend: bug | risk | maintainability | style; cites are `[commit]`).

**Redundancy / over-engineering / reinvention of installed features (top priority)**

1. **`49_` hand-rolls the metric stack scikit-learn already ships (maintainability — top redundancy)** — `src/investigation/49_a0101_external_plots.py:64-115` implements `roc_curve` (`:64`), Mann-Whitney `auc_roc` (`:79`), `pr_curve` and `auc_pr` (`:112`) in numpy while `scikit-learn==1.9.0` is pinned (`requirements_esmc_working.txt:70`, `requirements_esmif_working.txt:88`); `:114` computes AUPRC via `np.trapz` (deprecated in numpy ≥ 2.0), not `average_precision_score`, so this script can report a different AUPRC than sklearn-based scripts for identical predictions. Re-confirmed at tip this run. Lazy fix: four sklearn calls, or one `# ponytail:` comment naming the ceiling if no-sklearn is deliberate. [9868328]
2. **The search ranges are a second hand-typed copy (maintainability)** — `48_xgb_optuna_delong.py:95-106` re-types what `46_xgb_optuna_tune.py:152-166` defines; they agree today and nothing enforces it, yet it is thesis-facing table text. The same commit hardcodes four `20261130` JSON paths at `48:68-77` that exist only on the cluster. [14cee14]
3. **`open_study` race-retry body copied three times (maintainability)** — `46_xgb_optuna_tune.py:171`, `05e_cnn_optuna_tune.py:263`, `06e_ffnn_optuna_tune.py:253`.
4. **`39_ffnn_width_performance.py` re-inlines the DeLong/Holm/stats stack (maintainability)** — `39:45-47` says the code is "copied verbatim from `18_` … its import chain is broken upstream"; `git grep -c 'def holm_adjust'` → **10** files (re-confirmed at tip); `48:54-63` shows the `importlib` alternative that deletes ~150 lines.
5. **FFNN family is a near-verbatim copy of the CNN family (maintainability — largest standing cost)** — `05a_cnn_modelling.py` 496 lines vs `06a_ffnn_modelling.py` 501 (`git diff --numstat` → 83+/78−); `05e` vs `06e` → 90+/98−; every fix lands twice, while `05d_plotting.py` (shared by both) and `05f_cnn_optuna_plot.py` (shared via `--model`) already demonstrate the lazier pattern. [66c2de5, b0d3908]
6. **The flank convention is implemented in at least four places** — `src/pipeline/r/functions.R`, `05_protein_features.R`, `src/pipeline/python/reduce_29mer_to_19mer.py`, and `src/tools/esm/build_context_csv.py:9-17` (exact inverse of `reduce_29mer_to_19mer`, restating the padding rules in its own docstring); each copy can drift. [9868328]

**Bugs**

7. **BUG — the a0101 training receipt double-counts pickles** — `run_train_a0101_slurm.sh` receipt globs `a0101_*_outer*_inner*.pkl` (re-confirmed at tip: the `N_PKLS` line also matches the `…_artifacts.pkl` written at `04_modelling.py:2171`), so "Model pickles (expect 30)" prints 60 while `N_ARTI` counts the same 30 again; failure tests are `-eq 0` only, so no job fails, but the stated invariant is wrong. One `! -name '*_artifacts.pkl'` fixes it. [9868328]
8. **BUG — fourth instance of the sbatch output-directory defect, in a brand-new file** — `run_esmc300m_a0101_slurm.sh:7` declares `--output=logs/embeddings/…%j.out` while the only `mkdir -p logs/embeddings` is inside the job body (re-confirmed at tip: `#SBATCH --output` at line 7, `mkdir -p logs/embeddings` at line 52) and the documented usage is a bare `sbatch`; no `logs/embeddings/` is tracked, so on a fresh checkout slurmd cannot open the output file and the job dies at launch. The sibling `run_train_a0101_slurm.sh:122` got this right in the same commit. [9868328]
9. **BUG (low) — missing inputs crash `49_` with `AttributeError` instead of its own FATAL message** — `49:47-52` `newest()` returns `None` on an empty glob (re-confirmed at tip), then `main()` calls `METRICS.exists()` / `PREDS.exists()`. [9868328]
10. **BUG — `--refit` selects the checkpoint on the outer-test bucket it then scores** — `05e_cnn_optuna_tune.py:375-390` (`va_idx = folds == outer` → `train_fixed_budget`, which keeps the highest-AUC epoch on that bucket → scores that same bucket); identical at `06e_ffnn_optuna_tune.py:367-382`. So `nested_summary.json`'s "honest nested estimate" and every `winner_stability.csv` row are max-over-epochs scores on the test bucket. [b0d3908]
11. **BUG — three pre-existing sbatch output-directory instances** — `run_netmhcpan_fake_slurm.sh:23` (`--output=runs/fake_protein_netmhcpan/slurm/…`) with its only `mkdir` inside the job at `:33`, and the a0101 pair submitted bare at `docs/hla_a0101_run_recipe.md:56` and `:93`. See finding 8 for the fourth instance.
12. **STYLE — a guard that guards nothing** — `run_train_a0101_slurm.sh:134` `: "${CWEIGHTS:-auto}"` sits between two `:?` assertions but uses `:-`, so it can never fail (re-confirmed at tip). `:?` or delete. [9868328]

**Risks / maintainability / style (carried)**

13. **RISK — array size and batch count are two independent numbers** — `run_netmhcpan_fake_slurm.sh:19` hardcodes `--array=0-153%20` while batch count is `ceil(N/500)` from `--generate N`.
14. **RISK — split/vintage is not recorded in the artifacts** — `git grep -c variant` on `05a`/`06a` → 0 hits, while `39:324-325` pools `runs/ffnn_width_*/` under a hardcoded `flank5-rmdup-19mer flat (L*D)` label; the same gap applies to the a0101 artifacts.
15. **RISK — `optuna` is in no requirements file and unpinned** — `git grep -i optuna -- requirements_esmc_working.txt requirements_esmif_working.txt` → empty; launchers fall back to unpinned installs.
16. **MAINTAINABILITY — comments left stale by the dual-mode switch** — `03_prepare_embeddings.py:727-733` still says the a0101 allele "has no CV folds"; `config.py:697` still says `SPLIT_DATA_PATH` "stays the 01_datasplit write target" while `--group-by context` makes `01` write the marked name (`01_datasplit.py:942-953`). [9868328]
17. **MAINTAINABILITY — `--study-db study_smoke.db` points at a file the NN tuners never create** — claims at `05f_cnn_optuna_plot.py:42`, `06e_ffnn_optuna_tune.py:21`, `run_cnn_optuna_slurm.sh:63`, `run_ffnn_optuna_slurm.sh:62`; both tuners hardcode `study.db` (`05e:266`, `06e:256`); the XGB side is correct (`46:216`).
18. **MAINTAINABILITY — four sweep scripts still document the protocol the range inverted** — flat-CV notes at `35:30`/`:542`, `36:30`/`:545`, `37:35`/`:691`, `38:35`/`:724` (plus `39:573`) against `05a_cnn_modelling.py:235` default `--cv-mode nested`.
19. **MAINTAINABILITY — docs drifted** — `src/investigation/README.md:5` still says "33 scripts (6 R, 27 Python)" (re-confirmed at tip) while `git ls-tree` counts **69 `.py` + 9 `.R` = 78**; `src/README.md` still has no `05e`/`05f`/`06e` (`git grep` → none).
20. **STYLE — path typo and asymmetric ignore rules** — `32_fake_protein_netmhcpan_logo.py:30` still sends the logo step to `runs/fake_peptide_netmhcpan` while the script writes `runs/fake_protein_netmhcpan` (`:61`); `.gitignore:165` `runs/cnn_*/` has no `runs/ffnn_*` counterpart; `46_xgb_optuna_tune.py:296-298` folds a legitimate `std == 0.0` to `None` via `… and float(...) or None`.

**Passed the ladder (still true)** — `config.py:99` collapses two allele-specific expressions into one; `48:54-63` imports the proven stats instead of copying them; `run_train_a0101_slurm.sh:122` mkdirs before `sbatch`; `49:147-149` hard-checks its recomputed AUROC against the source JSON (re-confirmed at tip); both ESM builders refuse to overwrite (`build_context_csv.py:72`, `build_pad_token_fasta.py:52`).

**Not reproduced (carried)** — the fetch-resume finding stays withdrawn: `src/fetch/fetch_structures.sh:66` and `:100-109` read the shared legacy pool.

## Potential Issues

1. **Two split files must be kept byte-identical by hand (data/process, authors' question)** — `03_prepare_embeddings` reads the canonical `df_all_with_folds.csv` (`config.py:99`) while `04_modelling` reads the marked `_updated_h6_pepcut1.csv` (`04:1824` → `config.py:700-701`), so the recipe's manual `cp` (`docs/hla_a0101_run_recipe.md:170-175`) is load-bearing; the submit wrapper only warns on mismatch (`run_train_a0101_slurm.sh:96-100`), it does not fail. Should `03` read `DEFAULT_SPLIT_PATH` too, removing the sync step?
2. **The search space changed underneath studies that persist (observation + authors' question)** — `5b44562` narrows `epochs`/`batch_size`, but `open_study` reopens the arm's `study.db` with `load_if_exists=True` (`05e:266`, `06e:256`), so any resumed study mixes old-space trials (batch 32/64, epochs up to 60) with new-space ones. Fresh study per space, or accept the mixture?
3. **Nothing the repository can show for the XGB tuning campaign (data)** — the only tracked tuning figure was deleted in `14cee14` (re-confirmed: 0 `tuning` paths under tracked `runs/`), and `.gitignore:148` (`runs/xgb_*`) makes `runs/xgb_tuning_joint/` plus `48_`'s four input JSONs and `best_params_full.json` uncommittable without `-f`; the joint-search figure cannot be regenerated from a clean clone.
4. **Split/vintage provenance (carried, authors' decision)** — findings 14 and 18 interact: the 35–38 sweeps and the FFNN width curve can mix flat/old-fold and nested/new-fold runs, and neither the result JSONs nor the captions carry the fold assignment. A `variant`/`cv_mode` field per result dict plus one sentence per caption settles it — and the same field is needed for the a0101 artifacts.
5. **The a0101 dataset itself is not auditable from git (data)** — `data/processed/hla_a0101/` matches `.gitignore:20` (re-confirmed at tip), so the folds file, the 3,364/1,270 label counts and the raw H5s exist only on the cluster; the tracked captions are the repository's only record of those numbers. Provenance is not asserted here — only that it cannot be checked from the repository.
6. **The a0101 overwrite guard has no escape hatch (observation)** — `04_modelling.py:1791-1807` hard-exits if any `{run_tag}_outer*_inner*.pkl` exists, so an interrupted same-tag resubmission can only proceed after the run is moved by hand; there is no `--force`/`--resume`. Intentional per the recipe, worth confirming it is not needed for crash recovery.
7. **Verification limits (process)** — no commits were reviewed this run (range empty, tip verified live via `git ls-remote`); local branch `hilarius` sits at `26ec48d`, **249** behind `origin/hilarius`, with an empty `git status --porcelain`, so every cite above comes from `git show` / `git grep` / `git ls-tree` against the tip; `command -v Rscript` → none; script execution blocked in unattended mode. `reports/overnight/` is gitignored (`.gitignore:115`, "published only to the `reports` branch"), so this report exists only in the local working tree.

## GitHub

From the collected GitHub data (used verbatim, not re-run): no open PRs (`gh pr list` → []), no open issues (`gh issue list` → []), no workflow runs (`gh run list` → []); repository `TheHilarius/thesis2026`, default branch `hilarius`. From git: `origin/hilarius` = **14cee14**, unchanged from the previous report's anchor (`git log --oneline 14cee14..origin/hilarius` → 0 commits; `git ls-remote origin refs/heads/hilarius` → `14cee1453e1270b30c30dc3b7133f41983d0bb40`, so the local ref is not stale). Local branch `hilarius` at `26ec48d` is **249** behind, 0 ahead, with a clean working tree (an ancestor of the tip, no divergent local work). No CI is configured, so `git log --oneline` remains the whole index.

## Recommended Next Steps

Carried from the 2026-12-01 report (nothing resolved this run — no commits), prioritized, maximum five:

1. **Close the refit leakage (finding 10)** — in `05e_cnn_optuna_tune.py:375-390` and `06e_ffnn_optuna_tune.py:367-382`, score the outer bucket from the final-epoch state instead of the state selected on it (one flag in `train_fixed_budget`), then re-run `--refit` before trusting `nested_summary.json`.
2. **Make every sbatch job submittable on a fresh checkout (findings 8, 11, 13)** — `mkdir -p logs/embeddings` before `sbatch src/run/run_esmc300m_a0101_slurm.sh` (or move the existing line-52 mkdir into a submit wrapper), the three carried `mkdir -p` lines for the fake-protein and a0101 pair submits, and derive `--array=0-$((n_batches-1))` from `--generate N` instead of hardcoding `0-153`.
3. **Dedup / guard batch (findings 1, 2, 3, 4, 17, 15)** — swap `49_`'s hand-rolled ROC/PR/AUC for sklearn (or annotate the deliberate ceiling); drop `48_`'s `RANGES` copy in favour of importing `46_`'s space; one shared `open_study` helper for `46`/`05e`/`06e`; load `18_encodings_sweep_delong` from `39_` the way `48:54-63` does; either write NN smoke trials to `study_smoke.db` or delete the three claims; pin `optuna` (+ `sqlalchemy`) and drop the `|| pip install optuna` fallbacks.
4. **Split/vintage + split-file sync (findings 14, 16, 18; Potential Issues 1, 4)** — add `variant` + `cv_mode` to the `05a`/`06a` result dicts and assert a single variant in `39_`'s loader; correct the flat-CV notes at `35:30`, `36:30`, `37:35`, `38:35` and their in-code twins; decide whether `03` should read `DEFAULT_SPLIT_PATH` (removing the manual `cp`); refresh the stale comments at `03:727-733` and `config.py:697`; exclude `_artifacts.pkl` from the receipt glob (finding 7).
5. **Results traceability + standing doc/style batch (findings 7, 12, 19, 20; Potential Issue 3)** — restore or `-f`-commit a tuning figure under a tracked path (or track `runs/xgb_tuning_joint/` outputs); `src/investigation/README.md:5` → "78 scripts (9 R, 69 Python)"; index `05e`/`05f`/`06e` in `src/README.md`; fix `32:30`'s `fake_peptide` → `fake_protein`; fix `46:296-298`'s falsy-zero `or None`; pick one ignore policy for `runs/cnn_*/` vs `runs/ffnn_*`; `:?` at `run_train_a0101_slurm.sh:134`; the one-sided CLES rule at `04_evaluate_netmhcpan_sensitivity.R:849` with the 53.1% anchor provenance; `source "$NSP3_CONDA_SH" || exit 1` at `run_netsurfp3.sh:26`.

Resolved since previous reports and still closed: the fetch resume reads the shared legacy pool (`fetch_structures.sh:66`, `:100-109`); `runs/modelcompare_29mer_46617/` tracks results and plots; the two optuna launchers `mkdir -p` their log dirs before `sbatch`; `src/README.md` no longer lists `01b_datasplit_protein_level.py`; the stage rename is documented with no stale references; `14_predict_external.py` a0101 outputs are timestamped; `04_modelling.py` refuses to overwrite same-tag pickles; `run_train_a0101_slurm.sh` mkdirs before `sbatch`; `config.py` collapses the a0101 split alias into one expression. Still open despite being on the list: the `32:30` path typo (file untouched).

## Reviewed Through

14cee14
