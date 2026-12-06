# Thesis Overnight — 2026-12-06

## Summary

No new commits: `origin/hilarius` is still **39033e4**, identical to the previous report's tip (re-confirmed this run with a fresh `git fetch origin hilarius`, which changed nothing — the reviewed range `39033e4..origin/hilarius` has 0 commits). This is the second consecutive day without activity (2026-12-05 and 2026-12-06 both empty; last active day 2026-12-04). No code changed, so no carried finding could be resolved and no new finding arose; the report below re-anchors the standing findings, results, and next steps to the unchanged tip.

## Past 7 Days

Calendar window 2026-11-30..2026-12-06: 15 commits. Commits per day (count then date):

      3 2026-11-30
      4 2026-12-03
      8 2026-12-04

0 commits on 12-01, 12-02, 12-05 and 12-06; most recent day with activity is 2026-12-04 (re-derived this run: `git log --format=%ad --date=short --since=2026-11-30 --until=2026-12-07 origin/hilarius | sort | uniq -c` → the three lines above, total 15). Theme level only (file:line detail belongs under ## Changes):

- **HLA-A\*01:01 enablement + Optuna space changes + joint 9-parameter campaign (11-30, 3 commits)** — dual-mode allele config, class-weight ablation, training/embedding Slurm wrappers and staging builders, narrowed CNN/FFNN search spaces, joint-search final figure/DeLong/params table.
- **Allele switch generalized to 13 HLA tags on the R side + generic netMHCpan wrapper + sequence-logo CLI (12-03, `fb44b53`, `44aa61d`, `8d86513`, `468bdfc`)** — tag-derived path/label helpers, full-tag IEDB loader, generic per-allele netMHCpan sbatch wrapper, `12_sequence_logos.R` CLI args, tracked `a0101_*` logos, one `.gitignore` line.
- **Allele generalization carried into the Python pipeline (12-04, `07b3053`, `a8e5872`, `438b527`, `39033e4`)** — config allowlist at 13 tags, 04 run-tag prefix for any non-0201 tag, derived 06/08 R output dirs, 11-entry anchor map, generic training wrapper; external scoring extended to every non-0201 tag with a never-self-score guard, then reverse 0201-dataset mode, then the `49_cross_allele_matrix.py` collector with a def-only default policy.
- **Optuna campaign reliability (12-04, `8f500e5`)** — reopen-and-retry around `study.optimize` for NFS sqlite hiccups, refit jobs pinned to `--array=0`, `05f` `FrozenTrial.study_name()` crash fixed.
- **Figures and fold-audit correction (12-04, `37d33b1`, `88e69f0`, `656de9a`)** — fold-audit plot reworked to all 6 buckets with held-out observed-only, overwritten h1 audit CSV restored (0 OUTLIER), 29mer model-compare plots restyled with tracked captions.

## Changes

None. The reviewed range `39033e4..origin/hilarius` contains **0 commits** (`git log --oneline` → empty; `git rev-list --count` → 0), verified after a fresh fetch of the remote branch. Everything already covered by previous reports (up to and including the 2026-12-05 report, range `44aa61d..39033e4`) is unchanged at this tip.

## Experiments / Results

No new results — nothing was committed and nothing was re-executed this run (`command -v Rscript` → none; no script execution in unattended mode; checks are `git show`/`git grep`/shell only). Standing repository-supported results, unchanged at `39033e4`:

- **Corrected h1 fold audit** — `results/tables/fold_audit_cluster.csv`: 30 CV cells all `ok`, **0 OUTLIER**; held-out row populated (rows 7769, pos 46.30 %, dup_frac 0.0432, n_clusters 7194, mean_cl_size 1.0332, largest_share 0.1416 %). `src/investigation/README.md:80` records that the re-run reproduces the 2026-11-05 audit exactly and that the 2026-11-06 overwrite had produced 4 spurious OUTLIERs — repository text.
- **h6+pepcut1 fold audit** — `results/tables/fold_audit_context_h6_pepcut1.csv`: 29 `ok`, **1 OUTLIER** — fold 0 `largest_share` observed 2.0405 vs null [0.1213, 2.0384] (observation only). Its held-out `mean_cl_size`/`largest_share` cells remain empty (CSV predates the held-out-stats fix — Code Review carried item 5).
- **29mer model comparison captions** — `roc_blosum50_caption.txt`: XGBoost AUC 0.763 vs RF 0.714 vs LR 0.704/0.705, DeLong Holm `p_adj <= 7.8e-194`; `roc_sparse_caption.txt`: 0.741 vs 0.722 vs 0.705/0.705, `p_adj <= 1.5e-145`; bars caption: XGBoost+BLOSUM50 (0.763) taken forward, n = 46,617.
- **a0101 external validation (carried)** — ensemble AUROC 0.612, per-model 0.597 ± 0.011, AUPRC 0.806 vs 0.726 baseline, n = 4,634; untouched by this range (there is no this range).
- **Cross-allele matrix** — still no numbers available from the repository: inputs and outputs of `49_cross_allele_matrix.py` are gitignored/untracked (Potential Issues 2).

## Code Review — Shortcomings & Issues

**New findings: none** — an empty commit range can introduce none. All findings below were verified against `39033e4` in the previous report; since the tip is byte-identical (same SHA, clean working tree), they all stand as written. Redundancy/over-engineering first (severity legend: bug | risk | maintainability | style).

**Top carried findings (unchanged, compressed)**

1. **MAINTAINABILITY (top redundancy) — wrapper copy-drift: the generic train wrapper duplicates the a0101 wrapper line-for-line, and the recipe still submits the old one** — `src/run/run_train_allele_slurm.sh` (199 lines) vs `run_train_a0101_slurm.sh` (187) differ only in job name/paths/tag `case`; the new wrapper is referenced only by itself while `docs/hla_a0101_run_recipe.md:180-182` runs the old one, which still double-counts receipt artifacts (`run_train_a0101_slurm.sh:165`; fixed only in the new wrapper at `:176`). Same class as the netMHCpan wrapper pair (recipe `:56` also submits the old one). Lazy fix: delete the a0101 wrapper, repoint the recipe. [07b3053]
2. **MAINTAINABILITY — the 13-tag list is hand-synced in seven places, "keep in sync" names one** — `functions.R:1651`, `config.py:54-58`, `08_aa_encoding.R:25-51`, `run_train_allele_slurm.sh:53-57`, `run_netmhcpan_allele_slurm.sh:44-46`, `14_predict_external.py:95-99`, `49_cross_allele_matrix.py:44-50`; no agreement check; the strip-`hla_` slice is re-implemented four times (`04_modelling.py:1773`, `14_predict_external.py:536`, `49:50`, `49:187`). [07b3053, a8e5872, 438b527, 39033e4]
3. **MAINTAINABILITY (dead weight) — `49_` dedups twice and carries a tautological comprehension** — `49_cross_allele_matrix.py:107-110` keeps newest inline, `:111` re-runs identical logic via `newest_by_cell`; `"cells"` at `:197` filters with `if d in cells[m]` while iterating `cells[m]`. [438b527, 39033e4]
4. **RISK — matrix diagonal has no newest-file selection while the off-diagonal does** — `49:121-131` `add()` overwrites on every glob hit, so glob order decides the diagonal if more than one `cv_results_*.json` exists per campaign; ceiling: one file per campaign today. [438b527]
5. **RISK — tracked h6 audit pair predates the held-out-stats fix, so the two report pairs disagree** — `fold_audit_context_h6_pepcut1.csv` still has empty held-out cells while the h1 CSV is populated; `src/investigation/README.md:93` now describes only h6. [37d33b1, 88e69f0]
6. **MAINTAINABILITY — run recipe wrong about two behaviours changed in the last range; `docs/` untouched** — `docs/hla_a0101_run_recipe.md:152` (refusal claim) and `:198-201` ("DEFERRED: reverse external scoring") contradicted by `14:522-544`. [438b527]
7. **STYLE/risk — `--dataset a0101` no longer names the dataset** — with reverse mode the flag means opposite things depending on `THESIS_ALLELE` (`14:522-544`, `:721`, `:745`). [438b527]
8. **RISK/MAINTAINABILITY — NFS retry is a verbatim copy with its guard outside the `try`** — `05e:330-349` / `06e:321-340` identical bodies; `n_before = len(study.trials)` (`05e:335`, `06e:327`) runs before the handler, so the flaky-storage read can still kill the job pre-retry. [8f500e5]

**Longer carried list (still open at `39033e4`, full detail in the 2026-12-05 report)** — redundancy: hand-rolled ROC/PR/AUC stack where pinned `scikit-learn==1.9.0` ships one (`49_a0101_external_plots.py:64-114`, AUPRC via `np.trapz`), re-typed Optuna search ranges (`48:95-106` vs `46:152-166`), `open_study` race-retry copied three times, `holm_adjust` defined in 10 files, FFNN/CNN family near-verbatim mirrors, flank convention in ≥4 places, three duplicated wrapper pairs. Bugs: receipt double-count in the old wrapper (`run_train_a0101_slurm.sh:165`), log dir created only inside the job (`run_esmc300m_a0101_slurm.sh:7`), `newest()` returns `None` → `AttributeError` (`49_a0101_external_plots.py:47-52`), **`--refit` selects the checkpoint on the outer-test bucket it then scores** (`05e:406`, `06e:399` via `train_fixed_budget` `05e:169-197`), missing sbatch output dirs (netMHCpan wrappers/recipe; `git ls-tree -r origin/hilarius logs/ | grep -c netmhcpan` → 0). Risks/style: hardcoded `--array=0-153%20` vs `--generate N`, split/vintage not recorded in result artifacts, `optuna` in no requirements file, stale comments (`03_prepare_embeddings.py:727-733`, `config.py:697`), `--study-db study_smoke.db` claims vs hardcoded `study.db`, inverted flat-CV protocol documented in four sweep scripts, docs script-count drift (`src/investigation/README.md:5` "33 scripts" vs 79 at the tip), `.gitignore:165` `runs/cnn_*/` with no `ffnn` counterpart, `32_fake_protein_netmhcpan_logo.py:30` path typo, falsy-zero `or None` (`46_xgb_optuna_tune.py:296-298`), `.gitignore` IEDB rule matching only a tracked file, `12_sequence_logos.R:18` "no overwrites" vs five unconditional `ggsave`.

**Not reproduced (carried)** — the fetch-resume finding stays withdrawn: `src/fetch/fetch_structures.sh:66` and `:100-109` read the shared legacy pool.

## Potential Issues

1. **Anchor-residue provenance is a question for the authors (observation)** — `08_aa_encoding.R:25-51` adds 11 p2/p9 anchor sets labelled "standard supertype motifs" with no source in the repository; they drive the script's sanity checks (`:53-57`). Cited reference or working assumption?
2. **The cross-allele matrix cannot be reproduced or checked from a clean clone (data/process)** — inputs are gitignored/untracked and `results/tables/cross_allele_matrix.{csv,json}` were never committed; the grid the last-ranged headline feature produces has no repository record.
3. **Reverse-mode naming and recipe (authors' decision)** — findings 6 and 7: rename `--dataset a0101` or document the env-dependent meaning, and update `docs/hla_a0101_run_recipe.md:152`, `:198-201`.
4. **Two split files must be kept byte-identical by hand (data/process, carried)** — `03_prepare_embeddings` reads `df_all_with_folds.csv` (`config.py:99`), `04_modelling` reads the `_updated_h6_pepcut1.csv` (`04:1824` → `config.py:700-701`); the recipe's manual `cp` (`docs/hla_a0101_run_recipe.md:170-175`) is load-bearing and the old wrapper only warns on mismatch. Should `03` read `DEFAULT_SPLIT_PATH`?
5. **Search space changed underneath studies that persist (carried)** — `open_study` reopens `study.db` with `load_if_exists=True` (`05e:263`, `06e:256`), so a resumed study mixes old-space and new-space trials after `5b44562`.
6. **Nothing the repository can show for the XGB tuning campaign (carried)** — `.gitignore:148` keeps `runs/xgb_tuning_joint/` and `48_`'s inputs uncommittable without `-f`.
7. **Split/vintage provenance (carried)** — no `variant`/`cv_mode` field in result JSONs or captions; sweeps and the FFNN width curve can mix flat/old-fold and nested/new-fold runs.
8. **The a0101 dataset itself is not auditable from git (carried)** — `data/processed/hla_a0101/` matches `.gitignore:20`; folds, the 3,364/1,270 counts and the raw H5s exist only on the cluster.
9. **New-allele scope is a question for the authors (carried)** — the Python side reaches all 13 tags, but every allele's data, H5s and predictions remain gitignored; whether the new-allele path is intended end-to-end cannot be seen from the repository.
10. **The a0101 overwrite guard has no escape hatch (carried)** — `04_modelling.py:1791-1807` hard-exits if same-tag pickles exist; no `--force`/`--resume` for crash recovery.
11. **Verification limits (process)** — this run found 0 commits in `39033e4..origin/hilarius` after `git fetch origin hilarius` (a remote-tracking-ref update only: no history rewritten, no working-tree change, `git status` clean); local branch `hilarius` sits at `26ec48d`, **261** behind, 0 ahead, verified ancestor of the tip; `command -v Rscript` → none; no script execution in unattended mode. `reports/overnight/` is gitignored (`.gitignore:114-115`, "published only to the `reports` branch"), so this report exists only in the local working tree.

## GitHub

From the collected GitHub data (used verbatim, not re-run): no open PRs (`gh pr list` → []), no open issues (`gh issue list` → []), no workflow runs (`gh run list` → []); repository `TheHilarius/thesis2026` (`gh repo view` → `defaultBranchRef.name` = `hilarius`). From git (re-verified after a fresh fetch): `origin/hilarius` = **39033e4**, **0 commits** ahead of the previous anchor `39033e4` — the branch has not moved since the 2026-12-05 report. Local branch `hilarius` at `26ec48d` is **261** behind, 0 ahead, clean working tree, verified ancestor of the tip (no divergent local work). No CI is configured, so `git log --oneline` remains the whole index.

## Recommended Next Steps

Carried from the previous report unchanged (no commits to resolve or half-fix anything; same five, same order):

1. **Close the refit leakage (carried finding 11)** — in `05e_cnn_optuna_tune.py:406` and `06e_ffnn_optuna_tune.py:399`, score the outer bucket from the final-epoch state instead of the state selected on it (`train_fixed_budget` keeps best-val), then re-run `--refit` before trusting `nested_summary.json`.
2. **Make every sbatch job submittable on a fresh checkout (carried 9, 12)** — one `mkdir -p logs/netmhcpan` before submit covers both netMHCpan wrappers (recipe `:56`/`:93`); same for `logs/embeddings` (`run_esmc300m_a0101_slurm.sh:7`); derive `--array` from `--generate N` (carried 14).
3. **Wrapper + tag-list dedup (findings 1, 2)** — delete `run_train_a0101_slurm.sh` and repoint `docs/hla_a0101_run_recipe.md:180-182` to `ALLELE_TAG=hla_a0101 bash src/run/run_train_allele_slurm.sh --submit`; same for the netMHCpan pair (recipe `:56`); single-source the 13-tag list across the seven copies (and the four `ALLELE[4:]` slices) with a cheap agreement check.
4. **Consistency/docs batch (findings 5, 6, 7; carried 20)** — re-run `02` on the h6 split with the fixed held-out stats so `fold_audit_context_h6_pepcut1.csv` matches the h1 pair; fix `docs/hla_a0101_run_recipe.md:152` and `:198-201`; `src/investigation/README.md:5` → "79 scripts (9 R, 70 Python)"; decide rename-vs-document for `--dataset a0101`.
5. **`49_` cleanup + dependency pinning (findings 3, 4; carried 16)** — drop the dead `newest_by_cell` re-pass and the tautological comprehension, add newest-selection (or a single-file assumption comment) for the diagonal; pin `optuna` in a requirements file and drop the `|| pip install` fallbacks.

Resolved in earlier ranges and still closed: the fetch resume reads the shared legacy pool; `runs/modelcompare_29mer_46617/` tracks results, plots and captions; the two optuna launchers `mkdir -p` their log dirs before `sbatch`; `src/README.md` no longer lists `01b_datasplit_protein_level.py`; `14_predict_external.py` a0101 outputs are timestamped; `04_modelling.py` refuses to overwrite same-tag pickles; the `05f` `FrozenTrial.study_name()` crash and the 6× duplicate refit jobs. Resolved **this run**: none (0 commits). Still open despite being on the list: the `32:30` path typo (`fake_protein` vs `fake_proptide`), the old wrapper's receipt double-count, the h6 audit CSV regeneration.

## Reviewed Through

39033e4
