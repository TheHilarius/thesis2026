# Thesis Overnight — 2026-12-09

## Summary

No new commits since the previous report: `f94d091..origin/hilarius` is empty after a fresh `git fetch origin hilarius` (remote-tracking-ref update only), so `origin/hilarius` is still `f94d091` and the daily range holds 0 changes. The working tree is clean and the local branch `hilarius` at `26ec48d` remains 286 behind, 0 ahead, an ancestor of the tip. With nothing new to review, this run re-verified the previous report's top carried findings at the tip: three wrappers still call bare `nvidia-smi` under `set -euo pipefail`, the handcrafted-helping CSV still has a five-field row under a four-field header, and the cross-allele/A02 tables are still untracked. The ~49 MB of committed derived score dumps are unchanged (append-only history).

## Past 7 Days

Calendar window 2026-12-03..2026-12-09: 37 commits. Commits per day (count then date):
      4 2026-12-03
      8 2026-12-04
     25 2026-12-07
0 commits on 12-05, 12-06, 12-08 and 12-09; most recent day with activity is 2026-12-07 (re-derived this run: `git log --format=%ad --date=short --since=2026-12-03 --until=2026-12-10 origin/hilarius | sort | uniq -c` → the three lines above, total 37). Theme level only (file:line detail belongs under ## Changes):

- **Allele switch generalized to 13 HLA tags across R and Python (12-03, 12-04)** — tag-derived path/label helpers, a generic netMHCpan sbatch wrapper, a 13-tag config allowlist, external scoring for every non-0201 tag with a never-self-score guard, a reverse 0201 mode, and the `49_cross_allele_matrix.py` collector.
- **Optuna campaign reliability and figure/fold-audit corrections (12-04)** — reopen-and-retry around `study.optimize` for NFS sqlite hiccups, refit jobs pinned to `--array=0`, an `05f` crash fix; fold-audit plot reworked to all 6 buckets, a restored audit CSV, restyled 29mer compare plots with tracked captions.
- **Cross-allele thesis figures plus an A02 significance panel (12-07)** — the 13×13 heatmap + A02-supertype bar panel script, a paired-DeLong script feeding the panel's brackets, and the tracked handcrafted-helping figure on h6.
- **Four new sweep campaigns with their analysis scripts (12-07)** — FFNN depth/lr/dropout and CNN 2-layer kernel/channel 2D grids: new pipeline flags (`--dropout`, per-layer `C1xC2` channels), four new sbatch wrappers, and pooled-AUC + DeLong analysis scripts.
- **ESM-C 6B campaign machinery (12-07)** — embedding-arm `--pca-mode dimselect|flat_raw` with fold-nested screening, the `DEFAULT_DIMSELECT_N[esmc6b] = 1437` pin, a new 6B NN baseline runner, and a dimselect-budget DeLong script.
- **Fake-protein binder investigation re-run on the thesis split (12-07)** — `--model-arm` / `--xpad` logo modes, a new methods-funnel plot, and h6 / h6_xpad logo outputs with captions committed.

## Changes

**The range `f94d091..origin/hilarius` is empty — 0 commits.** Verified this run after `git fetch origin hilarius`: `git log --oneline f94d091..origin/hilarius` → no output; `git rev-parse --short origin/hilarius` → `f94d091`. The previous report already covers every commit through that tip, so there is nothing to add here.

## Experiments / Results

No new repository-supported results this range (0 commits; no script executed — `command -v Rscript` → none, checks are `git show`/`git grep`/shell only). Standing results, unchanged at `f94d091`:

- Handcrafted layer on h6: BLOSUM50 AUC 0.768816 ± 0.006517 vs 0.770352 ± 0.004892, paired DeLong delta +0.001522, p = 0.1323 (n = 45,278, 6 folds) — `runs/r19_rmdup/plots/handcrafted_helping_h6.csv` (re-read this run; row count and values unchanged).
- Fake-protein binder funnel: 77,000 fake proteins → 51,128,669 9-mers → 1,190,513 binders (2.33 %) → 1,000,000 scored windows with top/bottom decile cuts P ≥ 0.705 / P ≤ 0.056 — `runs/fake_protein_netmhcpan_h6_xpad/funnel_methods.csv`.
- 6B dimselect pin: N = 1437 → 0.7188 ± 0.0042 vs full-width raw 0.7180 ± 0.0049 at 27,303 features (`config.py:143-152` comment; underlying campaign dir still gitignored).
- Unchanged standing results: 29mer model compare (XGBoost 0.763 vs RF 0.714 vs LR 0.704/0.705, DeLong Holm p_adj ≤ 7.8e-194), a0101 external validation (ensemble AUROC 0.612, AUPRC 0.806), h1 fold audit (30 `ok`), h6+pepcut1 fold audit (29 `ok`, 1 OUTLIER). `results/tables/` still contains neither `cross_allele_matrix.*` nor `a02_delong.csv` (re-checked this run: `git ls-tree origin/hilarius results/tables/ | grep -E 'cross_allele|a02_delong'` → empty).

## Code Review — Shortcomings & Issues

No new findings: the reviewed range contains no commits, so no new diff exists to review. All findings below are carried from earlier reports and were **re-verified against `origin/hilarius` this run** (severity: bug | risk | maintainability | style).

1. **BUG/RISK (re-verified) — three wrappers still fatal on bare `nvidia-smi`** — `src/run/run_cnn_single_slurm.sh:25`, `src/run/run_cnn_flank_slurm.sh:26`, `src/run/run_cnn_2layer_slurm.sh:24` call bare `nvidia-smi` under `set -euo pipefail` (confirmed by `git grep -n 'nvidia-smi' origin/hilarius -- src/run/` this run). The guard added by `1c46bb6`/`32d3404` covers only four other wrappers. Why it matters: the documented failure (NVML driver/library mismatch, exit 18) still kills these jobs before training starts. Fix the class once in every wrapper, not per file.
2. **RISK (re-verified, immutable) — ~49 MB of derived score dumps in history** — `9217ef3`/`97e3bbf` committed `scores.csv.gz` ×2 (≈18.34 MB each), `top10.csv`/`bottom10.csv` (≈3 MB each) under `runs/fake_protein_netmhcpan_h6{,_xpad}/`, exactly the four types `.gitignore:92-96` already ignores for the sibling logo runs. Why it matters: history is append-only; the lazy fix is four glob lines mirroring `:93-96` so no *next* dump lands.
3. **MAINTAINABILITY (re-verified, top redundancy) — DeLong/Holm logic duplicated across 13–15 scripts** — `def holm_adjust` in 13 files, `def delong_structure` in 15 (counts at `f94d091`), while three scripts in the same range prove the reuse path (`50_dimselect_budget_delong.py:50-53`, `50_handcrafted_helping_h6.py:50-55`, `52_dimselect_canon_bars.py:50-53` `importlib`-load `18_encodings_sweep_delong.py`). Why it matters: a correction to the test must land in 15 places; one `delong.py` module plus the existing import pattern is the whole fix. Over-engineering by copy-paste — the stdlib-of-this-repo already exists.
4. **BUG (minor, re-verified) — handcrafted-helping CSV row/header field mismatch** — `runs/r19_rmdup/plots/handcrafted_helping_h6.csv` header `arm,auc_mean,auc_std,json` (4 fields) vs last row `delong_hc_minus_blosum,,,0.001522,0.1323` (5 fields), written by `50_handcrafted_helping_h6.py:145` (both re-read this run). Why it matters: `pandas.read_csv` rejects it, so the delta/p can only be read by hand.
5. **RISK (re-verified) — headline cross-allele figures have no repository record** — `results/tables/cross_allele_matrix.*` and `a02_delong.csv` absent, `results/figures/cross_allele/` untracked (checked this run), so `51_cross_allele_heatmap.R:32-33` cannot render from a clone; the script's guards stop it explicitly rather than mis-rendering.
6. **MAINTAINABILITY (re-verified) — registry/wrapper clone pattern and script-number collisions persist** — nine `cnn_2layer_k19_k*` blocks generatable in a 4-line loop (`05c_cnn_models.py:112-147`), three near-identical FFNN sweep wrappers (headers admit the cloning), nine now-superseded `k17_k*` entries retained (`:76-111`); `src/investigation/` holds **88** scripts (recounted this run) while `src/investigation/README.md:5` still claims 33, with colliding `50_*`/`51_*`/`52_*` numbers.
7. **RISK (re-verified) — `run_6b_nn_baseline_slurm.sh` requires a script the repo does not ship** — `:9-14`/`:59` make `rewrite_h5_folds.py` a prerequisite, but it is gitignored (`.gitignore:185-187`) and absent from the tree; the 6B fold-H5 cannot be produced from a clean clone.

## Potential Issues

Carried; none changed this run (0 commits).

1. **Cluster residue from mis-wired smoke jobs (process)** — `93abf65` records smoke job 343601 crashing on a stale study and 343602 writing "junk into the 6B out-root"; whether the junk outputs/study entries were cleaned is not visible from git. Check before trusting 6B campaign numbers.
2. **Cross-allele matrix, A02 table, new figures, 6B campaign outside git (data/process)** — `49_cross_allele_matrix.py` I/O, `results/tables/a02_delong.csv`, `results/figures/cross_allele/*`, `runs/dimselect_flank5_6b_rmdup_h6/` (`.gitignore:189`, source of the N = 1437 pin) exist only on the cluster.
3. **Anchor-residue provenance (observation, carried)** — `08_aa_encoding.R:25-51` uses 11 anchor sets labelled "standard supertype motifs" with no source in the repo, driving the script's sanity checks. Cited reference or working assumption? Authors' call.
4. **Reverse-mode naming/recipe contradiction (authors' decision, carried)** — `docs/hla_a0101_run_recipe.md:152` and `:198-201` vs `14_predict_external.py:522-544`; `--dataset a0101` means opposite things depending on `THESIS_ALLELE`.
5. **Two split files kept byte-identical by hand (data/process, carried)** — `df_all_with_folds.csv` (`config.py:99`) vs the `_updated_h6_pepcut1.csv` (`config.py:700-701`); the recipe's manual `cp` is load-bearing.
6. **Search space can change underneath persisted studies (carried)** — `load_if_exists=True` in `05e:263`/`06e:256`; this range's added sweep dimensions (dropout, `C1xC2`, lr) are the same hazard class.
7. **XGB tuning and 6B campaign outputs uncommittable (carried)** — `.gitignore:148` and the 6B dir rules keep them cluster-local without `-f`.
8. **Split/vintage provenance (carried)** — no `variant`/`cv_mode` field in result JSONs or captions; sweeps can mix flat/old-fold and nested/new-fold runs.
9. **a0101 dataset not auditable from git (carried)** — `data/processed/hla_a0101/` matches `.gitignore:20`; folds and counts exist only on the cluster.
10. **New-allele scope (carried, authors' question)** — Python reaches all 13 tags, but per-allele data/H5s/predictions are gitignored.
11. **No overwrite escape hatch in `04_modelling.py:1791-1807` (carried)** — hard-exits if same-tag pickles exist; no `--force`/`--resume` for crash recovery.
12. **Verification limits (process)** — fresh `git fetch origin hilarius` this run (remote-tracking-ref update only, no history rewritten): tip `f94d091`, range 0 commits; working tree clean (0 dirty files); local branch 286 behind, 0 ahead, verified ancestor, so all checks used `git show origin/hilarius:<path>`; `command -v Rscript` → none; no script execution in unattended mode. `reports/overnight/` is gitignored (`.gitignore:114-115`), so this report exists only in the local working tree.

## GitHub

From the collected GitHub data (used verbatim, not re-run): no open PRs (`gh pr list` → []), no open issues (`gh issue list` → []), no workflow runs (`gh run list` → []); repository `TheHilarius/thesis2026` (`gh repo view` → `defaultBranchRef.name` = `hilarius`). From git (re-verified after a fresh fetch): `origin/hilarius` = **f94d091**, unchanged since the previous report; local branch `hilarius` at `26ec48d` is **286** behind, 0 ahead, clean tree, verified ancestor of the tip (no divergent local work). No CI is configured, so `git log --oneline` remains the whole index.

## Recommended Next Steps

Five items; all of the previous report's five carried, none resolved (0 commits touched no files), priorities unchanged:

1. **Stop the derived-score bloat before the next results commit (Code Review 2)** — add four `.gitignore` lines mirroring `:93-96` for `runs/fake_protein_netmhcpan_h6*/` (`scores.csv.gz`, `train_scores.csv.gz`, `top10.csv`, `bottom10.csv`). Do not rewrite history; just stop the next one.
2. **Close the refit leakage (carried, top finding of earlier reports)** — in `src/pipeline/python/05e_cnn_optuna_tune.py:406` and `06e_ffnn_optuna_tune.py:399`, score the outer bucket from the final-epoch state instead of the state selected on it, then re-run `--refit` before trusting `nested_summary.json`.
3. **Guard `nvidia-smi` in the three remaining wrappers (Code Review 1)** — `run_cnn_single_slurm.sh:25`, `run_cnn_flank_slurm.sh:26`, `run_cnn_2layer_slurm.sh:24`; grep `src/run/` for bare `nvidia-smi` and fix the whole class rather than the four files already done.
4. **Dedup batch (Code Review 3, 6)** — one `delong.py` module replacing the 13 `holm_adjust` / 15 `delong_structure` copies (the `d18` `importlib` pattern is the template); generate the `05c` k19 registry entries with a loop and drop or document the k17 family; single-source the 13-tag list across its copies; update `src/investigation/README.md:5` (33 → 88 scripts).
5. **Reproducibility/docs batch (Code Review 5, 7 + carried Potential Issues 4, 5)** — commit `results/tables/cross_allele_matrix.csv` and `a02_delong.csv` plus `results/figures/cross_allele/`, or say in `src/investigation/README.md` where they live; decide whether `rewrite_h5_folds.py` ships or `run_6b_nn_baseline_slurm.sh:9-14` should state a cluster-only prerequisite; fix `docs/hla_a0101_run_recipe.md:152` and `:198-201`; re-run `02` on the h6 split so `fold_audit_context_h6_pepcut1.csv` matches the h1 pair; derive `--array` from `--generate N` and `mkdir -p logs/netmhcpan` before submit.

Resolved in earlier ranges and still closed: the fetch resume reads the shared legacy pool; `runs/modelcompare_29mer_46617/` tracks results, plots and captions; the two optuna launchers `mkdir -p` their log dirs before `sbatch`; `src/README.md` no longer lists `01b_datasplit_protein_level.py`; `14_predict_external.py` a0101 outputs are timestamped; `04_modelling.py` refuses to overwrite same-tag pickles; the `05f` `FrozenTrial.study_name()` crash and the 6× duplicate refit jobs; the optuna smoke `--features` omission (`93abf65`); the fatal `nvidia-smi` baseline in the four sweep wrappers (`1c46bb6`/`32d3404`). Still open despite being on the list: the `32:30` path typo (`fake_protein` vs `fake_peptide`), the old train wrapper's receipt double-count (`run_train_a0101_slurm.sh:165`), the h6 audit CSV regeneration, and the missing sbatch output dirs for the netMHCpan wrappers. Newly closed this run: nothing (0 commits).

## Reviewed Through

f94d091
