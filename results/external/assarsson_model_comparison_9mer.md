# Assarsson external validation — 9-mer campaign

Generated: 2027-01-01 20:04 — locked-model external scoring, 6 models + 2 NetMHCpan baselines, no retraining, fixed 0.5 threshold.


**Scored set**: pep_length == 9 only — 73 rows (47 immunogenic / 26 negative). The 31 10-mers are PARKED by the locked campaign policy: they are kept untouched in all base tables (data/processed/df_assarsson.csv and the per-component encodings) and are NOT scored in this pass; a later pass may extend the fixed 19-slot schema for them.


| model | feature set | family | CV pooled AUC (train) | ext AUROC | ext AUPRC | ext acc@0.5 | tn/fp/fn/tp |
|---|---|---|---|---|---|---|---|
| NetMHCpan EL %rank | rank (joined by 10_assarsson_preparation.R) | baseline | - | 0.7038 | 0.8159 | 0.6712 | 16/10/14/33 |
| NetMHCpan BA %rank | ba_rank (joined by 10_assarsson_preparation.R) | baseline | - | 0.7954 | 0.8787 | 0.7534 | 16/10/8/39 |
| XGB blosum50 (baseline, dedup+h6) | blosum50 (19-mer flat) | xgb | 0.7688 ± 0.0065 | 0.725 | 0.8077 | 0.589 | 23/3/27/20 |
| XGB blosum50 (optuna tuned) | blosum50 (19-mer flat) | xgb | 0.7735 ± 0.0054 | 0.7324 | 0.8074 | 0.5616 | 23/3/29/18 |
| CNN 6B champion (k19 c128 dp0.2 meanmax) | emb_esmc6b_win_padtoken (raw 19x2560) | cnn | 0.7359 ± 0.0040 | 0.6211 | 0.7333 | 0.4384 | 22/4/37/10 |
| FFNN 6B champion (w512 dp0.5) | emb_esmc6b_win_padtoken (raw 19x2560) | ffnn | 0.7355 ± 0.0044 | 0.6113 | 0.7339 | 0.3836 | 23/3/42/5 |
| XGB dimselect top1437 (6B, untuned arm) | emb_esmc6b_win_padtoken (dimselect 19x1437) | xgb | 0.7188 ± 0.0042 | 0.5646 | 0.722 | 0.3836 | 24/2/43/4 |
| XGB handcrafted+blosum50 (width-5 retrained champion) | handcrafted + blosum50 (19-mer flat) | xgb | 0.7739 ± 0.0049 | 0.7406 | 0.8151 | 0.589 | 24/2/28/19 |

## Notes

- **M6 provenance (model swap)**: the campaign's hc+blosum50 model is the WIDTH-5 RETRAINED champion (xgb_handcrafted_blosum50_flat_xgblr0p02n5000, CV pooled 0.7739 ± 0.0049). The originally locked run (CV 0.7756) was disqualified before external scoring: its training handcrafted features carried 10-aa flank aggregates computed over non-existent flanks in the 19-mer regime (legacy 29-mer convention). The training table was corrected (width-5 splice) and the optuna arm retrained — fix cost 0.0017 CV AUC; the feature contract is identical (455 names). The scoring table df_handcrafted_assarsson.csv is built to the width-5 convention; 6 Q76ZQ3 rows carry NA structural features (no NSP3 output — protein outside the 130-5000 length window; ledger kept) and are replayed through the fold artifacts exactly as at training.
- **Ensembling**: every model row averages the probabilities of ALL 30 nested inner models (6 outer x 5 inner) — the same predict_with_averaging logic as training-time validation. External feature matrices were rebuilt through each fold's saved artifacts (scaler / fold PCA / column medians / dimselect dims) and column-checked against each run's feature_names.json.
- **Scoring loaders**: XGB arms via 14_predict_external.py --dataset assarsson (extended this campaign: embedding components read session 1's prepared H5 esmc6b_win_padtoken_prepared_assarsson9mer.h5 + a hard 9-mer filter); CNN/FFNN champions via the new 16_external_nn.py (state_dict replay, raw windows, no scaler — the 05a/06a training convention; arch cross-checked against each run's cv_results echo).
- **Baselines**: NetMHCpan EL/BA %rank from the meta table on the same 73 rows; AUROC/AUPRC on score = -%rank, classification at the standard %rank<0.5 cutoff.
- **Thresholds**: accuracy/confusion at a FIXED 0.5 probability threshold (no tuning on the external set; Youden values live in the per-run metrics JSON for reference only).
- **Sanity anchor**: the Nov-11 all-104 29-mer-era precedent (assarsson_xgb_blosum50_flat_*) scored AUROC 0.667 all-104 / 0.741 on 9-mers; that encoding predates the canonical flank5 h6 models and is superseded by this campaign.
