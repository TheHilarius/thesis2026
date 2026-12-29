#!/usr/bin/env python3
"""57_binding_only_baseline.py — MHC-binding-only baseline (confounder check).

Trains an XGB classifier on ONE feature: the NetMHCpan %Rank_EL (`rank`,
min over alleles, capped at 2.0), on the same 6 outer folds as the main
models. If MHC-binding confounder removal worked, this baseline should sit
near random (AUC ~ 0.50), far below the ~0.75 embedding models.

Fold protocol matches 04_modelling.py: registry XGB params, per-fold
scale_pos_weight = n_neg/n_pos on train rows only.

Outputs:
  results/tables/binding_only_baseline.csv  (per-fold + pooled OOF AUC)
  results/figures/binding_only_baseline.png (bars vs 0.5 + main-model line)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline" / "python"))
from config import FOLD_COL, LABEL_COL, MODEL_REGISTRY, RANDOM_STATE  # noqa: E402

import matplotlib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DATA = "data/processed/df_all_with_folds_flank5_rmdup_updated_h6_pepcut1.csv"
CSV_OUT = "results/tables/binding_only_baseline.csv"
FIG_OUT = "results/figures/binding_only_baseline.png"
# Canonical main-model reference: best ESM-C XGB (padmode_subset_auc.csv).
REF_CSV = "results/padmode_subset_auc.csv"


def fit_fold(df, fold):
    tr = df[df[FOLD_COL] != fold]
    te = df[df[FOLD_COL] == fold]
    params = dict(MODEL_REGISTRY["xgb"]["params"])
    params.pop("scale_pos_weight", None)
    n_pos = int(tr[LABEL_COL].sum())
    n_neg = len(tr) - n_pos
    params["scale_pos_weight"] = (n_neg / n_pos) if n_pos else 1.0
    clf = XGBClassifier(**params)
    clf.fit(tr[["rank"]].to_numpy(), tr[LABEL_COL].to_numpy())
    return clf.predict_proba(te[["rank"]].to_numpy())[:, 1], te


def main():
    df = pd.read_csv(DATA, usecols=["rank", LABEL_COL, FOLD_COL])
    folds = sorted(df[FOLD_COL].unique())

    rows, oof_score, oof_label = [], np.empty(len(df)), np.empty(len(df), dtype=int)
    for fold in folds:
        score, te = fit_fold(df, fold)
        idx = te.index.to_numpy()
        oof_score[idx] = score
        oof_label[idx] = te[LABEL_COL].to_numpy()
        auc = roc_auc_score(te[LABEL_COL], score)
        rows.append({
            "model": "binding_only_xgb",
            "fold": f"fold_{fold}",
            "auc": auc,
            "n": len(te),
            "n_pos": int(te[LABEL_COL].sum()),
            "n_neg": int(len(te) - te[LABEL_COL].sum()),
        })
        print(f"fold {fold}: AUC = {auc:.4f} (n={len(te)})")

    pooled = roc_auc_score(oof_label, oof_score)
    print(f"pooled OOF AUC = {pooled:.4f}")
    rows.append({
        "model": "binding_only_xgb",
        "fold": "pooled_oof",
        "auc": pooled,
        "n": len(df),
        "n_pos": int(df[LABEL_COL].sum()),
        "n_neg": int(len(df) - df[LABEL_COL].sum()),
    })

    ref = pd.read_csv(REF_CSV)
    ref_best = float(ref.loc[ref["auc_overall"].idxmax(), "auc_overall"])
    print(f"reference (best main-model XGB AUC) = {ref_best:.4f}")

    Path(CSV_OUT).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(CSV_OUT, index=False)

    fold_rows = rows[:-1]
    labels = [f"F{r['fold'].split('_')[1]}" for r in fold_rows] + ["pooled"]
    aucs = [r["auc"] for r in fold_rows] + [pooled]
    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.bar(x, aucs, color="#4C72B0", width=0.62, zorder=2)
    ax.axhline(0.5, color="black", ls="--", lw=1.2, zorder=3,
               label="random (0.50)")
    ax.axhline(ref_best, color="#C44E52", ls=":", lw=1.4, zorder=3,
               label=f"main-model XGB best ({ref_best:.3f})")
    ax.set_xticks(x, labels)
    ax.set_ylim(0.45, max(max(aucs), ref_best) + 0.05)
    ax.set_ylabel("AUC")
    ax.set_title("Binding-only baseline: XGBoost on NetMHCpan %Rank_EL alone")
    ax.legend(loc="upper right", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    Path(FIG_OUT).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_OUT, dpi=150)
    print(f"wrote {CSV_OUT} and {FIG_OUT}")


if __name__ == "__main__":
    main()
