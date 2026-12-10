#!/usr/bin/env python3
"""54_importance_compare.py — 2x2 comparison of the 53_ XGB importance arms.

Reads runs/xgb_feature_importance/<arm>/results/ for
  blosum_def / blosum_tuned / hc_def / hc_tuned
and builds the thesis comparison figure + stats table.

Note on wording (do not "fix" this): XGBoost has NO Gini importance —
that is a RandomForest/sklearn-impurity concept. The tree-split score here
is gain, i.e. training loss reduction share (gain_mean_sd.csv from 53_).
It is reported as such everywhere below.

Panels:
  A position_overlay.png — 19-position perm dAUC, four arms overlaid
  B agreement_scatter.png — permutation vs mean-ablation dAUC (19 pos x arm)
  C handcrafted_ranking.png — hc_def vs hc_tuned paired dAUC
  D shap_heatmaps.png — mean |TreeSHAP| 19x21, blosum def vs tuned
Plus stats_table.csv + caption.txt (caption lives OUTSIDE figures).

Usage (repo root):
    python src/investigation/54_importance_compare.py
    python src/investigation/54_importance_compare.py \\
        --in-root runs/xgb_feature_importance --out-root runs/xgb_feature_importance/comparison
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ARMS = {
    "blosum_def": {"label": "BLOSUM50 defaults", "color": "#332288"},
    "blosum_tuned": {"label": "BLOSUM50 tuned", "color": "#6699CC"},
    "hc_def": {"label": "BLOSUM50+hc defaults", "color": "#DDCC77"},
    "hc_tuned": {"label": "BLOSUM50+hc tuned", "color": "#CC6677"},
}
AA_ORDER = ["A", "C", "D", "E", "F", "G", "H", "I", "K",
            "L", "M", "N", "P", "Q", "R", "S", "T", "V", "W", "Y", "X"]


def load_arm(in_root: Path, arm: str):
    r = in_root / arm / "results"
    need = ["baseline.csv", "perm_groups.csv", "ablation_groups.csv",
            "gain_mean_sd.csv", "shap_mean.csv"]
    missing = [f for f in need if not (r / f).exists()]
    if missing:
        sys.exit(f"FATAL: {r} missing {missing} — run 53_ for {arm} first")
    base = pd.read_csv(r / "baseline.csv")
    perm = pd.read_csv(r / "perm_groups.csv")
    abl = pd.read_csv(r / "ablation_groups.csv")
    gain = pd.read_csv(r / "gain_mean_sd.csv")
    shap = pd.read_csv(r / "shap_mean.csv")
    return base, perm, abl, gain, shap


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--in-root", default="runs/xgb_feature_importance")
    ap.add_argument("--out-root",
                    default="runs/xgb_feature_importance/comparison")
    args = ap.parse_args()
    in_root, out = Path(args.in_root), Path(args.out_root)
    res_dir, plt_dir = out / "results", out / "plots"
    if out.exists():
        sys.exit(f"FATAL: {out} exists — move it aside (never-overwrite)")
    res_dir.mkdir(parents=True)
    plt_dir.mkdir(parents=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = {a: load_arm(in_root, a) for a in ARMS}
    # position order = blosum_def file order (N5..N1,P1..P9,C1..C5)
    pos_order = data["blosum_def"][1].query(
        "kind == 'blosum_position'")["group"].tolist()

    # ── stats table ──
    rows = []
    for arm, (base, perm, _abl, _gain, _shap) in data.items():
        top = perm.sort_values("d_auc_mean", ascending=False).head(5)
        rows.append({
            "arm": arm,
            "pooled_oof_auc": float(base["pooled_oof_auc"].iloc[0]),
            "pooled_oof_aucpr": float(base["pooled_oof_aucpr"].iloc[0]),
            "top5_perm": "; ".join(
                f"{r.group} ({r.d_auc_mean:+.4f})" for r in top.itertuples()),
        })
    pd.DataFrame(rows).to_csv(res_dir / "stats_table.csv", index=False)

    # ── A: position overlay ──
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    x = np.arange(len(pos_order))
    for arm in ARMS:
        perm = data[arm][1].set_index("group")
        y = np.array([perm.loc[p, "d_auc_mean"] for p in pos_order])
        e = np.array([perm.loc[p, "d_auc_sd"] for p in pos_order])
        ax.errorbar(x, y, yerr=e, capsize=2, label=ARMS[arm]["label"],
                    color=ARMS[arm]["color"], marker="o", ms=3, lw=1.2)
    ax.set_xticks(x)
    ax.set_xticklabels(pos_order, rotation=90, fontsize=8)
    ax.set_ylabel(r"$\Delta$AUC (pooled OOF, perm)")
    ax.legend(fontsize=8, frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(plt_dir / "position_overlay.png", dpi=300)
    plt.close(fig)

    # ── B: perm vs ablation agreement ──
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    px, py = [], []
    for arm in ARMS:
        perm = data[arm][1].set_index("group")
        abl = data[arm][2].set_index("group")
        for p in pos_order:
            px.append(perm.loc[p, "d_auc_mean"])
            py.append(abl.loc[p, "d_auc"])
        ax.scatter([perm.loc[p, "d_auc_mean"] for p in pos_order],
                   [abl.loc[p, "d_auc"] for p in pos_order],
                   s=14, color=ARMS[arm]["color"], label=ARMS[arm]["label"],
                   alpha=0.85)
    r = float(np.corrcoef(px, py)[0, 1])
    lim = [0, max(px + py) * 1.05]
    ax.plot(lim, lim, "k:", lw=0.8)
    ax.set_xlabel("permutation dAUC")
    ax.set_ylabel("mean-ablation dAUC")
    ax.set_title(f"perm vs ablation (r={r:.2f}, n={len(px)})", fontsize=10)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(plt_dir / "agreement_scatter.png", dpi=300)
    plt.close(fig)

    # ── C: handcrafted ranking (hc arms, paired) ──
    hc_names = data["hc_def"][1].query("kind == 'handcrafted'")[
        "group"].tolist()
    hcd = data["hc_def"][1].set_index("group")
    hct = data["hc_tuned"][1].set_index("group")
    order = sorted(hc_names,
                   key=lambda n: -(hcd.loc[n, "d_auc_mean"]
                                   + hct.loc[n, "d_auc_mean"]) / 2)[:25]
    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(6.4, 0.24 * len(order) + 1.4))
    ax.barh(y - 0.2, [hcd.loc[n, "d_auc_mean"] for n in order], 0.4,
            xerr=[hcd.loc[n, "d_auc_sd"] for n in order], label="hc defaults",
            color="#DDCC77", edgecolor="k", lw=0.3, capsize=2)
    ax.barh(y + 0.2, [hct.loc[n, "d_auc_mean"] for n in order], 0.4,
            xerr=[hct.loc[n, "d_auc_sd"] for n in order], label="hc tuned",
            color="#CC6677", edgecolor="k", lw=0.3, capsize=2)
    ax.set_yticks(y)
    ax.set_yticklabels(order, fontsize=6.5)
    ax.invert_yaxis()
    ax.set_xlabel(r"$\Delta$AUC (pooled OOF, perm)")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(plt_dir / "handcrafted_ranking.png", dpi=300)
    plt.close(fig)

    # ── D: SHAP heatmaps, blosum def vs tuned ──
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 6.5), sharey=True)
    for ax, arm in zip(axes, ["blosum_def", "blosum_tuned"]):
        shap = data[arm][4].set_index("feature")["shap_mean_abs"]
        m = {n: i for i, n in enumerate(
            data[arm][4]["feature"].tolist())}
        M = np.zeros((len(AA_ORDER), len(pos_order)))
        for j, p in enumerate(pos_order):
            for i, a in enumerate(AA_ORDER):
                M[i, j] = shap.get(f"{p}_{a}", np.nan)
        im = ax.imshow(M, aspect="auto", cmap="viridis")
        ax.set_xticks(range(len(pos_order)))
        ax.set_xticklabels(pos_order, rotation=90, fontsize=7)
        ax.set_yticks(range(len(AA_ORDER)))
        ax.set_yticklabels(AA_ORDER, fontsize=7)
        ax.set_title(ARMS[arm]["label"], fontsize=10)
        fig.colorbar(im, ax=ax, shrink=0.8, label="mean |SHAP|")
    fig.suptitle("TreeSHAP 19x21 — blosum defaults vs tuned", fontsize=11)
    fig.tight_layout()
    fig.savefig(plt_dir / "shap_heatmaps.png", dpi=300)
    plt.close(fig)

    # ── caption ──
    t = {a: data[a][1].sort_values("d_auc_mean", ascending=False).iloc[0]
         for a in ARMS}
    cap = [
        "XGB feature importance 2x2 comparison (held-out h6 pooled OOF).",
        "Primary: grouped slot permutation dAUC (20 seeded repeats) + "
        "mean-ablation; secondary: gain (training loss reduction share, "
        "NOT Gini — XGBoost has no Gini impurity) and TreeSHAP mean |SHAP|.",
        "Top position per arm: " + "; ".join(
            f"{a} {r.group} ({r.d_auc_mean:+.4f})"
            for a, r in t.items()) + ".",
        f"Perm-vs-ablation agreement r={r:.2f} over "
        f"{len(px)} position-arm points.",
    ]
    (plt_dir / "caption.txt").write_text("\n".join(cap) + "\n")
    print("\n".join(cap))
    print(f"done -> {out}")


if __name__ == "__main__":
    main()
