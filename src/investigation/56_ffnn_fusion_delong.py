#!/usr/bin/env python3
"""56_ffnn_fusion_delong.py
FFNN 6B "training wheels" campaign: pooled DeLong of every fused arm
against FFNN-6B-alone, plus the figure.

Arms (campaign runs/ffnn6b_fusion, submitted via
run_ffnn6b_fusion_slurm.sh): official 06a nested CV (6 outer x 5 inner,
outer = 5-inner-model average, per-fold seeds) on the SAME 45,278 rows /
h6 folds as the reference — only the flat input vector differs
(raw 48,640 embedding + z-scored explicit-feature block). Reference bar
(NOT re-run): runs/embedding_compare_6b/ffnn_6b — standing config
w512 / lr 1e-4 / dropout 0.5 / bs 512, identical for every fused arm.

Statistical protocol (verbatim 18_/48_/50_ family):
  * bar values = pooled OOF AUC (roc_auc_score on concatenated
    outer-fold predictions) — the same vector the DeLong tests.
    NOTE: no pooled-vs-fold-mean assert here — NN pooled/fold-mean gaps
    reach 0.007 (CNN-6B); fold-mean is printed, pooled is the bar.
  * paired DeLong two-sided z, arm-vs-FFNN-6B-alone, Holm over the
    8-arm family.
  * the XGB BLOSUM50 canon bar (runs/r19_rmdup/h6) is CONTEXT only —
    plotted as a sand hatched anchor, never part of the family.
  * brackets always drawn (bold = Holm-significant, gray = ns),
    each labelled with raw + Holm-adjusted p.

Emits (campaign dir):
    results/ffnn6b_fusion_delong.tsv
    plots/ffnn6b_fusion_bars.png
    plots/ffnn6b_fusion_bars.csv
    plots/caption.txt

Usage (repo root; short-variant env pins DEFAULT_SPLIT_PATH to the h6
CSV — same convention as 50_/52_):
  THESIS_VARIANT=flank5_rmdup \
    python src/investigation/56_ffnn_fusion_delong.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score

SRC_DIR = Path(__file__).resolve().parent
PIPELINE_DIR = SRC_DIR.parent / "pipeline" / "python"
for p in (str(SRC_DIR), str(PIPELINE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from config import DEFAULT_SPLIT_PATH, FOLD_COL, LABEL_COL, PROJECT_ROOT  # noqa: E402

# ── proven stats: reuse 18_encodings_sweep_delong (reconstruct/delong/holm) ──
_spec = importlib.util.spec_from_file_location(
    "d18", SRC_DIR / "18_encodings_sweep_delong.py")
d18 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(d18)

CAMPAIGN = PROJECT_ROOT / "runs" / "ffnn6b_fusion"
REF_DIR = PROJECT_ROOT / "runs" / "embedding_compare_6b" / "ffnn_6b" / "models" / "ffnn"
ANCHOR_DIR = PROJECT_ROOT / "runs" / "r19_rmdup" / "h6" / "models" / "flat"
ARM_GLOB = ("{arm}/models/ffnn/"
            "cv_results_ffnn_simple_w512_emb_esmc6b_ffnnfused_{arm}_ffnn_*.json")
ARM_ORDER = ["b50", "b62", "b80", "sparse",
             "kidera", "atchley", "hc", "all"]
ARM_LABEL = {"b50": "BLOSUM50", "b62": "BLOSUM62",
             "b80": "BLOSUM80", "sparse": "one-hot",
             "kidera": "Kidera", "atchley": "Atchley",
             "hc": "structural", "all": "all enc\n+ structural"}
REF_GLOB = "cv_results_ffnn_simple_w512_emb_esmc6b_win_padtoken_ffnn_*.json"
ANCHOR_GLOB = "cv_results_xgb_blosum50_flat_*.json"

# Tol (colour-blind safe), same palette family as 52_dimselect_canon_bars.
C_REF, C_ARM, C_ANCHOR = "#999999", "#44AA99", "#DDCC77"


def latest(directory: Path, glob_pat: str) -> Path | None:
    hits = sorted(directory.glob(glob_pat))
    return hits[-1] if hits else None


def load_arm(path: Path, fold_vec, y, tag):
    res = json.loads(path.read_text())
    if "outer_val_predictions" not in res:
        sys.exit(f"FATAL: {path.name} has no outer_val_predictions")
    probs = d18.reconstruct(res, fold_vec, y, tag)
    outer = [float(m["auc_roc"]) for m in res["outer_val_metrics"]]
    assert len(outer) == 6, f"{tag}: expected 6 outer folds"
    pooled = float(roc_auc_score(y, probs))
    fold_mean = float(res["cv_summary"]["auc_roc"]["mean"])
    cfg = res["config"]
    in_dim = int(cfg.get("in_dim") or cfg.get("n_features"))
    print(f"  [OK] {tag:<10} pooled={pooled:.4f} (fold-mean {fold_mean:.4f}, "
          f"outer-SD {np.std(outer, ddof=1):.4f}, in_dim {in_dim})  "
          f"{path.name}")
    return {"probs": probs, "pooled": pooled, "fold_mean": fold_mean,
            "outer_std": float(np.std(outer, ddof=1)), "in_dim": in_dim,
            "file": path.name}


def main():
    print(f"Split (fold_vec source): {DEFAULT_SPLIT_PATH}")
    if "updated_h6_pepcut1" not in str(DEFAULT_SPLIT_PATH):
        sys.exit("FATAL: split is not the h6_pepcut1 canon — run with "
                 "THESIS_VARIANT=flank5_rmdup (see docstring)")
    df_split = pd.read_csv(DEFAULT_SPLIT_PATH)
    fold_vec = df_split[FOLD_COL].to_numpy()
    y = df_split[LABEL_COL].to_numpy(dtype=int)

    ref_path = latest(REF_DIR, REF_GLOB)
    if ref_path is None:
        sys.exit(f"FATAL: no FFNN-6B-alone cv_results under {REF_DIR}")
    print("\nLoading arms (pooled OOF reconstruction):")
    ref = load_arm(ref_path, fold_vec, y, "ref-ffnn6b")
    assert ref["in_dim"] == 48640, f"ref in_dim {ref['in_dim']} != 48,640"

    arms = {}
    for arm in ARM_ORDER:
        path = latest(CAMPAIGN, ARM_GLOB.format(arm=arm))
        if path is None:
            sys.exit(f"FATAL: no cv_results for arm '{arm}' under "
                     f"{CAMPAIGN} — runs still in flight?")
        arms[arm] = load_arm(path, fold_vec, y, arm)

    anchor_path = latest(ANCHOR_DIR, ANCHOR_GLOB)
    anchor = (load_arm(anchor_path, fold_vec, y, "xgb-blosum50")
              if anchor_path else None)

    print("\nPaired DeLong vs FFNN-6B-alone (Holm over the "
          f"{len(ARM_ORDER)} arms):")
    rows = []
    for arm in ARM_ORDER:
        _, _, delta, se, z, p = d18.delong_full(
            y, arms[arm]["probs"], ref["probs"])
        rows.append({"arm": arm, "in_dim": arms[arm]["in_dim"],
                     "pooled_auc": arms[arm]["pooled"],
                     "outer_std": arms[arm]["outer_std"],
                     "fold_mean": arms[arm]["fold_mean"],
                     "delta_vs_ref": delta, "se": se, "z": z, "p": p,
                     "source_file": arms[arm]["file"]})
    p_holm = d18.holm_adjust([r["p"] for r in rows])
    for r, ph in zip(rows, p_holm):
        r["p_holm"] = ph
        r["star"] = d18.stars(ph)
        print(f"  {r['arm']:<8} delta={r['delta_vs_ref']:+.4f} "
              f"p={r['p']:.3e}  Holm p={ph:.3e}  {r['star']}")

    # ── TSV ──
    res_dir = CAMPAIGN / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    tsv = res_dir / "ffnn6b_fusion_delong.tsv"
    cols = ["arm", "in_dim", "pooled_auc", "outer_std", "fold_mean",
            "delta_vs_ref", "se", "z", "p", "p_holm", "star",
            "source_file"]
    with open(tsv, "w") as fh:
        fh.write("\t".join(cols) + "\n")
        fh.write("\t".join([
            "ref_ffnn6b_alone", str(ref["in_dim"]),
            f"{ref['pooled']:.6f}", f"{ref['outer_std']:.6f}",
            f"{ref['fold_mean']:.6f}", "0.0", "0.0", "0.0", "0.0",
            "0.0", "-", ref["file"]]) + "\n")
        for r in rows:
            fh.write("\t".join(str(r[c]) for c in cols) + "\n")
    print(f"  wrote {tsv}")

    # ── figure ──
    plot_dir = CAMPAIGN / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    order = ([("FFNN 6B alone\n(reference)", ref, "ref", None)]
             + [(ARM_LABEL[a], arms[a], "arm", a) for a in ARM_ORDER]
             + ([("XGB BLOSUM50\n(context anchor)", anchor, "anchor", None)]
                if anchor else []))
    xs = list(range(len(order)))
    heights = [a["pooled"] for _, a, _, _ in order]
    yerrs = [a["outer_std"] for _, a, _, _ in order]

    fig, ax = plt.subplots(figsize=(14.5, 6.2))
    for i, (_, _, kind, key) in enumerate(order):
        color = {"ref": C_REF, "arm": C_ARM, "anchor": C_ANCHOR}[kind]
        hatch = "//" if kind in ("ref", "anchor") else ""
        edge = "black" if key == "all" else "white"
        b = ax.bar(i, heights[i], yerr=yerrs[i], width=0.62, color=color,
                   capsize=3, edgecolor=edge,
                   lw=1.6 if edge == "black" else 0.5)
        if hatch:
            b[0].set_hatch(hatch)
            b[0].set_alpha(0.75)
        ax.text(i, heights[i] + 0.006, f"{heights[i]:.4f}", ha="center",
                va="bottom", fontsize=8)
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for lbl, _, _, _ in order], fontsize=8.5)
    ax.set_ylim(0, 1)
    ax.set_ylabel("AUC-ROC (nested CV, pooled OOF; err = SD of 6 outer folds)")
    ax.set_xlabel("FFNN on ESM-C 6B: fused input = raw embedding + z-scored extras")
    ax.grid(axis="y", alpha=0.3)

    # brackets ALWAYS drawn: bold if Holm-significant, gray if ns
    top = max(heights)
    for lvl, (r, arm_i) in enumerate(zip(rows, range(1, 1 + len(ARM_ORDER)))):
        sig = r["p_holm"] < 0.05
        col = "black" if sig else "gray"
        yb = min(0.985, top + 0.055 + lvl * 0.030)
        ax.plot([0, 0, arm_i, arm_i], [yb - 0.010, yb, yb, yb - 0.010],
                color=col, lw=0.9)
        ax.text((0 + arm_i) / 2, yb + 0.003, d18.fmt_p_pair(r["p"], r["p_holm"]),
                ha="center", va="bottom", fontsize=6.5, color=col)
    n_sig = sum(1 for r in rows if r["p_holm"] < 0.05)
    ax.set_title(f"FFNN 6B + training wheels — fused arms vs FFNN-6B-alone "
                 f"(paired DeLong, Holm over {len(rows)}; {n_sig} significant)",
                 fontsize=11)
    fig.tight_layout()
    png = plot_dir / "ffnn6b_fusion_bars.png"
    fig.savefig(png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {png}")

    # ── bars.csv ──
    csv_path = plot_dir / "ffnn6b_fusion_bars.csv"
    with open(csv_path, "w") as fh:
        fh.write("bar,in_dim,pooled_auc,outer_std,source_file\n")
        for lbl, a, _, _ in order:
            fh.write(f'"{lbl.replace(chr(10), " ")}",{a["in_dim"]},'
                     f'{a["pooled"]:.6f},{a["outer_std"]:.6f},{a["file"]}\n')
    print(f"  wrote {csv_path}")

    # ── caption ──
    best = max(rows, key=lambda r: r["pooled_auc"])
    best_lbl = ARM_LABEL[best["arm"]].replace("\n", " ")
    caption = (
        "FFNN 6B 'training wheels': each bar is an official nested-CV run "
        "(6 outer x 5 inner, outer prediction = 5-inner-model average, "
        "per-fold seeds) on the canonical split (45,278 19-aa windows, "
        "h6 folds). The model, hyperparameters and protocol are identical "
        "to the FFNN-6B-alone reference (gray, hatched; "
        f"pooled OOF AUC {ref['pooled']:.4f}) — only the input vector "
        "changes: the raw flattened 6B window embedding (48,640 dims) plus "
        "a z-scored explicit-feature block (per-column zero mean / unit "
        "variance over all rows; constant columns zero; embeddings raw). "
        f"Bars show pooled OOF AUC, error bars the SD of the 6 outer-fold "
        f"AUCs. Brackets: paired DeLong vs the reference, Holm-adjusted "
        f"over the {len(rows)} arms "
        f"({n_sig} significant at Holm p<0.05); gray = ns. "
        f"Best fused arm: {best_lbl} {best['pooled_auc']:.4f} "
        f"(delta {best['delta_vs_ref']:+.4f}, Holm p={best['p_holm']:.2g}, "
        f"{best['star']}).")
    if anchor:
        caption += (
            " Sand hatched bar: the XGB BLOSUM50 champion (399 encoding "
            f"dims, pooled {anchor['pooled']:.4f}) shown as context only — "
            "it is not part of the DeLong family.")
    cap_path = plot_dir / "caption.txt"
    cap_path.write_text(caption + "\n")
    print(f"  wrote {cap_path}")

    # quick verdict for the console
    print("\nVerdict lines:")
    for r in sorted(rows, key=lambda r: -r["pooled_auc"]):
        print(f"  {r['arm']:<8} {r['pooled_auc']:.4f} "
              f"({r['delta_vs_ref']:+.4f} vs ref, {r['star']})")


if __name__ == "__main__":
    main()
