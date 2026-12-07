#!/usr/bin/env python3
"""52_dimselect_canon_bars.py
Canon dims figure for the ESM-C 6B chapter: the dimselect budget ladder
(7 rungs) + the full-width raw arm + the 300M anchor, one bar each.

Data: official nested-CV XGB runs on the canon split (flank5_rmdup rows,
h6_pepcut1 folds, n=45,278) — runs/dimselect_flank5_6b_rmdup_h6, the
same arms 50_dimselect_budget_delong.py tests. Bar values = pooled OOF
AUC (the vector the paired DeLongs test); error bars = SD of the 6
outer-fold AUCs. The pinned default budget (N=1437) gets a black edge.
DeLongs: every rung vs raw, Holm over the 7 (all ns per 50 — brackets
drawn only for Holm-significant pairs), plus the single planned scale
pair 6B-643 vs 300M-643 (unadjusted).

Outputs (campaign dir):
    plots/dimselect_canon_bars.png
    plots/dimselect_canon_bars.csv
    plots/caption.txt

Usage (repo root; canon env pinned):
  THESIS_VARIANT=flank5_rmdup \
    python src/investigation/52_dimselect_canon_bars.py
"""

from __future__ import annotations

import csv
import importlib.util
import json
import re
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

CAMPAIGN = PROJECT_ROOT / "runs" / "dimselect_flank5_6b_rmdup_h6"
RAW_GLOB = ("models/flat_raw/"
            "cv_results_xgb_emb_esmc6b_win_padtoken_flat_raw_*.json")
LADDER_GLOB = ("models/dimselect/"
               "cv_results_xgb_emb_esmc6b_win_padtoken_dimselect_top*.json")
ANCHOR_GLOB = ("models/dimselect/"
               "cv_results_xgb_emb_esmc300m_win_padtoken_dimselect_top643_*.json")

PIN_N = 1437
# Tol (colour-blind safe): anchor sand (context, hatched), rungs teal,
# raw wine — same palette family as 48_xgb_optuna_delong.
C_ANCHOR, C_RUNG, C_RAW = "#DDCC77", "#44AA99", "#882255"


def latest(glob_pat: str) -> Path | None:
    hits = sorted((CAMPAIGN / glob_pat).parent.glob(Path(glob_pat).name))
    return hits[-1] if hits else None


def load_arm(path: Path, fold_vec, y, tag):
    res = json.loads(path.read_text())
    if "outer_val_predictions" not in res:
        sys.exit(f"FATAL: {path.name} has no outer_val_predictions")
    probs = d18.reconstruct(res, fold_vec, y, tag)
    outer = [float(m["auc_roc"]) for m in res["outer_val_metrics"]]
    assert len(outer) == 6, f"{tag}: expected 6 outer folds"
    pooled = float(roc_auc_score(y, probs))
    reported = float(res["cv_summary"]["auc_roc"]["mean"])
    assert abs(pooled - reported) < 0.002, (
        f"{tag}: pooled OOF {pooled:.4f} vs cv_summary {reported:.4f}")
    return {"probs": probs, "pooled": pooled,
            "outer_std": float(np.std(outer, ddof=1)),
            "n_feats": int(res["config"]["n_features"]),
            "file": path.name}


def main():
    print(f"Split (fold_vec source): {DEFAULT_SPLIT_PATH}")
    if "updated_h6_pepcut1" not in str(DEFAULT_SPLIT_PATH):
        sys.exit("FATAL: split is not the h6_pepcut1 canon — run with "
                 "THESIS_VARIANT=flank5_rmdup (see docstring)")
    df_split = pd.read_csv(DEFAULT_SPLIT_PATH)
    fold_vec = df_split[FOLD_COL].to_numpy()
    y = df_split[LABEL_COL].to_numpy(dtype=int)

    raw_path = latest(RAW_GLOB)
    if raw_path is None:
        sys.exit(f"FATAL: no flat_raw cv_results under {CAMPAIGN}")
    anchor_path = latest(ANCHOR_GLOB)

    print("Loading arms (pooled OOF reconstruction):")
    raw = load_arm(raw_path, fold_vec, y, "flat_raw")
    ladder = {}
    for hit in sorted((CAMPAIGN / LADDER_GLOB).parent.glob(
            Path(LADDER_GLOB).name)):
        m = re.search(r"_top(\d+)_xgb_", hit.name)
        if not m:
            continue
        n = int(m.group(1))
        if n in ladder:                      # reruns: keep the latest
            continue
        ladder[n] = load_arm(hit, fold_vec, y, f"dimselect-{n}")
    anchor = (load_arm(anchor_path, fold_vec, y, "anchor-300m-643")
              if anchor_path else None)
    if not ladder:
        sys.exit(f"FATAL: no dimselect cv_results under {CAMPAIGN}")
    rungs = sorted(ladder)
    print(f"  raw={raw['pooled']:.4f}  rungs={rungs}  "
          f"anchor={'ok' if anchor else 'MISSING'}")

    # ── DeLong family: every rung vs raw, Holm over the rungs ──
    fam = []
    for n in rungs:
        _, _, delta, se, z, p = d18.delong_full(y, ladder[n]["probs"],
                                                raw["probs"])
        fam.append({"n": n, "delta": delta, "p": p})
    p_holm = d18.holm_adjust([f["p"] for f in fam])
    sig = {}
    for f, ph in zip(fam, p_holm):
        f["p_holm"] = ph
        f["star"] = d18.stars(ph)
        sig[f["n"]] = ph < 0.05
        print(f"  dimselect-{f['n']:<5} vs raw: delta={f['delta']:+.4f} "
              f"Holm p={ph:.3e} {f['star']}")
    # single planned scale pair: matched budget 643, 6B vs 300M
    scale_pair = None
    if anchor is not None and 643 in ladder:
        _, _, dsc, se_s, z_s, p_s = d18.delong_full(
            y, ladder[643]["probs"], anchor["probs"])
        scale_pair = {"p": p_s, "delta": dsc, "star": d18.stars(p_s)}
        print(f"  scale pair 6B-643 vs 300M-643: delta={dsc:+.4f} "
              f"p={p_s:.3e} {scale_pair['star']}")

    # ── figure ──
    plot_dir = CAMPAIGN / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    order = ([("300M anchor", anchor)] if anchor else []) \
        + [(f"dimselect-{n}", ladder[n]) for n in rungs] \
        + [("flat_raw", raw)]
    xs = list(range(len(order)))
    heights = [a["pooled"] for _, a in order]
    yerrs = [a["outer_std"] for _, a in order]
    colors, hatches, edges = [], [], []
    for i, (name, _) in enumerate(order):
        if name == "300M anchor":
            colors.append(C_ANCHOR); hatches.append("//"); edges.append("white")
        elif name == "flat_raw":
            colors.append(C_RAW); hatches.append(""); edges.append("white")
        else:
            colors.append(C_RUNG); hatches.append("")
            n = int(name.split("-")[1])
            edges.append("black" if n == PIN_N else "white")

    fig, ax = plt.subplots(figsize=(11.5, 5.8))
    bars = ax.bar(xs, heights, yerr=yerrs, width=0.62, color=colors,
                  capsize=3, edgecolor=edges,
                  lw=1.6 if PIN_N in rungs else 0.5)
    for b, h in zip(bars, hatches):
        if h:
            b.set_hatch(h)
            b.set_alpha(0.75)
    for xi, v in zip(xs, heights):      # values on bars (deltas live at dp4)
        ax.text(xi, v + 0.006, f"{v:.4f}", ha="center", va="bottom",
                fontsize=8)
    ax.set_xticks(xs)
    ax.set_xticklabels(
        (["300M\nN=643"] if anchor else [])
        + [f"N={n}" + (" (pin)" if n == PIN_N else "") for n in rungs]
        + ["raw\n48,640"], fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_ylabel("AUC-ROC (nested CV, pooled OOF; err = SD of 6 outer folds)")
    ax.set_xlabel("ESM-C 6B dimselect budget (raw dims kept of 2,560)")
    ax.grid(axis="y", alpha=0.3)

    # brackets only for Holm-significant rung-vs-raw pairs (50: all ns,
    # so normally none) + the scale pair if it clears .05
    brackets = [(xs[1 + rungs.index(f["n"])], xs[-1], f["p"], f["p_holm"])
                for f in fam if sig[f["n"]]]
    if scale_pair is not None and scale_pair["p"] < 0.05:
        brackets.insert(0, (xs[0], xs[1], scale_pair["p"], scale_pair["p"]))
    if brackets:
        top = max(heights)
        for lvl, (xa, xb, p, ph) in enumerate(brackets):
            yb = min(0.97, top + 0.06 + lvl * 0.045)
            ax.plot([xa, xa, xb, xb], [yb - 0.012, yb, yb, yb - 0.012],
                    color="black", lw=0.9)
            ax.text((xa + xb) / 2, yb + 0.004, d18.fmt_p_pair(p, ph),
                    ha="center", va="bottom", fontsize=7.5)

    ns_note = ("all rungs ns vs raw (Holm)" if not any(sig.values())
               else "brackets: Holm-significant rungs vs raw")
    ax.set_title(f"ESM-C 6B — dimselect budget ladder vs raw "
                 f"({ns_note})", fontsize=11)
    fig.tight_layout()
    png = plot_dir / "dimselect_canon_bars.png"
    fig.savefig(png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {png}")

    # ── bars.csv ──
    rows = [{"bar": name, "n_dims": (643 if name == "300M anchor"
                                     else 2560 if name == "flat_raw"
                                     else int(name.split("-")[1])),
             "n_features": a["n_feats"], "pooled_auc": f"{a['pooled']:.6f}",
             "outer_std": f"{a['outer_std']:.6f}", "source_file": a["file"]}
            for name, a in order]
    with open(plot_dir / "dimselect_canon_bars.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"  wrote {plot_dir / 'dimselect_canon_bars.csv'}")

    caption = (
        "Canon nested CV (flank5_rmdup rows, h6_pepcut1 folds, n=45,278), "
        "XGB defaults. Teal bars: dimselect arms (fold-nested supervised "
        "per-dim screening, top-N raw dims kept, 19xN features); black "
        f"edge = the pinned default budget N={PIN_N} (ties raw, Holm ns; "
        "50_dimselect_budget_delong.tsv). Wine bar: flat_raw, all 19x2,560 "
        "window features. Sand hatched bar: the 300M anchor (same "
        "campaign, N=643) for scale. Bars = pooled OOF AUC, error = SD of "
        "the 6 outer-fold AUCs; value labels 4 d.p. DeLong brackets only "
        "for Holm-significant pairs vs raw (none significant: the ladder "
        "ties raw at every rung, so compression is free)."
        + (f" Scale pair 6B-643 vs 300M-643: delta="
           f"{scale_pair['delta']:+.4f}, p={scale_pair['p']:.2g} "
           f"({scale_pair['star']})." if scale_pair else ""))
    (plot_dir / "caption.txt").write_text(caption + "\n")
    print("  CAPTION: " + caption)
    print("\nDONE")


if __name__ == "__main__":
    main()
