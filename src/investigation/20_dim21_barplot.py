#!/usr/bin/env python3
"""
20_dim21_barplot.py — CV-AUC barplot: dim21 (29x21 reduced windows) vs
BLOSUM50, raw flat ESM-C and the best flat-PCA point from the PCA sweep.

Bars (left to right):
    BLOSUM50 (609 feat)                       — encodings_sweep
    Full Embeddings k=27840 (hatched)         — pca_sweep flat_raw
    ESM-C-300M padtoken flat-PCA 80% (k=2278) — pca_sweep_delong (optimal)
    ESM-C-300M dim21 first-21 / var-21        — runs/*/logs/flat_raw
(ESM-IF arms removed 2026-12 at user request.)

Notes baked into the caption:
  * the PCA bar is the DeLong-confirmed optimal pick (80% EV k=2278,
    campaign esmc300m_pca_sweep).

ESM-C dim21 AUCs are the nested-CV "CROSS-VALIDATION SUMMARY" line
(mean +/- std over 6 outer iterations) parsed from the flat_raw logs;
the raw-flat arm reads cv_summary from the flat_raw JSON.

Outputs (runs/<runtag>/ per convention, default runtag=dim21_eosbos):
    runs/dim21_eosbos/plots/dim21_vs_baselines_auc.png
    runs/dim21_eosbos/plots/dim21_vs_baselines_auc.csv

With --stats-csv (21_dim21_delong.py output, auto-detected from
runs/<runtag>/results/) significance brackets are drawn above the bars
from Holm-adjusted paired DeLong, thesis star convention
(* p<.05, ** p<.01, *** p<.001, ns).

Bar colors follow the PCA-sweep figures (pca_sweep_AUC_delong_
comparison.py): ESM-C-300M #EE6677, BLOSUM50 #BBBBBB.
"""

import argparse
import csv
import importlib
import json
import re
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR.parent / "pipeline" / "python"))
from config import PROJECT_ROOT, SPLIT_DATA_PATH  # noqa: E402

import pandas as pd  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import norm  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

# fallback values if the sweep TSVs are absent (verified 2026-10-22)
FALLBACK = {
    "blosum50": (0.7633, 0.0044),
    "esmc300m_pca80": (0.6973, 0.0069),
}

COLORS = {
    "encoding": "#BBBBBB",   # BLOSUM50 / AA encoding grey (pca-sweep refs)
    "esmc": "#EE6677",       # ESM-C-300M — pca_sweep_AUC_delong_comparison
}

AUC_RE = re.compile(r"auc_roc\s+([\d.]+)\s+\+/-\s+([\d.]+)")


def load_dim21(logs_dir: Path):
    """feature_set -> (auc, std) from the last CROSS-VALIDATION SUMMARY."""
    out = {}
    for f in sorted(logs_dir.glob("*d21*flat_raw*.txt")):
        text = f.read_text(errors="replace")
        hits = AUC_RE.findall(text)
        if not hits:
            print(f"  WARN: no AUC summary yet in {f.name}")
            continue
        fs = re.search(r"xgb_(emb_\S+?)_flat_raw", f.name)
        key = fs.group(1) if fs else f.stem
        out[key] = (float(hits[-1][0]), float(hits[-1][1]))
    return out


def load_cv_json(rel: str):
    """(auc_mean, auc_std) from a cv_results JSON's cv_summary."""
    p = PROJECT_ROOT / "runs" / rel
    if not p.exists():
        print(f"  WARN: missing {p.name} — bar skipped")
        return None
    s = json.loads(p.read_text())["cv_summary"]["auc_roc"]
    return float(s["mean"]), float(s["std"])


def load_delong_pick(path: Path, campaign: str, k: str):
    """(auc_outer_mean, auc_outer_std) from pca_sweep_results.csv."""
    if not path.exists():
        return None
    with open(path) as fh:
        for r in csv.DictReader(fh):
            if r.get("campaign") == campaign and r.get("k") == k:
                return (float(r["auc_outer_mean"]), float(r["auc_outer_std"]))
    return None


def load_blosum(path: Path):
    if not path.exists():
        return None
    with open(path) as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r.get("feature_set") == "blosum50" and r.get("model_key") == "xgb":
                return (float(r["cv_mean_auc_roc"]), float(r["cv_std_auc_roc"]))
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--logs-dir", default="runs/simple21_pilot/logs/flat_raw",
                    help="flat_raw log dir with the ESM-C d21 runs")
    ap.add_argument("--runtag", default="dim21_eosbos",
                    help="run folder under runs/ that owns the outputs "
                         "(default: dim21_eosbos)")
    ap.add_argument("--out-prefix", default=None,
                    help="explicit output prefix; default: "
                         "runs/<runtag>/plots/dim21_vs_baselines")
    ap.add_argument("--stats-csv", default=None,
                    help="dim21_delong_pairs.tsv from 21_dim21_delong.py — "
                         "draw significance brackets with stars. Default: "
                         "runs/<runtag>/results/dim21_delong_pairs.tsv if it "
                         "exists (brackets drawn automatically)")
    args = ap.parse_args()

    root = PROJECT_ROOT
    run_dir = root / "runs" / args.runtag
    out_prefix = Path(args.out_prefix) if args.out_prefix else (
        run_dir / "plots" / "dim21_vs_baselines")
    stats_csv = args.stats_csv
    if stats_csv is None:
        default_stats = run_dir / "results" / "dim21_delong_pairs.tsv"
        stats_csv = str(default_stats) if default_stats.exists() else None
        print(f"  stats: {stats_csv or 'none (no --stats-csv, no brackets)'}")

    print("Loading baselines ...")
    blosum = load_blosum(root / "runs/encodings_sweep/results/metrics.tsv") \
        or FALLBACK["blosum50"]
    delong = root / "runs/pca_sweep_delong/pca_sweep_results.csv"
    esmc_pca = load_delong_pick(delong, "esmc300m_pca_sweep", "2278") \
        or FALLBACK["esmc300m_pca80"]
    print(f"  blosum50       {blosum[0]:.4f} +/- {blosum[1]:.4f}")
    print(f"  esmc300m PCA   {esmc_pca[0]:.4f} +/- {esmc_pca[1]:.4f}  (k=2278, 80%)")

    print(f"Loading dim21 logs from {args.logs_dir} ...")
    dim21 = load_dim21(root / args.logs_dir)
    for k, v in sorted(dim21.items()):
        print(f"  {k:<45} {v[0]:.4f} +/- {v[1]:.4f}")

    raw_hits = sorted((root / "runs/esmc300m_pca_sweep/models/flat_raw")
                      .glob("cv_results_xgb_emb_esmc300m_win_padtoken_"
                            "flat_raw_*.json"))
    raw = load_cv_json(
        "esmc300m_pca_sweep/models/flat_raw/" + raw_hits[-1].name) \
        if raw_hits else None
    print(f"  esmc raw flat   "
          + (f"{raw[0]:.4f} +/- {raw[1]:.4f}  (k=27840)"
             if raw else "MISSING"))

    # paired DeLong: Full Embeddings (raw flat, k=27840) vs PCA 80% (k=2278)
    # — not in any stats TSV (pca_sweep prints it but never writes it),
    # so recompute here from the two OOF vectors (proven code in 54_).
    full_pca_star = None
    pca80_hits = sorted((root / "runs/esmc300m_pca_sweep/models/flat")
                        .glob("cv_results_xgb_emb_esmc300m_win_padtoken_"
                              "pca2278_flat_*.json"))
    if raw is not None and pca80_hits:
        d54 = importlib.import_module("54_cross_toolkit_compare")
        df = pd.read_csv(SPLIT_DATA_PATH, usecols=["label", "fold"])
        folds = df["fold"].to_numpy()
        n = len(df)
        if n != 46617:
            raise SystemExit(f"n={n}, expected 46617 (pre-h6 split) — "
                             "run with THESIS_VARIANT=none")
        y = df["label"].to_numpy()
        p_full = d54.reconstruct_oof(raw_hits[-1], folds, n)
        p_pca = d54.reconstruct_oof(pca80_hits[-1], folds, n)
        auc_f, auc_p, var_d = d54.delong_test(y, p_full, p_pca)
        delta = auc_f - auc_p
        p_val = 2 * norm.sf(abs(delta / np.sqrt(var_d)))
        assert abs(delta - 0.0067) < 5e-4, delta   # vs sweep stdout
        full_pca_star = d54.stars(p_val)           # Holm over 1 pair
        print(f"  DeLong full vs pca80: delta={delta:+.4f} p={p_val:.3g} "
              f"({full_pca_star})")
    else:
        print("  WARN: full-vs-pca80 DeLong skipped (missing JSON)")

    bars = [
        ("BLOSUM50", blosum, "encoding", "blosum50"),
        ("Full Embeddings\n(k=27840)", raw, "esmc", "esmc_raw"),
        ("PCA 80%\n(k=2278)", esmc_pca, "esmc", "esmc_pca80"),
        ("first21",
         dim21.get("emb_esmc300m_win_padtoken_d21_first"), "esmc", "esmc_first"),
        ("top21\nvariance",
         dim21.get("emb_esmc300m_win_padtoken_d21_var"), "esmc", "esmc_var"),
    ]

    fig, ax = plt.subplots(figsize=(9, 5.5))
    rows = []
    for i, (label, val, color, arm) in enumerate(bars):
        if val is None:
            print(f"  WARN: missing result for bar {label!r} — skipped")
            continue
        kw = {"hatch": "//"} if arm == "esmc_raw" else {}
        ax.bar(i, val[0], yerr=val[1], capsize=4, width=0.62,
               color=COLORS[color], edgecolor="black", linewidth=0.6, **kw)
        ax.text(i, val[0] + val[1] + 0.006, f"{val[0]:.3f}",
                ha="center", fontsize=9, fontweight="bold")
        rows.append({"bar": label.replace("\n", " "),
                     "auc_roc": f"{val[0]:.6f}", "std": f"{val[1]:.6f}"})

    xs = [i for i, (_, v, _, _) in enumerate(bars) if v is not None]
    ax.set_xticks(xs)
    ax.set_xticklabels([b[0] for b in bars if b[1] is not None], fontsize=10)
    ax.set_ylabel("CV-AUC", fontsize=12)
    ax.grid(axis="y", alpha=0.3)

    # ── significance brackets (--stats-csv from 21_dim21_delong.py) ──
    # vs_blosum pairs stay in the TSV but are not drawn: BLOSUM50 differs
    # from every embedding arm by 0.10-0.14 AUC — stating the obvious
    # clutters the figure.
    SKIP_FAMILIES = {"vs_blosum"}
    arm_x = {arm: i for i, (_, v, _, arm) in enumerate(bars) if v is not None}
    if stats_csv:
        with open(stats_csv) as fh:
            stats_rows = list(csv.DictReader(fh, delimiter="\t"))
        if full_pca_star is not None:
            stats_rows.append({"arm_a": "esmc_raw", "arm_b": "esmc_pca80",
                               "family": "full_vs_pca",
                               "star": full_pca_star})
        data_top = max(v[0] + v[1] for _, v, _, _ in bars if v is not None)
        base, step, fam_lvl = data_top + 0.015, 0.016, {}
        for r in stats_rows:
            a, b = r["arm_a"], r["arm_b"]
            if r["family"] in SKIP_FAMILIES:
                continue
            if a not in arm_x or b not in arm_x:
                print(f"  WARN: stats pair {a}~{b} has no bar — skipped")
                continue
            lvl = fam_lvl.get(r["family"], 0)
            fam_lvl[r["family"]] = lvl + 1
            y = base + lvl * step
            xa, xb = sorted((arm_x[a], arm_x[b]))
            ax.plot([xa, xa, xb, xb], [y - 0.004, y, y, y - 0.004],
                    lw=0.8, color="black")
            ax.text((xa + xb) / 2, y + 0.002, r["star"],
                    ha="center", va="bottom", fontsize=8)

    ax.set_ylim(0, 1)
    ax.axhline(0.5, color="gray", lw=0.8, ls=":")
    # BLOSUM50 stands apart from the ESM-C arms
    ax.axvline(0.5, color="grey", ls="--", lw=0.8)
    ax.legend(handles=[
        Patch(facecolor=COLORS["encoding"], label="BLOSUM50"),
        Patch(facecolor=COLORS["esmc"], label="ESM-C-300M"),
    ], loc="upper right", fontsize=10, framealpha=0.9)
    ax.set_title(
        "XGBoost comparison of reduced windows vs flat-PCA for ESM-C-300M",
        fontsize=16)
    fig.tight_layout()

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    png = Path(str(out_prefix) + "_auc.png")
    fig.savefig(png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    csvp = Path(str(out_prefix) + "_auc.csv")
    with open(csvp, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["bar", "auc_roc", "std"])
        w.writeheader()
        w.writerows(rows)
    print(f"  wrote {png}")
    print(f"  wrote {csvp}")

    # Caption text lives in the figure caption (not burned into the PNG).
    print("\n" + "=" * 60)
    print("  CAPTION (paste below the figure):")
    print("=" * 60)
    print("Full Embeddings = all 27,840 window dims, no PCA; PCA bar = flat "
          "window-PCA at the DeLong-confirmed optimal pick (ESM-C-300M "
          "80% EV, k=2278); dashed line separates the BLOSUM50 encoding "
          "baseline. Brackets show paired "
          "DeLong on pooled OOF, Holm-adjusted within family "
          "(*** p<0.001), including Full Embeddings vs PCA 80%. "
          "dim21 = 29 positions x 21 dims (609 features); "
          "first21 = dims 0-20, top21 variance = 21 highest-variance dims.")
    print("=" * 60)


if __name__ == "__main__":
    main()
