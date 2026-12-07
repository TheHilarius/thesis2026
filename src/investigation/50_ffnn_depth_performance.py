#!/usr/bin/env python3
"""50_ffnn_depth_performance.py — FFNN depth comparison (1 vs 2 hidden layers) at fixed width.

House style of 39_ffnn_width_performance.py: bar height = pooled OOF AUC
over the 6 outer folds (roc_auc_score on concatenated outer-fold predictions
— the same vector DeLong tests); error bars = std of the 6 outer-fold AUCs.
Difference vs 39: compares MODEL VARIANTS at a fixed width — ffnn_simple
(Linear(in->w) -> ReLU -> Linear(w->1), 1 hidden layer) vs ffnn_2layer
(two hidden ReLU blocks) — instead of widths of one model. Model id =
model_key + "_w" + config.hyperparameters.width (fallback: filename tag
cv_results_<id>_emb_*). Bars left to right: --models order; the anchor bar
gets the thick edge + "(anchor)" label.

Statistical protocol (pooled OOF DeLong, same as 39_ffnn_width_performance /
18_encodings_sweep_delong / 15_padmode_significance):
  * DeLong two-sided z-test on the pooled OOF probability vectors; Holm
    correction within the vs-anchor family (single pair here); brackets
    drawn ONLY for significant pairs.
  * Full all-pairs DeLong table written for the record (== the vs-anchor
    pair when n=2).

Inputs: cv_results_*.json files from the FFNN campaign dirs (--run-dirs,
default runs/ffnn_sweep/width + runs/ffnn_sweep/depth). Each JSON carries
model_key, config.hyperparameters.width, outer_val_predictions {fold:
{y_true, y_prob}} and outer_val_metrics (per-fold auc_roc). Latest
timestamp wins per model id.

Outputs (default --runtag ffnn_sweep/depth):
    runs/ffnn_sweep/depth/plots/ffnn_depth_auc.png (+ .csv bar values)
    runs/ffnn_sweep/depth/results/ffnn_depth_summary.csv
    runs/ffnn_sweep/depth/results/ffnn_depth_delong_stats.tsv  (vs-anchor, Holm)
    runs/ffnn_sweep/depth/results/ffnn_depth_delong_allpairs.tsv

Usage:
    python src/investigation/50_ffnn_depth_performance.py \\
        --anchor ffnn_simple_w512 --runtag ffnn_sweep/depth \\
        --data-label "flank5 rmdup h6_pepcut1, flat 6-fold, 30/5, perfold"

Stats code copied verbatim from 39_ffnn_width_performance.py (which itself
inlined it from 18_encodings_sweep_delong.py / 15_padmode_significance.py).
"""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR.parent / "pipeline" / "python"))
from config import PROJECT_ROOT  # noqa: E402

import numpy as np  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from scipy.stats import norm  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

ALPHA = 0.05
C_ESMC = "#EE6677"  # ESM-C padtoken red (thesis convention)
MODEL_FILE_RE = re.compile(r"cv_results_(?P<mid>[A-Za-z0-9]+_w\d+)_emb_")
DEFAULT_MODELS = ["ffnn_simple_w512", "ffnn_2layer_w512"]
DEFAULT_RUN_DIRS = ["runs/ffnn_sweep/width", "runs/ffnn_sweep/depth"]


# ── stats (inlined from 39_ffnn_width_performance — proven code) ──────────
def delong_structure(y, p):
    pos = p[y == 1]
    neg = p[y == 0]
    m, n = len(pos), len(neg)
    neg_sorted = np.sort(neg)
    left = np.searchsorted(neg_sorted, pos, side="left")
    right = np.searchsorted(neg_sorted, pos, side="right")
    v10 = (left + 0.5 * (right - left)) / n
    pos_sorted = np.sort(pos)
    leftp = np.searchsorted(pos_sorted, neg, side="left")
    rightp = np.searchsorted(pos_sorted, neg, side="right")
    v01 = 1.0 - (leftp + 0.5 * (rightp - leftp)) / m
    return v10, v01


def delong_test(y, p_a, p_b):
    v10a, v01a = delong_structure(y, p_a)
    v10b, v01b = delong_structure(y, p_b)
    auc_a, auc_b = float(v10a.mean()), float(v10b.mean())
    m, n = len(v10a), len(v01a)
    s10a = np.var(v10a, ddof=1) / m
    s10b = np.var(v10b, ddof=1) / m
    s01a = np.var(v01a, ddof=1) / n
    s01b = np.var(v01b, ddof=1) / n
    cov10 = np.cov(v10a, v10b, ddof=1)[0, 1] / m
    cov01 = np.cov(v01a, v01b, ddof=1)[0, 1] / n
    var_d = s10a + s01a + s10b + s01b - 2.0 * (cov10 + cov01)
    return auc_a, auc_b, float(var_d)


def holm_adjust(pvals):
    pvals = np.asarray(pvals, dtype=float)
    adj = np.full(len(pvals), np.nan)
    valid = ~np.isnan(pvals)
    pv = pvals[valid]
    m = len(pv)
    order = np.argsort(pv)
    running = 0.0
    out = np.empty(m)
    for rank, i in enumerate(order):
        val = (m - rank) * pv[i]
        running = max(running, val)
        out[i] = min(1.0, running)
    adj[valid] = out
    return adj


def delong_full(y, pa, pb):
    """Two-sided DeLong test; returns auc_a, auc_b, delta, SE(delta), z, p."""
    auc_a, auc_b, var_d = delong_test(y, pa, pb)
    d = auc_a - auc_b
    if var_d <= 0:
        return auc_a, auc_b, d, 0.0, 0.0, 1.0
    se = float(np.sqrt(var_d))
    z = d / se
    p = float(2 * norm.sf(abs(z)))
    return auc_a, auc_b, d, se, z, p


def holm_family(pairs, key="p"):
    adj = holm_adjust([pr[key] for pr in pairs])
    for pr, a in zip(pairs, adj):
        pr["p_adj"] = float(a)
    return pairs


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def fmt_p(p):
    """Bracket p-text; guards underflow/zero from norm.sf at large |z|."""
    return "p<0.001" if p < 0.001 else f"p={p:.2g}"


def fmt_p_pair(p, p_adj):
    """'p=0.51, p_adj=1.0' bracket text; stars come from p_adj."""
    if p_adj is None:
        return fmt_p(p)
    a = "p_adj<0.001" if p_adj < 0.001 else f"p_adj={p_adj:.2g}"
    return f"{fmt_p(p)}, {a}"


# ── loading ───────────────────────────────────────────────────────────────
def model_id_of_record(r, path):
    """Authoritative id: model_key + config.hyperparameters.width; fallback:
    filename tag cv_results_<model_key>_w<N>_emb_*. Returns str or None."""
    mk = str(r.get("model_key", "")).strip()
    cfg = r.get("config") or {}
    hyp = cfg.get("hyperparameters") or {}
    w = hyp.get("width", cfg.get("width"))
    if mk and w is not None:
        try:
            return f"{mk}_w{int(w)}"
        except (TypeError, ValueError):
            pass
    m = MODEL_FILE_RE.search(Path(path).name)
    return m.group("mid") if m else None


def find_jsons(run_dirs):
    files = []
    for d in run_dirs:
        base = Path(d) if Path(d).is_absolute() else PROJECT_ROOT / d
        for pat in ("models/ffnn/cv_results_*.json", "cv_results_*.json"):
            files += sorted(base.glob(pat))
    # dedupe, keep order
    seen, uniq = set(), []
    for f in files:
        if str(f) not in seen:
            seen.add(str(f))
            uniq.append(f)
    return uniq


def load_model_json(path):
    with open(path) as fh:
        r = json.load(fh)
    mid = model_id_of_record(r, path)
    if mid is None:
        return None
    ovp = r.get("outer_val_predictions", {})
    folds = sorted(ovp.keys(), key=lambda x: int(x)) if isinstance(ovp, dict) \
        else list(range(len(ovp)))
    get = (lambda b: ovp[str(b)] if isinstance(ovp, dict) else ovp[b])
    y_parts, p_parts = [], []
    for b in folds:
        e = get(b)
        y_parts.append(np.asarray(e["y_true"], dtype=int))
        p_parts.append(np.asarray(e["y_prob"], dtype=float))
    ovm = r.get("outer_val_metrics", [])
    if isinstance(ovm, list) and len(ovm) == len(folds):
        fold_aucs = [float(m["auc_roc"]) for m in ovm]
    else:  # fallback: per-fold AUC from pooled vectors
        fold_aucs = [float(roc_auc_score(y_parts[i], p_parts[i]))
                     for i in range(len(folds))]
    cfg = r.get("config") or {}
    hyp = cfg.get("hyperparameters") or {}
    n_params = cfg.get("n_params", hyp.get("n_params", ""))
    return {
        "model_id": mid,
        "model_key": r.get("model_key", ""),
        "n_params": n_params,
        "y": np.concatenate(y_parts),
        "probs": np.concatenate(p_parts),
        "fold_aucs": fold_aucs,
        "fold_std": float(np.std(fold_aucs, ddof=1)) if len(fold_aucs) > 1 else 0.0,
        "timestamp": str(r.get("timestamp", "")),
        "file": str(path),
    }


# ── plotting helpers (padmode style, from 18_encodings_sweep_delong) ─────
def _padmode_brackets(ax, pairs, values, fontsize=7.5, stars_only=False):
    """pairs: [(x_a, x_b, p, p_adj), ...]. Widest span on top; text shows
    raw p + Holm p_adj, stars from p_adj. Fits under y=0.97 on the 0-1 axis."""
    if not pairs:
        return
    pairs = sorted(pairs, key=lambda t: -abs(t[1] - t[0]))
    y0 = max(values) * 1.08
    max_lvl = len(pairs)
    headroom = 0.97 - y0 - max(values) * 0.03
    step = (min(max(values) * 0.085, headroom / (max_lvl - 1 + 0.35))
            if max_lvl > 1 else max(values) * 0.085)
    if step < max(values) * 0.05:
        fontsize = 6.5
    for lvl, (xa, xb, p, p_adj) in enumerate(pairs):
        y_br = y0 + lvl * step
        ax.plot([xa, xa, xb, xb], [y_br * 0.985, y_br, y_br, y_br * 0.985],
                color="black", lw=0.9)
        txt = (stars(p_adj) if stars_only
               else f"{fmt_p_pair(p, p_adj)} ({stars(p_adj)})")
        ax.text((xa + xb) / 2, y_br + step * 0.12, txt,
                ha="center", va="bottom", fontsize=fontsize)


def main():
    ap = argparse.ArgumentParser(
        description="FFNN depth comparison (1 vs 2 layers @ fixed width): "
                    "pooled-OOF AUC bars + DeLong vs anchor")
    ap.add_argument("--anchor", required=True,
                    help="REQUIRED anchor model id, e.g. ffnn_simple_w512. No default — decided per run.")
    ap.add_argument("--models", nargs="*", default=list(DEFAULT_MODELS),
                    help="model ids to plot in order (default: ffnn_simple_w512 ffnn_2layer_w512)")
    ap.add_argument("--run-dirs", nargs="*", default=list(DEFAULT_RUN_DIRS),
                    help="campaign dirs holding cv_results JSONs (default: width + depth sweep dirs)")
    ap.add_argument("--runtag", default="ffnn_sweep/depth")
    ap.add_argument("--alpha", type=float, default=ALPHA)
    ap.add_argument("--data-label", default="flank5-rmdup-19mer flat (L*D)",
                    help="data variant label for title/caption (default: flank5-rmdup-19mer flat (L*D))")
    args = ap.parse_args()

    anchor = str(args.anchor).strip()
    files = find_jsons(args.run_dirs)
    print(f"Run dirs: {args.run_dirs}\nFound {len(files)} cv_results JSONs")
    if not files:
        raise SystemExit("No cv_results_*.json found under given run dirs.")

    # load + dedupe per model id, latest timestamp wins
    by_model = {}
    for f in files:
        try:
            rec = load_model_json(f)
        except (OSError, ValueError, KeyError) as e:
            print(f"  WARN: unreadable {f} ({e}) — skipped")
            continue
        if rec is None:
            print(f"  WARN: no model id in {f} — skipped")
            continue
        prev = by_model.get(rec["model_id"])
        if prev is None or rec["timestamp"] >= prev["timestamp"]:
            by_model[rec["model_id"]] = rec

    want = list(args.models)
    missing = [m for m in want if m not in by_model]
    present = [m for m in want if m in by_model]
    if missing:
        print(f"  WARN: missing models (plotted without them): {missing}")
    if not present:
        raise SystemExit(f"None of the requested models {want} found. "
                         f"Available: {sorted(by_model)}")
    if anchor not in by_model:
        raise SystemExit(f"--anchor {anchor} not among loaded models "
                         f"{sorted(by_model)} — check anchor spelling / run completeness.")

    # row-identity check: all models must share the same pooled y_true
    ref_y = by_model[present[0]]["y"]
    for m in present[1:]:
        ym = by_model[m]["y"]
        if len(ym) != len(ref_y) or not (ym == ref_y).all():
            raise SystemExit(
                f"Row-identity FAILED: model {m} y_true differs from {present[0]} "
                "(folds/labels differ — DeLong on pooled OOF invalid)")
    print(f"  row-identity OK: {len(ref_y)} pooled rows shared across {len(present)} models")
    y = ref_y

    # pooled OOF AUC per model (+ assert vs DeLong AUC)
    summary = []
    for m in present:
        rec = by_model[m]
        pooled = float(roc_auc_score(y, rec["probs"]))
        auc_d = delong_test(y, rec["probs"], rec["probs"])[0]
        assert abs(pooled - auc_d) < 1e-9, f"{m}: sklearn AUC != DeLong AUC"
        rec["pooled_auc"] = pooled
        summary.append(rec)
        print(f"  {rec['model_id']:<18} pooled AUC={pooled:.4f} "
              f"fold-std={rec['fold_std']:.4f} n_params={rec['n_params']}  {Path(rec['file']).name}")

    # ── DeLong family: each model vs anchor (delta = model − anchor) ──
    pa = by_model[anchor]["probs"]
    fam = []
    for m in present:
        if m == anchor:
            continue
        auc_m, auc_a, d, se, z, p = delong_full(y, by_model[m]["probs"], pa)
        fam.append(dict(model=m, anchor=anchor, name_a=m, name_b=anchor,
                        auc_a=auc_m, auc_b=auc_a, delta=d, se=se, z=z, p=p))
    holm_family(fam)
    nsig = sum(1 for pr in fam if pr["p_adj"] < args.alpha)
    print(f"\nvs-anchor family (anchor {anchor}): {len(fam)} pairs, "
          f"{nsig} significant (Holm, alpha={args.alpha})")
    for pr in fam:
        print(f"  {pr['model']} vs {anchor}: delta={pr['delta']:+.4f} "
              f"se={pr['se']:.5f} p={pr['p']:.3g} p_adj={pr['p_adj']:.3g} ({stars(pr['p_adj'])})")

    # ── all-pairs DeLong (delta = later − earlier in the --models order) ──
    allpairs = []
    for i, ma in enumerate(present):
        for mb in present[i + 1:]:
            auc_a, auc_b, _d, se, _z, p = delong_full(y, by_model[ma]["probs"], by_model[mb]["probs"])
            delta = auc_b - auc_a  # reported as later minus earlier in --models order
            z = float(delta / se) if se > 0 else 0.0
            allpairs.append(dict(model_a=ma, model_b=mb, name_a=ma, name_b=mb,
                                 auc_a=auc_a, auc_b=auc_b, delta=delta,
                                 se=se, z=z, p=p))
    holm_family(allpairs)
    print(f"all-pairs family: {len(allpairs)} pairs, "
          f"{sum(1 for pr in allpairs if pr['p_adj'] < args.alpha)} significant (Holm)")

    # ── figure ──
    run_dir = PROJECT_ROOT / "runs" / args.runtag
    plots_dir = run_dir / "plots"
    results_dir = run_dir / "results"
    plots_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    xs = list(range(len(present)))
    m_to_x = {m: x for x, m in enumerate(present)}
    vals = [by_model[m]["pooled_auc"] for m in present]
    errs = [by_model[m]["fold_std"] for m in present]
    labels = [f"{m}\n(anchor)" if m == anchor else m for m in present]

    fig, ax = plt.subplots(figsize=(max(9, len(present) * 1.1), 5.8))
    edge_widths = [2.0 if m == anchor else 0.6 for m in present]
    for x, v, e, ew in zip(xs, vals, errs, edge_widths):
        ax.bar(x, v, yerr=e, capsize=3, width=0.62, color=C_ESMC,
               edgecolor="black", linewidth=ew)
    for x, v, e in zip(xs, vals, errs):
        ax.text(x, v + e + 0.006, f"{v:.3f}", ha="center", fontsize=8, fontweight="bold")

    pairs = []
    for pr in fam:
        if pr["p_adj"] >= args.alpha:
            continue
        xa, xb = sorted((m_to_x[pr["model"]], m_to_x[anchor]))
        pairs.append((xa, xb, pr["p"], pr["p_adj"]))
    _padmode_brackets(ax, pairs, vals)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("AUC-ROC (pooled OOF; error bars = outer-fold std)")
    ax.set_ylim(0, 1.0)  # user spec: y-axis starts at 0
    ax.axhline(0.5, color="gray", lw=0.8, ls=":")
    ax.grid(axis="y", alpha=0.3)
    ax.set_title(f"FFNN depth comparison ({args.data_label}, anchor {anchor})",
                 fontsize=12)
    fig.tight_layout()
    png = plots_dir / "ffnn_depth_auc.png"
    fig.savefig(png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {png}")

    # ── CSV/TSV outputs ──
    bar_csv = plots_dir / "ffnn_depth_auc.csv"
    with open(bar_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["model_id", "model_key", "pooled_auc",
                                           "fold_std", "n_params", "anchor", "file"])
        w.writeheader()
        for m in present:
            rec = by_model[m]
            w.writerow({"model_id": m, "model_key": rec["model_key"],
                        "pooled_auc": f"{rec['pooled_auc']:.6f}",
                        "fold_std": f"{rec['fold_std']:.6f}",
                        "n_params": rec["n_params"],
                        "anchor": str(m == anchor), "file": Path(rec["file"]).name})
    print(f"  wrote {bar_csv}")

    summ_csv = results_dir / "ffnn_depth_summary.csv"
    with open(summ_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["model_id", "model_key", "pooled_auc", "fold_std",
                                            "fold_aucs", "n_rows", "n_params", "file"])
        w.writeheader()
        for m in present:
            rec = by_model[m]
            w.writerow({"model_id": m, "model_key": rec["model_key"],
                        "pooled_auc": f"{rec['pooled_auc']:.6f}",
                        "fold_std": f"{rec['fold_std']:.6f}",
                        "fold_aucs": ";".join(f"{a:.6f}" for a in rec["fold_aucs"]),
                        "n_rows": len(y), "n_params": rec["n_params"],
                        "file": Path(rec["file"]).name})
    print(f"  wrote {summ_csv}")

    stats_tsv = results_dir / "ffnn_depth_delong_stats.tsv"
    with open(stats_tsv, "w", newline="") as fh:
        fields = ["family", "model", "anchor", "name_a", "name_b",
                  "auc_a", "auc_b", "delta", "se", "z", "p", "p_adj", "significant"]
        w = csv.DictWriter(fh, fieldnames=fields, delimiter="\t")
        w.writeheader()
        for pr in fam:
            w.writerow({"family": "vs_anchor", "model": pr["model"], "anchor": pr["anchor"],
                        "name_a": pr["name_a"], "name_b": pr["name_b"],
                        "auc_a": f"{pr['auc_a']:.6f}", "auc_b": f"{pr['auc_b']:.6f}",
                        "delta": f"{pr['delta']:+.6f}", "se": f"{pr['se']:.6f}",
                        "z": f"{pr['z']:.4f}", "p": f"{pr['p']:.3e}",
                        "p_adj": f"{pr['p_adj']:.3e}",
                        "significant": str(pr["p_adj"] < args.alpha)})
    print(f"  wrote {stats_tsv}")

    ap_tsv = results_dir / "ffnn_depth_delong_allpairs.tsv"
    with open(ap_tsv, "w", newline="") as fh:
        fields = ["family", "model_a", "model_b", "name_a", "name_b",
                  "auc_a", "auc_b", "delta", "se", "z", "p", "p_adj", "significant"]
        w = csv.DictWriter(fh, fieldnames=fields, delimiter="\t")
        w.writeheader()
        for pr in allpairs:
            w.writerow({"family": "allpairs", "model_a": pr["model_a"], "model_b": pr["model_b"],
                        "name_a": pr["name_a"], "name_b": pr["name_b"],
                        "auc_a": f"{pr['auc_a']:.6f}", "auc_b": f"{pr['auc_b']:.6f}",
                        "delta": f"{pr['delta']:+.6f}", "se": f"{pr['se']:.6f}",
                        "z": f"{pr['z']:.4f}", "p": f"{pr['p']:.3e}",
                        "p_adj": f"{pr['p_adj']:.3e}",
                        "significant": str(pr["p_adj"] < args.alpha)})
    print(f"  wrote {ap_tsv}")

    cap = (f"FFNN depth comparison ({', '.join(present)}) on {args.data_label} "
           "(ESM-C-300M, raw flatten, no pooling). Bars: pooled out-of-fold "
           "AUC over 6 outer buckets (same vector DeLong tests); error bars: "
           "std of the 6 outer-fold AUCs. Brackets: paired DeLong vs anchor "
           f"{anchor} (Holm-adjusted, significant pairs only). "
           "y-axis 0-1; chance = 0.5. Ignores F1/MCC (fixed 0.5 threshold).")
    print("\n" + "=" * 60 + "\n  CAPTION (paste below the figure):\n" + "=" * 60)
    print(cap)
    print("=" * 60)


if __name__ == "__main__":
    main()
