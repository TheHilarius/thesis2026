#!/usr/bin/env python3
"""55_embedding_scale_tuning_bars.py — the two 300M-vs-6B thesis figures.

Figure 1 (scale): untuned arms, fully nested CV, 300M vs 6B per model.
  Bars: XGB blosum50 (gray baseline) + pairs per model — XGB dimselect
  (300M N=643 vs 6B N=1437), FFNN raw, CNN raw. DeLong brackets ONLY
  within each 300M-vs-6B pair (user spec: no cross-model tests), Holm
  across the 3-pair family.

Figure 2 (tuning): 6B arms, untuned vs tuned, fully nested.
  Bars: XGB blosum50 (gray baseline) + untuned/tuned pairs — XGB dimselect
  (registry defaults vs optuna full-space winner), FFNN raw (flat-search
  config vs per-outer optuna winners), CNN raw (same). DeLong brackets
  only within each untuned-vs-tuned pair, Holm across the 3-pair family.

House style of 39/50-54: bar height = pooled OOF AUC over the 6 outer
buckets (the same vector the DeLong tests), error bars = std of the 6
outer-fold AUCs; fold mean±std reported alongside in the summary CSV.
Row-identity is asserted across ALL bars of a figure (45,278 rows).

Inputs (all nested-CV, all flank5_rmdup rows + h6_pepcut1 folds):
  blosum50  : runs/r19_rmdup/h6/models/flat/cv_results_xgb_blosum50_flat_20261114_004521.json
  xgb 300M  : runs/dimselect_flank5_6b_rmdup_h6/models/dimselect/cv_results_xgb_emb_esmc300m_win_padtoken_dimselect_top643_xgb_20261119_072349.json
  xgb 6B    : runs/dimselect_flank5_6b_rmdup_h6/models/dimselect/cv_results_xgb_emb_esmc6b_win_padtoken_dimselect_top1437_xgb_20261118_212628.json
  xgb 6B tuned (NEW run)    : runs/xgb_6b_dimselect1437_tuned_nested/models/dimselect/cv_results_*.json
  ffnn 300M + 6B            : runs/embedding_compare_6b/<key>/models/*/cv_results_*.json
  cnn 300M (round-2 champ)  : runs/cnn_sweep/nested_final/models/cnn/cv_results_*.json
  cnn 6B (round-2 champ)    : runs/embedding_compare_6b/cnn_6b_r2/models/cnn/cv_results_*.json
  ffnn/cnn 6B tuned (NEW)   : runs/<m>_optuna_emb_esmc6b_win_padtoken/refit_predictions.json
                                (patched 06e/05e --refit dump; run
                                 src/run/run_6b_refit_dump_slurm.sh first)

Outputs (runs/embedding_compare_6b/{plots,results}):
  plots/fig1_scale_bars.png + .csv      plots/fig2_tuning_bars.png + .csv
  results/fig1_scale_summary.csv        results/fig2_tuning_summary.csv
  results/fig1_scale_delong.tsv         results/fig2_tuning_delong.tsv
  captions printed to stdout.

Usage:
    python src/investigation/55_embedding_scale_tuning_bars.py            # both
    python src/investigation/55_embedding_scale_tuning_bars.py --figure scale
"""

import argparse
import csv
import glob
import json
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
# House colors (Dec 17, user spec): 300M = the thesis salmon red (#EE6677,
# ESM-C convention used elsewhere); 6B = darker salmon (#B24C59, same hue
# ~75% brightness); tuned/optuna arm = blue (#4477AA, Paul Tol). Baseline
# stays gray.
C_GRAY, C_300M, C_6B, C_TUNED = "#999999", "#EE6677", "#B24C59", "#4477AA"
DATA_LABEL = "flank5_rmdup rows, h6_pepcut1 folds, N=45,278, nested 6x5=30"

BLOSUM = "runs/r19_rmdup/h6/models/flat/cv_results_xgb_blosum50_flat_20261114_004521.json"
XGB300 = ("runs/dimselect_flank5_6b_rmdup_h6/models/dimselect/"
          "cv_results_xgb_emb_esmc300m_win_padtoken_dimselect_top643_xgb_20261119_072349.json")
XGB6B_UNTUNED = ("runs/dimselect_flank5_6b_rmdup_h6/models/dimselect/"
                 "cv_results_xgb_emb_esmc6b_win_padtoken_dimselect_top1437_xgb_20261118_212628.json")
XGB6B_TUNED_GLOB = "runs/xgb_6b_dimselect1437_tuned_nested/models/dimselect/cv_results_*.json"
FFNN300_GLOB = "runs/embedding_compare_6b/ffnn_300m/models/*/cv_results_*.json"
FFNN6B_GLOB = "runs/embedding_compare_6b/ffnn_6b/models/*/cv_results_*.json"
# CNN arm = round-2 locked champion (Dec 17): cnn_simple_k19 c128 +
# dropout 0.2 + pool meanmax + lr 3e-4 + bs256. Supersedes the Dec-9
# old-spec nested runs (archived as spec-sensitivity records).
CNN300_GLOB = "runs/cnn_sweep/nested_final/models/cnn/cv_results_*.json"
CNN6B_GLOB = "runs/embedding_compare_6b/cnn_6b_r2/models/cnn/cv_results_*.json"
FFNN6B_TUNED = "runs/ffnn_optuna_emb_esmc6b_win_padtoken/refit_predictions.json"
CNN6B_TUNED = "runs/cnn_optuna_emb_esmc6b_win_padtoken/refit_predictions.json"


# ── stats (verbatim from 54_ffnn_batch_performance / 39 / 18 / 15) ─────────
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


def delong_full(y, pa, pb):
    auc_a, auc_b, var_d = delong_test(y, pa, pb)
    d = auc_a - auc_b
    if var_d <= 0:
        return auc_a, auc_b, d, 0.0, 0.0, 1.0
    se = float(np.sqrt(var_d))
    z = d / se
    p = float(2 * norm.sf(abs(z)))
    return auc_a, auc_b, d, se, z, p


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


def holm_family(pairs):
    adj = holm_adjust([pr["p"] for pr in pairs])
    for pr, a in zip(pairs, adj):
        pr["p_adj"] = float(a)
    return pairs


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"


def fmt_p(p):
    return "p<0.001" if p < 0.001 else f"p={p:.2g}"


def fmt_p_pair(p, p_adj):
    a = "p_adj<0.001" if p_adj < 0.001 else f"p_adj={p_adj:.2g}"
    return f"{fmt_p(p)}, {a}"


def brackets(ax, pairs, values, fontsize=7.5):
    """pairs: [(x_a, x_b, p, p_adj), ...] widest on top; fits under y=0.97."""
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
        ax.text((xa + xb) / 2, y_br + step * 0.12,
                f"{fmt_p_pair(p, p_adj)} ({stars(p_adj)})",
                ha="center", va="bottom", fontsize=fontsize)


# ── loading ────────────────────────────────────────────────────────────────
def latest(pattern):
    files = sorted(glob.glob(str(PROJECT_ROOT / pattern)))
    return files[-1] if files else None


def _pooled_from_ovp(ovp):
    ys, ps = [], []
    if isinstance(ovp, dict):
        for b in sorted(ovp, key=lambda x: int(x)):
            e = ovp[b]
            ys.append(np.asarray(e["y_true"], dtype=int))
            ps.append(np.asarray(e["y_prob"], dtype=float))
    else:
        for e in ovp:
            ys.append(np.asarray(e["y_true"], dtype=int))
            ps.append(np.asarray(e["y_prob"], dtype=float))
    return ys, ps


def load_cv_json(path, tag):
    with open(path) as fh:
        r = json.load(fh)
    ys, ps = _pooled_from_ovp(r.get("outer_val_predictions") or {})
    ovm = r.get("outer_val_metrics") or []
    if isinstance(ovm, list) and len(ovm) == len(ys) and \
            all("auc_roc" in m for m in ovm):
        fold_aucs = [float(m["auc_roc"]) for m in ovm]
    else:
        fold_aucs = [float(roc_auc_score(ys[i], ps[i])) for i in range(len(ys))]
    return {"tag": tag, "y": np.concatenate(ys), "probs": np.concatenate(ps),
            "fold_aucs": fold_aucs,
            "fold_std": float(np.std(fold_aucs, ddof=1)),
            "file": str(path)}


def load_refit_json(path, tag):
    with open(path) as fh:
        r = json.load(fh)
    ys, ps = _pooled_from_ovp(r.get("per_outer") or {})
    fold_aucs = [float(roc_auc_score(ys[i], ps[i])) for i in range(len(ys))]
    rec = {"tag": tag, "y": np.concatenate(ys), "probs": np.concatenate(ps),
           "fold_aucs": fold_aucs,
           "fold_std": float(np.std(fold_aucs, ddof=1)),
           "file": str(path)}
    # cross-check vs the (backup-able) nested_summary seed-mean headline
    summ_path = Path(path).parent / "nested_summary.json"
    if summ_path.exists():
        with open(summ_path) as fh:
            s = json.load(fh)
        drift = abs(np.mean(fold_aucs) - float(s.get("outer_auc_mean", np.nan)))
        flag = " (WARN drift>0.003 vs nested_summary)" if drift > 0.003 else ""
        print(f"  {tag}: ensemble fold-mean {np.mean(fold_aucs):.4f} vs "
              f"nested_summary {s.get('outer_auc_mean', float('nan')):.4f}{flag}")
    return rec


PENDING = {}   # tag -> glob pattern for bars whose run has not landed yet


def resolve(required, allow_missing=False):
    """required: list of (tag, pattern, loader). Strict mode fails with the
    run to do; --placeholders records missing bars in PENDING for ghost bars."""
    out, missing = {}, []
    for tag, pattern, loader in required:
        f = latest(pattern)
        if not f:
            missing.append((tag, pattern))
            continue
        out[tag] = loader(PROJECT_ROOT / f if not Path(f).is_absolute() else f, tag)
    if missing:
        for tag, pattern in missing:
            print(f"  {'PENDING' if allow_missing else 'MISSING'} [{tag}]: {pattern}")
        if allow_missing:
            PENDING.update(dict(missing))
        else:
            raise SystemExit(
                "\nMissing bars above — run the pending jobs first:\n"
                "  XGB tuned : bash src/run/run_xgb_6b_tuned_slurm.sh --submit\n"
                "  refit dump: bash src/run/run_6b_refit_dump_slurm.sh --submit\n"
                "or rerun with --placeholders for interim ghost bars.")
    return out


# ── figure engine ──────────────────────────────────────────────────────────
def figure(bars, pair_keys, png, csv_out, summary_csv, delong_tsv, title, caption):
    """bars: [(tag, label, color)]; pair_keys: [(a, b), ...] DeLong pairs.
    Tags recorded in PENDING render as clearly-marked ghost bars (hatched,
    '?', '(pending)' label, excluded from row-identity/DeLong)."""
    present = [t for t, _l, _c in bars if BAR.get(t) is not None]
    ref_y = None
    for t, _l, _c in bars:
        rec = BAR.get(t)
        if rec is None:
            continue
        if ref_y is None:
            ref_y = rec["y"]
        if len(rec["y"]) != len(ref_y) or not (rec["y"] == ref_y).all():
            raise SystemExit(f"Row-identity FAILED at {t} — DeLong invalid")
    y = ref_y
    print(f"  row-identity OK: {len(y)} pooled rows shared across "
          f"{len(present)}/{len(bars)} bars")

    xs = [i * 1.0 for i in range(len(bars))]
    vals = [float(roc_auc_score(y, BAR[t]["probs"])) if BAR.get(t) is not None
            else np.nan for t, _l, _c in bars]
    for (t, _l, _c), v in zip(bars, vals):
        if BAR.get(t) is None:
            print(f"  {t:<14} PENDING (placeholder bar) <- {PENDING.get(t, '?')}")
            continue
        # DeLong AUC must equal sklearn pooled AUC (proven invariant)
        auc_d = delong_test(y, BAR[t]["probs"], BAR[t]["probs"])[0]
        assert abs(v - auc_d) < 1e-9, f"{t}: sklearn AUC != DeLong AUC"
        BAR[t]["pooled_auc"] = v
        BAR[t]["fold_mean"] = float(np.mean(BAR[t]["fold_aucs"]))
        print(f"  {t:<14} pooled={v:.4f} fold {BAR[t]['fold_mean']:.4f}"
              f"±{BAR[t]['fold_std']:.4f}  {Path(BAR[t]['file']).name}")

    fam = []
    for a, b in pair_keys:
        if BAR.get(a) is None or BAR.get(b) is None:
            print(f"  pair {a} vs {b}: PENDING (skipped from DeLong)")
            continue
        auc_a, auc_b, d, se, z, p = delong_full(y, BAR[a]["probs"], BAR[b]["probs"])
        fam.append(dict(a=a, b=b, name_a=a, name_b=b, auc_a=auc_a, auc_b=auc_b,
                        delta=d, se=se, z=z, p=p))
    holm_family(fam)
    nsig = sum(1 for pr in fam if pr["p_adj"] < ALPHA)
    print(f"  pair family: {len(fam)} pairs, {nsig} significant (Holm, alpha={ALPHA})")
    for pr in fam:
        print(f"    {pr['a']} vs {pr['b']}: delta={pr['delta']:+.4f} "
              f"p={pr['p']:.3g} p_adj={pr['p_adj']:.3g} ({stars(pr['p_adj'])})")

    tag_to_x = {t: x for x, (t, _l, _c) in zip(xs, bars)}
    errs = [BAR[t]["fold_std"] if BAR.get(t) is not None else 0.0
            for t, _l, _c in bars]
    fig, ax = plt.subplots(figsize=(max(9, len(bars) * 1.35), 5.8))
    for x, (t, _l, c), v, e in zip(xs, bars, vals, errs):
        if BAR.get(t) is None:
            # clearly-marked placeholder: hatched ghost at chance level
            ax.bar(x, 0.5, width=0.62, facecolor="white", edgecolor="gray",
                   hatch="///", linewidth=0.9, linestyle="dashed")
            ax.text(x, 0.515, "?", ha="center", va="bottom", fontsize=11,
                    fontweight="bold", color="gray")
            continue
        ax.bar(x, v, yerr=e, capsize=3, width=0.62, color=c,
               edgecolor="black", linewidth=0.6)
        ax.text(x, v + e + 0.006, f"{v:.3f}", ha="center", fontsize=8,
                fontweight="bold")
    # visual separation after the baseline bar and between model groups
    for divider in range(1, len(bars) - 1, 2):
        ax.axvline(divider + 0.5, color="lightgray", lw=0.8, ls=":")
    sig = [(tag_to_x[pr["a"]], tag_to_x[pr["b"]], pr["p"], pr["p_adj"])
           for pr in fam if pr["p_adj"] < ALPHA]
    pres_vals = [v for v in vals if not np.isnan(v)]
    brackets(ax, sig, pres_vals)
    ax.set_xticks(xs)
    ax.set_xticklabels(
        [l + ("\n(pending)" if BAR.get(t) is None else "") for t, l, _c in bars],
        fontsize=8)
    ax.set_ylabel("AUC-ROC (pooled OOF; error bars = outer-fold std)")
    ax.set_ylim(0, 1.0)
    ax.axhline(0.5, color="gray", lw=0.8, ls=":")
    ax.grid(axis="y", alpha=0.3)
    ax.set_title(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {png}")

    with open(csv_out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["tag", "pooled_auc", "fold_mean",
                                           "fold_std", "file"])
        w.writeheader()
        for t, _l, _c in bars:
            if BAR.get(t) is None:
                w.writerow({"tag": t, "pooled_auc": "PENDING", "fold_mean": "",
                            "fold_std": "", "file": PENDING.get(t, "?")})
                continue
            w.writerow({"tag": t,
                        "pooled_auc": f"{BAR[t]['pooled_auc']:.6f}",
                        "fold_mean": f"{BAR[t]['fold_mean']:.6f}",
                        "fold_std": f"{BAR[t]['fold_std']:.6f}",
                        "file": Path(BAR[t]["file"]).name})
    with open(summary_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["tag", "pooled_auc", "fold_mean",
                                           "fold_std", "fold_aucs", "n_rows",
                                           "file"])
        w.writeheader()
        for t, _l, _c in bars:
            if BAR.get(t) is None:
                w.writerow({"tag": t, "pooled_auc": "PENDING", "fold_mean": "",
                            "fold_std": "", "fold_aucs": "", "n_rows": "",
                            "file": PENDING.get(t, "?")})
                continue
            w.writerow({"tag": t,
                        "pooled_auc": f"{BAR[t]['pooled_auc']:.6f}",
                        "fold_mean": f"{BAR[t]['fold_mean']:.6f}",
                        "fold_std": f"{BAR[t]['fold_std']:.6f}",
                        "fold_aucs": ";".join(f"{a:.6f}" for a in BAR[t]["fold_aucs"]),
                        "n_rows": len(y), "file": Path(BAR[t]["file"]).name})
    with open(delong_tsv, "w", newline="") as fh:
        fields = ["family", "bar_a", "bar_b", "auc_a", "auc_b", "delta", "se",
                  "z", "p", "p_adj", "significant"]
        w = csv.DictWriter(fh, fieldnames=fields, delimiter="\t")
        w.writeheader()
        for pr in fam:
            w.writerow({"family": "pairwise_holm", "bar_a": pr["a"], "bar_b": pr["b"],
                        "auc_a": f"{pr['auc_a']:.6f}", "auc_b": f"{pr['auc_b']:.6f}",
                        "delta": f"{pr['delta']:+.6f}", "se": f"{pr['se']:.6f}",
                        "z": f"{pr['z']:.4f}", "p": f"{pr['p']:.3e}",
                        "p_adj": f"{pr['p_adj']:.3e}",
                        "significant": str(pr["p_adj"] < ALPHA)})
    print(f"  wrote {csv_out}\n  wrote {summary_csv}\n  wrote {delong_tsv}")
    if any(BAR.get(t) is None for t, _l, _c in bars):
        caption += ("\nPLACEHOLDER NOTE: hatched ghost bars marked '?/(pending)' "
                    "await their runs — rerun WITHOUT --placeholders once the "
                    "jobs land for the final figure.")
    print("\n" + "=" * 60 + "\n  CAPTION (paste below the figure):\n" + "=" * 60)
    print(caption)
    print("=" * 60)


BAR = {}
MAIN = {}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="300M-vs-6B scale + tuning figures")
    ap.add_argument("--figure", choices=["both", "scale", "tuning"], default="both")
    ap.add_argument("--placeholders", action="store_true",
                    help="draw clearly-marked ghost bars for runs not finished "
                         "yet (hatched, '?', no DeLong); default: fail "
                         "listing what is missing")
    args = ap.parse_args()

    if args.figure in ("both", "scale"):
        print("== loading figure 1 (scale) bars ==")
        req = [("blosum", BLOSUM, load_cv_json),
               ("xgb300", XGB300, load_cv_json),
               ("xgb6b_unt", XGB6B_UNTUNED, load_cv_json),
               ("ffnn300", FFNN300_GLOB, load_cv_json),
               ("ffnn6b_unt", FFNN6B_GLOB, load_cv_json),
               ("cnn300", CNN300_GLOB, load_cv_json),
               ("cnn6b_unt", CNN6B_GLOB, load_cv_json)]
        BAR.update(resolve(req, allow_missing=args.placeholders))
        MAIN["scale"] = dict(
            bars=[("blosum", "XGB blosum50\n(baseline)", C_GRAY),
                  ("xgb300", "XGB dimselect\n300M (N=643)", C_300M),
                  ("xgb6b_unt", "XGB dimselect\n6B (N=1437)", C_6B),
                  ("ffnn300", "FFNN raw\n300M", C_300M),
                  ("ffnn6b_unt", "FFNN raw\n6B", C_6B),
                  ("cnn300", "CNN raw\n300M", C_300M),
                  ("cnn6b_unt", "CNN raw\n6B", C_6B)],
            pair_keys=[("xgb300", "xgb6b_unt"), ("ffnn300", "ffnn6b_unt"),
                       ("cnn300", "cnn6b_unt")],
            png="fig1_scale_bars.png", title="Untuned: 300M vs 6B")

    if args.figure in ("both", "tuning"):
        print("== loading figure 2 (tuning) bars ==")
        req = [("blosum", BLOSUM, load_cv_json),
               ("xgb6b_unt", XGB6B_UNTUNED, load_cv_json),
               ("xgb6b_tun", XGB6B_TUNED_GLOB, load_cv_json),
               ("ffnn6b_unt", FFNN6B_GLOB, load_cv_json),
               ("ffnn6b_tun", FFNN6B_TUNED, load_refit_json),
               ("cnn6b_unt", CNN6B_GLOB, load_cv_json),
               ("cnn6b_tun", CNN6B_TUNED, load_refit_json)]
        BAR.update(resolve(req, allow_missing=args.placeholders))
        MAIN["tuning"] = dict(
            bars=[("blosum", "XGB blosum50\n(baseline)", C_GRAY),
                  ("xgb6b_unt", "XGB dimselect\nuntuned", C_6B),
                  ("xgb6b_tun", "XGB dimselect\ntuned", C_TUNED),
                  ("ffnn6b_unt", "FFNN raw\nuntuned", C_6B),
                  ("ffnn6b_tun", "FFNN raw\ntuned", C_TUNED),
                  ("cnn6b_unt", "CNN raw\nuntuned", C_6B),
                  ("cnn6b_tun", "CNN raw\ntuned", C_TUNED)],
            pair_keys=[("xgb6b_unt", "xgb6b_tun"), ("ffnn6b_unt", "ffnn6b_tun"),
                       ("cnn6b_unt", "cnn6b_tun")],
            png="fig2_tuning_bars.png", title="6B: untuned vs tuned")

    plots_dir = PROJECT_ROOT / "runs" / "embedding_compare_6b" / "plots"
    results_dir = PROJECT_ROOT / "runs" / "embedding_compare_6b" / "results"
    plots_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    if args.figure in ("both", "scale"):
        print("\n== figure 1 (scale) ==")
        m = MAIN["scale"]
        figure(m["bars"], m["pair_keys"], plots_dir / m["png"],
               plots_dir / "fig1_scale_bars.csv",
               results_dir / "fig1_scale_summary.csv",
               results_dir / "fig1_scale_delong.tsv", m["title"],
               "Untuned models, fully nested CV (6 outer x 5 inner = 30 models; "
               "outer-test = 5-inner average). Bars: pooled out-of-fold AUC over "
               "the 6 outer buckets (the same vectors the DeLong tests); error "
               "bars: std of the 6 outer-fold AUCs. Gray: XGB blosum50 handcrafted "
               "baseline (defaults). Pairs (Holm-corrected paired DeLong on pooled "
               "predictions, significant pairs bracketed only): same model 300M vs "
               "6B. XGB arm: supervised dimselect top-N raw dims (300M N=643, 6B "
               "N=1437 pinned default); FFNN w512/lr1e-4/dp0.5/bs512 and CNN "
               "k19/c128/dp0.2/pool-meanmax/lr3e-4/bs256 (round-2 locked champion) "
               "carry the flat-grid-search configs as-is. y-axis 0-1; chance 0.5.")

    if args.figure in ("both", "tuning"):
        print("\n== figure 2 (tuning) ==")
        m = MAIN["tuning"]
        figure(m["bars"], m["pair_keys"], plots_dir / m["png"],
               plots_dir / "fig2_tuning_bars.csv",
               results_dir / "fig2_tuning_summary.csv",
               results_dir / "fig2_tuning_delong.tsv", m["title"],
               "6B models, fully nested: untuned vs tuned. XGB untuned = registry "
               "defaults on dimselect N=1437; XGB tuned = optuna full-space winner "
               "(md 5, lr 0.054, 419 trees). FFNN untuned = flat-search config "
               "(w512/lr1e-4/dp0.5/bs512) on raw 6B windows; CNN untuned = "
               "round-2 locked champion (k19/c128/dp0.2/pool-meanmax/lr3e-4/bs256) "
               "on raw 6B windows; tuned = per-outer optuna winners, 3-seed refits "
               "on full outer-train scored on the untouched outer bucket "
               "(bar = pooled ensemble of the 3-seed-averaged predictions). Gray: "
               "XGB blosum50 baseline. Brackets: Holm-corrected paired DeLong on "
               "pooled predictions, within each untuned-vs-tuned pair only. "
               "y-axis 0-1; chance 0.5.")

    print("\nDone.")
