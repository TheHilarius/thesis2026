#!/usr/bin/env python3
"""55_cnn_dropout_performance.py — 1-layer CNN dropout sweep at the champion config.

Round-2 of the CNN campaign: dropout (post-ReLU, pre-pool) swept at the
standing champion config — cnn_simple k19 @ c128, 05a defaults (GAP mean,
lr 1e-3, bs 256). Bars: dp0.0 (reference), dp0.2, dp0.5 (one decimal).

  * REFERENCE = dp0.0, the standing default, re-run in this campaign with
    the same per-fold seeds (subdir dp0.0). Grey/hatched bar labelled
    "reference: dropout 0.0 (default)"; it carries the champion styling
    (bold edge) UNLESS a swept dropout significantly beats it — the bold
    edge is data-driven and moves to a significant beater only.
  * DeLong family = each swept dp vs the reference (Holm over the family);
    brackets ALWAYS drawn (bold black + stars when significant, light gray
    with p_adj printed when ns — an all-ns family stays visible). Best
    non-ref bar gets a "highest swept, ns" annotation when nothing beats
    the reference significantly.
  * Reproduction context: dp0.0 is a same-seeds rerun of the channel-sweep
    c128 champion — its pooled AUC vs the original run's pooled AUC is the
    fold-level GPU-nondeterminism reproduction delta (printed + caption).
  * Titles/labels are DATA-DRIVEN (kernel + channels read from the JSONs;
    dropout from config.hyperparameters.dropout, cross-checked against the
    dp{X} subdir tag).

Inputs: cv_results_*.json under --run-dirs, one per dp value, located at
dp*/models/cnn/ (or models/cnn/). Latest timestamp wins per dp.

Outputs (default --runtag cnn_dropout):
    runs/<runtag>/plots/cnn_dropout_auc.png            (bars + always-drawn brackets)
    runs/<runtag>/plots/cnn_dropout_auc.csv            (bar values)
    runs/<runtag>/plots/cnn_dropout_auc_caption.txt    (caption; house convention: outside)
    runs/<runtag>/results/cnn_dropout_summary.csv      (incl. dp tag cross-check columns)
    runs/<runtag>/results/cnn_dropout_delong_stats.tsv (vs-reference family, Holm)
    runs/<runtag>/results/cnn_dropout_delong_allpairs.tsv

Usage (repo root):
    python src/investigation/55_cnn_dropout_performance.py \\
        --run-dirs runs/cnn_sweep/dropout --runtag cnn_sweep/dropout \\
        --data-label "flank5 rmdup h6_pepcut1, flat 6-fold, 30/5, perfold"

Stats code copied verbatim from 35_cnn_kernel_performance.py (which copied
it from 18_encodings_sweep_delong.py — whose import chain is broken
upstream). Bracket helper mirrors 37's _champion_brackets (user review #2:
always draw the family).
"""

import argparse
import csv
import glob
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
C_REF = "#B0B0B0"   # grey hatched reference bar

DP_DIR_RE = re.compile(r"dp(\d+(?:\.\d+)?)")
DEFAULT_ORIG_GLOB = ("runs/cnn_sweep/channels/models/cnn/"
                     "cv_results_cnn_simple_k19_c128_*.json")


def dp_str(v):
    """0.0 -> 'dp0.0' (sweep values are one-decimal)."""
    return f"dp{v:.1f}"


# ── stats (inlined from 35_cnn_kernel_performance — proven code) ──────────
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
    if p_adj is None:
        return fmt_p(p)
    a = "p_adj<0.001" if p_adj < 0.001 else f"p_adj={p_adj:.2g}"
    return f"{fmt_p(p)}, {a}"


# ── loading ───────────────────────────────────────────────────────────────
def _float_or_none(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _int_or_none(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def find_jsons(run_dirs):
    files = []
    for d in run_dirs:
        base = Path(d) if Path(d).is_absolute() else PROJECT_ROOT / d
        for pat in ("dp*/models/cnn/cv_results_*.json", "dp*/models/*/cv_results_*.json",
                    "models/cnn/cv_results_*.json", "models/*/cv_results_*.json"):
            files += sorted(base.glob(pat))
    seen, uniq = set(), []
    for f in files:
        if str(f) not in seen:
            seen.add(str(f))
            uniq.append(f)
    return uniq


def _pool_vectors(r):
    """Shared pooled-OOF loader: y, probs, fold_aucs from one JSON."""
    ovp = r.get("outer_val_predictions", {})
    folds = sorted(ovp.keys(), key=lambda x: int(x)) if isinstance(ovp, dict) \
        else list(range(len(ovp)))
    get = (lambda b: ovp[str(b)] if isinstance(ovp, dict) else ovp[b])
    y_parts, p_parts, fold_aucs = [], [], []
    ovm = r.get("outer_val_metrics", [])
    for b in folds:
        e = get(b)
        y_parts.append(np.asarray(e["y_true"], dtype=int))
        p_parts.append(np.asarray(e["y_prob"], dtype=float))
    if isinstance(ovm, list) and len(ovm) == len(folds):
        fold_aucs = [float(m["auc_roc"]) for m in ovm]
    else:
        from sklearn.metrics import roc_auc_score as _auc
        fold_aucs = [float(_auc(y_parts[i], p_parts[i])) for i in range(len(folds))]
    return (np.concatenate(y_parts), np.concatenate(p_parts), fold_aucs)


def load_dropout_json(path):
    """One dp-sweep JSON -> record keyed by dropout; None if no dp found.
    Authoritative dp = config.hyperparameters.dropout (fallback:
    dropout_override); subdir tag dp{X} recorded for cross-check."""
    with open(path) as fh:
        r = json.load(fh)
    cfg = r.get("config") or {}
    hyp = cfg.get("hyperparameters") or {}
    dp = _float_or_none(hyp.get("dropout", hyp.get("dropout_override", cfg.get("dropout"))))
    m = DP_DIR_RE.search(str(path))
    dp_tag = _float_or_none(m.group(1)) if m else None
    if dp is None and dp_tag is None:
        return None
    if dp is None:
        dp = dp_tag  # filename/subdir fallback only
    y, probs, fold_aucs = _pool_vectors(r)
    n_params = cfg.get("n_params", hyp.get("n_params", ""))
    return {
        "dp": float(dp),
        "dp_tag": dp_tag,
        "tag_ok": (dp_tag is None) or (abs(dp_tag - dp) < 1e-9),
        "kernel": _int_or_none(hyp.get("kernel", cfg.get("kernel"))),
        "channels": _int_or_none(hyp.get("channels", cfg.get("channels"))),
        "model_key": r.get("model_key", ""),
        "n_params": n_params,
        "y": y, "probs": probs, "fold_aucs": fold_aucs,
        "fold_std": float(np.std(fold_aucs, ddof=1)) if len(fold_aucs) > 1 else 0.0,
        "timestamp": str(r.get("timestamp", "")),
        "file": str(path),
    }


def load_orig_champion(pattern):
    """The original channel-sweep c128 champion JSON (reproduction anchor).
    Returns a pooled record or None."""
    xs = sorted(glob.glob(str(PROJECT_ROOT / pattern)))
    if not xs:
        return None
    with open(xs[-1]) as fh:
        r = json.load(fh)
    y, probs, fold_aucs = _pool_vectors(r)
    return {"file": xs[-1], "y": y, "probs": probs, "fold_aucs": fold_aucs}


# ── plotting helpers (mirrors 37's _champion_brackets — always drawn) ───
def _champion_brackets(ax, fam, x_of, anchor_x, values, alpha=0.05, fontsize=7.0):
    """ALWAYS-drawn vs-reference brackets: bold black + stars when
    significant (Holm), light gray with p_adj printed when ns. Widest span
    on top; fits under y=0.97 on the 0-1 axis. Rows carry 'dp'."""
    if not fam:
        return
    pairs = []
    for pr in fam:
        xa, xb = sorted((x_of[pr["dp"]], anchor_x))
        pairs.append((xa, xb, pr["p"], pr["p_adj"], pr["p_adj"] < alpha))
    pairs.sort(key=lambda t: -abs(t[1] - t[0]))
    y0 = max(values) * 1.08
    max_lvl = len(pairs)
    headroom = 0.97 - y0 - max(values) * 0.03
    step = (min(max(values) * 0.085, headroom / (max_lvl - 1 + 0.35))
            if max_lvl > 1 else max(values) * 0.085)
    if step < max(values) * 0.05:
        fontsize = 6.5
    for lvl, (xa, xb, p, p_adj, sig) in enumerate(pairs):
        y_br = y0 + lvl * step
        col = "black" if sig else "0.55"
        lw = 1.2 if sig else 0.8
        ax.plot([xa, xa, xb, xb], [y_br * 0.985, y_br, y_br, y_br * 0.985],
                color=col, lw=lw)
        txt = (f"{fmt_p_pair(p, p_adj)} ({stars(p_adj)})" if sig
               else f"ns (p_adj={p_adj:.2g})")
        ax.text((xa + xb) / 2, y_br + step * 0.12, txt,
                ha="center", va="bottom", fontsize=fontsize,
                color=col, fontweight="bold" if sig else "normal")


def main():
    ap = argparse.ArgumentParser(
        description="CNN dropout sweep at the champion config: pooled-OOF bars + "
                    "always-drawn paired DeLong vs the dp0.0 reference")
    ap.add_argument("--ref", type=float, default=0.0,
                    help="reference dropout value = the standing default "
                         "(default 0.0). The DeLong family anchors here.")
    ap.add_argument("--run-dirs", nargs="*", default=None,
                    help="run dirs holding dp*/models/cnn/cv_results JSONs "
                         "(default: runs/cnn_sweep/dropout)")
    ap.add_argument("--runtag", default="cnn_dropout")
    ap.add_argument("--orig-champion-glob", default=DEFAULT_ORIG_GLOB,
                    help="glob of the ORIGINAL champion JSON for the "
                         "reproduction delta (default: channel-sweep c128)")
    ap.add_argument("--alpha", type=float, default=ALPHA)
    ap.add_argument("--data-label", default="flank5-19mer",
                    help="data variant label for title/caption")
    args = ap.parse_args()

    run_dirs = args.run_dirs if args.run_dirs else ["runs/cnn_sweep/dropout"]
    files = find_jsons(run_dirs)
    print(f"Run dirs: {run_dirs}\nFound {len(files)} cv_results JSONs")
    if not files:
        raise SystemExit("No cv_results_*.json found under given run dirs.")

    # load + dedupe per dp, latest timestamp wins
    by_dp = {}
    for f in files:
        try:
            rec = load_dropout_json(f)
        except (OSError, ValueError, KeyError) as e:
            print(f"  WARN: unreadable {f} ({e}) — skipped")
            continue
        if rec is None:
            print(f"  WARN: no dropout tag in {f} — skipped")
            continue
        prev = by_dp.get(rec["dp"])
        if prev is None or rec["timestamp"] >= prev["timestamp"]:
            by_dp[rec["dp"]] = rec

    if not by_dp:
        raise SystemExit("No usable dropout JSONs loaded.")
    present = sorted(by_dp)
    ref_dp = float(args.ref)
    swept = [d for d in present if d != ref_dp]
    print(f"  loaded {len(present)} dropout values: "
          + " ".join(dp_str(d) for d in present))
    if ref_dp not in by_dp:
        raise SystemExit(f"--ref {dp_str(ref_dp)} not among loaded values "
                         f"{[dp_str(d) for d in present]}.")
    if not swept:
        raise SystemExit("Only the reference value loaded — nothing to test.")

    # cross-check recorded dp vs subdir tag
    for d in present:
        rec = by_dp[d]
        flag = "OK" if rec["tag_ok"] else "MISMATCH"
        print(f"  {dp_str(d)}: json dropout={d} subdir tag={rec['dp_tag']} "
              f"[{flag}]")

    # data-driven kernel/channels consistency
    kfix = {by_dp[d]["kernel"] for d in present}
    cfix = {by_dp[d]["channels"] for d in present}
    if None in kfix or len(kfix) != 1 or None in cfix or len(cfix) != 1:
        raise SystemExit(f"Inconsistent/missing kernel/channels across JSONs: "
                         f"k={sorted(kfix, key=str)} c={sorted(cfix, key=str)} "
                         "— data-driven title needs one config.")
    k_fix, c_fix = kfix.pop(), cfix.pop()

    # row-identity check: all dps must share the same pooled y_true
    ref_y = by_dp[present[0]]["y"]
    for d in present[1:]:
        yd = by_dp[d]["y"]
        if len(yd) != len(ref_y) or not (yd == ref_y).all():
            raise SystemExit(
                f"Row-identity FAILED: {dp_str(d)} y_true differs from "
                f"{dp_str(present[0])} (folds/labels differ — DeLong invalid)")
    print(f"  row-identity OK: {len(ref_y)} pooled rows shared across "
          f"{len(present)} dropout values; config k{k_fix} c{c_fix}")
    y = ref_y

    # pooled OOF AUC per dp (+ assert vs DeLong AUC)
    pooled = {}
    for d in present:
        rec = by_dp[d]
        a = float(roc_auc_score(y, rec["probs"]))
        auc_d, _, _ = delong_test(y, rec["probs"], rec["probs"])[:3]
        assert abs(a - auc_d) < 1e-9, f"{dp_str(d)}: sklearn AUC != DeLong AUC"
        rec["pooled_auc"] = a
        pooled[d] = a
        print(f"  {dp_str(d):<6} {rec['model_key']:<22} pooled AUC={a:.4f} "
              f"fold-std={rec['fold_std']:.4f} n_params={rec['n_params']}  "
              f"{Path(rec['file']).name}")

    # reproduction: ref pooled vs the ORIGINAL channel-sweep champion run
    orig = load_orig_champion(args.orig_champion_glob)
    repro = None
    if orig is not None and len(orig["y"]) == len(y) and (orig["y"] == y).all():
        orig_auc = float(roc_auc_score(y, orig["probs"]))
        repro = dict(orig_auc=orig_auc, delta=pooled[ref_dp] - orig_auc,
                     file=Path(orig["file"]).name)
        print(f"  reproduction: {dp_str(ref_dp)} pooled {pooled[ref_dp]:.4f} vs "
              f"original champion {orig_auc:.4f} -> delta {repro['delta']:+.4f} "
              "(same seeds; fold-level GPU nondeterminism)")
    else:
        print("  WARN: original champion JSON not found / rows differ — "
              "reproduction delta skipped")

    # ── DeLong family: each swept dp vs the reference (Holm) ──
    pr_ = by_dp[ref_dp]["probs"]
    fam = []
    for d in swept:
        auc_d, auc_r, dl, se, z, p = delong_full(y, by_dp[d]["probs"], pr_)
        fam.append(dict(dp=d, ref=ref_dp,
                        name_a=f"cnn_simple_k{k_fix}_c{c_fix}_{dp_str(d)}",
                        name_b=f"cnn_simple_k{k_fix}_c{c_fix}_{dp_str(ref_dp)}",
                        auc_a=auc_d, auc_b=auc_r, delta=dl, se=se, z=z, p=p))
    holm_family(fam)
    nsig = sum(1 for r_ in fam if r_["p_adj"] < args.alpha)
    print(f"\nDeLong family vs reference {dp_str(ref_dp)} (default): "
          f"{len(fam)} pairs, {nsig} significant (Holm, alpha={args.alpha})")
    for r_ in sorted(fam, key=lambda r_: r_["dp"]):
        print(f"  {dp_str(r_['dp']):<6} vs {dp_str(ref_dp)}: delta={r_['delta']:+.4f} "
              f"se={r_['se']:.5f} p={r_['p']:.3g} p_adj={r_['p_adj']:.3g} "
              f"({stars(r_['p_adj'])})")

    # ── all-pairs DeLong (delta = larger-dp − smaller-dp) ──
    allpairs = []
    for i, da in enumerate(present):
        for db in present[i + 1:]:
            auc_a, auc_b, _dl, se, _z, p = delong_full(
                y, by_dp[da]["probs"], by_dp[db]["probs"])
            delta = auc_b - auc_a
            z = float(delta / se) if se > 0 else 0.0
            allpairs.append(dict(dp_a=da, dp_b=db,
                                 name_a=f"cnn_simple_k{k_fix}_c{c_fix}_{dp_str(da)}",
                                 name_b=f"cnn_simple_k{k_fix}_c{c_fix}_{dp_str(db)}",
                                 auc_a=auc_a, auc_b=auc_b, delta=delta,
                                 se=se, z=z, p=p))
    holm_family(allpairs)
    print(f"all-pairs family: {len(allpairs)} pairs, "
          f"{sum(1 for r_ in allpairs if r_['p_adj'] < args.alpha)} significant (Holm)")

    # ── champion edge is data-driven: moves to a significant beater only ──
    beaters = [r_ for r_ in fam
               if r_["delta"] > 0 and r_["p_adj"] < args.alpha]
    champion_dp = (max(beaters, key=lambda r_: r_["delta"])["dp"]
                   if beaters else ref_dp)
    best_swept = max(swept, key=lambda d: pooled[d])
    if beaters:
        verdict = (f"DEFAULT DOES NOT STAND: {dp_str(champion_dp)} significantly "
                   f"beats {dp_str(ref_dp)} (p_adj "
                   f"{min(r_['p_adj'] for r_ in beaters):.2g})")
    else:
        verdict = (f"DEFAULT STANDS: no swept dropout significantly beats "
                   f"{dp_str(ref_dp)}; best swept = {dp_str(best_swept)} "
                   f"(pooled {pooled[best_swept]:.4f}, ns)")
    print(f"\n  VERDICT: {verdict}")

    # ── figure ──
    run_dir = PROJECT_ROOT / "runs" / args.runtag
    plots_dir = run_dir / "plots"
    results_dir = run_dir / "results"
    plots_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    xs = list(range(len(present)))
    x_of = {d: i for i, d in enumerate(present)}
    vals = [pooled[d] for d in present]
    errs = [by_dp[d]["fold_std"] for d in present]
    labels = []
    for d in present:
        if d == ref_dp:
            labels.append(f"{dp_str(d)}\n(reference,\ndefault)")
        elif d == champion_dp and beaters:
            labels.append(f"{dp_str(d)}\n(champion:\nbeats default)")
        elif d == best_swept and not beaters:
            labels.append(f"{dp_str(d)}\n(highest\nswept, ns)")
        else:
            labels.append(f"{dp_str(d)}")

    fig, ax = plt.subplots(figsize=(max(7, len(present) * 1.6), 5.8))
    for x, d, v, e in zip(xs, present, vals, errs):
        if d == ref_dp:  # standing default: grey/hatched reference bar
            ax.bar(x, v, yerr=e, capsize=3, width=0.62, color=C_REF,
                   hatch="///", edgecolor="black",
                   linewidth=2.5 if champion_dp == ref_dp else 0.8)
        else:
            ax.bar(x, v, yerr=e, capsize=3, width=0.62, color=C_ESMC,
                   edgecolor="black", linewidth=2.5 if d == champion_dp else 0.6)
    for x, v, e in zip(xs, vals, errs):
        ax.text(x, v + e + 0.006, f"{v:.3f}", ha="center", fontsize=8.5,
                fontweight="bold")
    _champion_brackets(ax, fam, x_of, x_of[ref_dp], vals, args.alpha)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("AUC-ROC (pooled OOF; error bars = outer-fold std)")
    ax.set_ylim(0, 1.0)
    ax.axhline(0.5, color="gray", lw=0.8, ls=":")
    ax.grid(axis="y", alpha=0.3)
    ax.set_title(f"1-layer CNN dropout sweep at k{k_fix}, c{c_fix} "
                 f"on {args.data_label} windows\n"
                 f"(reference {dp_str(ref_dp)} = standing default; bold edge = "
                 "champion, moves only on a significant beater)", fontsize=11)
    fig.tight_layout()
    png = plots_dir / "cnn_dropout_auc.png"
    fig.savefig(png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  wrote {png}")

    # bar CSV
    bar_csv = plots_dir / "cnn_dropout_auc.csv"
    with open(bar_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["dropout", "model_key", "kernel",
                                           "channels", "pooled_auc", "fold_std",
                                           "reference", "champion", "file"])
        w.writeheader()
        for d in present:
            rec = by_dp[d]
            w.writerow({"dropout": f"{d:.1f}", "model_key": rec["model_key"],
                        "kernel": rec["kernel"], "channels": rec["channels"],
                        "pooled_auc": f"{pooled[d]:.6f}",
                        "fold_std": f"{rec['fold_std']:.6f}",
                        "reference": str(d == ref_dp),
                        "champion": str(d == champion_dp),
                        "file": Path(rec["file"]).name})
    print(f"  wrote {bar_csv}")

    # summary CSV (with the recorded-vs-subdir cross-check columns)
    summ_csv = results_dir / "cnn_dropout_summary.csv"
    with open(summ_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["dropout", "dp_subdir_tag",
                                           "dropout_recorded_json", "tag_match",
                                           "model_key", "kernel", "channels",
                                           "pooled_auc", "fold_std", "fold_aucs",
                                           "n_rows", "n_params", "file"])
        w.writeheader()
        for d in present:
            rec = by_dp[d]
            w.writerow({"dropout": f"{d:.1f}",
                        "dp_subdir_tag": (f"{rec['dp_tag']:g}"
                                          if rec["dp_tag"] is not None else ""),
                        "dropout_recorded_json": f"{d:g}",
                        "tag_match": str(rec["tag_ok"]),
                        "model_key": rec["model_key"], "kernel": rec["kernel"],
                        "channels": rec["channels"],
                        "pooled_auc": f"{pooled[d]:.6f}",
                        "fold_std": f"{rec['fold_std']:.6f}",
                        "fold_aucs": ";".join(f"{a:.6f}" for a in rec["fold_aucs"]),
                        "n_rows": len(y), "n_params": rec["n_params"],
                        "file": Path(rec["file"]).name})
    print(f"  wrote {summ_csv}")

    # vs-reference stats TSV
    stats_tsv = results_dir / "cnn_dropout_delong_stats.tsv"
    with open(stats_tsv, "w", newline="") as fh:
        fields = ["family", "dropout", "ref_dropout", "name_a", "name_b",
                  "auc_a", "auc_b", "delta", "se", "z", "p", "p_adj", "significant"]
        w = csv.DictWriter(fh, fieldnames=fields, delimiter="\t")
        w.writeheader()
        for r_ in sorted(fam, key=lambda r_: r_["dp"]):
            w.writerow({"family": "vs_reference", "dropout": f"{r_['dp']:.1f}",
                        "ref_dropout": f"{r_['ref']:.1f}",
                        "name_a": r_["name_a"], "name_b": r_["name_b"],
                        "auc_a": f"{r_['auc_a']:.6f}", "auc_b": f"{r_['auc_b']:.6f}",
                        "delta": f"{r_['delta']:+.6f}", "se": f"{r_['se']:.6f}",
                        "z": f"{r_['z']:.4f}", "p": f"{r_['p']:.3e}",
                        "p_adj": f"{r_['p_adj']:.3e}",
                        "significant": str(r_["p_adj"] < args.alpha)})
    print(f"  wrote {stats_tsv}")

    # all-pairs TSV
    ap_tsv = results_dir / "cnn_dropout_delong_allpairs.tsv"
    with open(ap_tsv, "w", newline="") as fh:
        fields = ["family", "dropout_a", "dropout_b", "name_a", "name_b",
                  "auc_a", "auc_b", "delta", "se", "z", "p", "p_adj", "significant"]
        w = csv.DictWriter(fh, fieldnames=fields, delimiter="\t")
        w.writeheader()
        for r_ in sorted(allpairs, key=lambda r_: (r_["dp_a"], r_["dp_b"])):
            w.writerow({"family": "allpairs", "dropout_a": f"{r_['dp_a']:.1f}",
                        "dropout_b": f"{r_['dp_b']:.1f}",
                        "name_a": r_["name_a"], "name_b": r_["name_b"],
                        "auc_a": f"{r_['auc_a']:.6f}", "auc_b": f"{r_['auc_b']:.6f}",
                        "delta": f"{r_['delta']:+.6f}", "se": f"{r_['se']:.6f}",
                        "z": f"{r_['z']:.4f}", "p": f"{r_['p']:.3e}",
                        "p_adj": f"{r_['p_adj']:.3e}",
                        "significant": str(r_["p_adj"] < args.alpha)})
    print(f"  wrote {ap_tsv}")

    # caption (house convention: lives OUTSIDE the figure, as .txt)
    cap = (f"1-layer CNN dropout sweep (post-ReLU, pre-pool) at the champion "
           f"config k{k_fix}, c{c_fix} on {args.data_label} windows "
           "(ESM-C-300M; 05a defaults: naive GAP mean, lr 1e-3, bs 256). "
           "Bars: pooled out-of-fold AUC over 6 outer buckets (same vector "
           "DeLong tests); error bars: std of the 6 outer-fold AUCs. Grey "
           f"hatched bar: reference {dp_str(ref_dp)} = the standing default, "
           "re-run in this campaign with the same per-fold seeds. Bold edge = "
           "champion — it stays on the reference unless a swept dropout "
           "significantly beats it (paired DeLong, Holm). Brackets ALWAYS "
           "drawn: bold black + stars when significant, light gray with "
           f"p_adj when ns. Selection rule: keep {dp_str(ref_dp)} unless a "
           "black bracket appears. "
           + (f"Reproduction: {dp_str(ref_dp)} pooled {pooled[ref_dp]:.4f} vs "
              f"the original channel-sweep c128 run "
              f"{repro['orig_auc']:.4f} -> delta {repro['delta']:+.4f} "
              "(same seeds; fold-level GPU nondeterminism). "
              if repro is not None else "")
           + f"VERDICT: {verdict}. "
           "y-axis 0-1; chance = 0.5. Ignores F1/MCC (fixed 0.5 threshold).")
    cap_txt = plots_dir / "cnn_dropout_auc_caption.txt"
    cap_txt.write_text(cap + "\n")
    print(f"  wrote {cap_txt}")
    print("\n" + "=" * 60 + "\n  CAPTION (paste below the figure):\n" + "=" * 60)
    print(cap)
    print("=" * 60)


if __name__ == "__main__":
    main()
