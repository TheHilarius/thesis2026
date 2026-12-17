#!/usr/bin/env python3
"""59_cnn_batch_performance.py — batch-size sweep at the locked champion config.

FINAL pre-nested-CV sweep of the CNN round-2 campaign: batch size swept at
the locked champion config — cnn_simple_k19 @ c128, dropout 0.2, pool
meanmax, lr 3e-4, flat 6-fold h6pepcut1. Bars: bs256 (05a default
reference), then swept batch sizes by pooled AUC desc.

  * REFERENCE = bs256, the 05a default at the carried config, re-run in
    this campaign. Grey/hatched bar labelled "reference: bs256 (default)";
    it carries the champion styling (bold edge) UNLESS a swept batch size
    significantly beats it — the bold edge is data-driven and moves to a
    significant beater only.
  * DeLong family = each swept bs vs the reference (Holm over the family);
    brackets ALWAYS drawn (bold black + stars when significant, light gray
    with p_adj printed when ns).
  * Reproduction, TWO references: the bs256 arm vs the lr campaign's 3e-4
    arm (same config, that campaign's compute node) and vs the kernel
    re-check's k19 arm (same config) — pooled delta + bit-identical fold
    count for each (cross-node reruns are not bit-identical).
  * Titles/labels are DATA-DRIVEN (kernel, channels, dropout, pool, lr,
    batch size read from the JSONs; bs cross-checked against the bs{X}
    subdir tag).

Inputs: cv_results_*.json under --run-dirs, one per bs value, located at
bs*/models/cnn/ (or models/cnn/). Latest timestamp wins per bs.

Outputs (default --runtag cnn_batch):
    runs/<runtag>/plots/cnn_batch_auc.png            (bars + always-drawn brackets)
    runs/<runtag>/plots/cnn_batch_auc.csv            (bar values)
    runs/<runtag>/plots/cnn_batch_auc_caption.txt   (caption; house convention: outside)
    runs/<runtag>/results/cnn_batch_summary.csv     (incl. bs/dp/pool/lr cross-checks)
    runs/<runtag>/results/cnn_batch_delong_stats.tsv (vs-reference family, Holm)
    runs/<runtag>/results/cnn_batch_delong_allpairs.tsv

Usage (repo root):
    python src/investigation/59_cnn_batch_performance.py \\
        --run-dirs runs/cnn_sweep/batch_dp0.2_meanmax_lr3e-4 \\
        --runtag cnn_sweep/batch_dp0.2_meanmax_lr3e-4 \\
        --data-label "flank5 rmdup h6_pepcut1, flat 6-fold, 30/5, perfold"

Stats code copied verbatim from 35_cnn_kernel_performance.py (which copied
it from 18_encodings_sweep_delong.py — whose import chain is broken
upstream). Bracket helper mirrors 37/55/56/57/58's _champion_brackets.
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

BS_DIR_RE = re.compile(r"bs(\d+)")
DEFAULT_REPRO_GLOBS = [
    ("lr-campaign 3e-4 arm",
     "runs/cnn_sweep/lr_dp0.2_poolmeanmax/lr3e-4/models/cnn/cv_results_*.json"),
    ("kernel-recheck k19 arm",
     "runs/cnn_sweep/kernel_dp0.2_meanmax_lr3e-4/models/cnn/"
     "cv_results_cnn_simple_k19_*.json"),
]


def lr_str(v):
    """0.0003 -> '3e-4' (sweep notation)."""
    s = f"{v:.0e}"
    return s.replace("e-0", "e-").replace("e+0", "e+")


def bs_str(v):
    return f"bs{v}"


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
def _int_or_none(v):
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


def _float_or_none(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def find_jsons(run_dirs):
    files = []
    for d in run_dirs:
        base = Path(d) if Path(d).is_absolute() else PROJECT_ROOT / d
        for pat in ("bs*/models/cnn/cv_results_*.json", "bs*/models/*/cv_results_*.json",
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


def load_bs_json(path):
    """One bs-sweep JSON -> record keyed by batch size; None if no bs found.
    Authoritative bs = config.batch_size (top-level); subdir tag bs{X}
    recorded for cross-check."""
    with open(path) as fh:
        r = json.load(fh)
    cfg = r.get("config") or {}
    hyp = cfg.get("hyperparameters") or {}
    bs = _int_or_none(cfg.get("batch_size"))
    m = BS_DIR_RE.search(str(path))
    bs_tag = _int_or_none(m.group(1)) if m else None
    if bs is None and bs_tag is None:
        return None
    if bs is None:
        bs = bs_tag  # subdir fallback only
    y, probs, fold_aucs = _pool_vectors(r)
    n_params = cfg.get("n_params", hyp.get("n_params", ""))
    return {
        "bs": int(bs),
        "bs_tag": bs_tag,
        "tag_ok": (bs_tag is None) or (bs_tag == bs),
        "lr": _float_or_none(cfg.get("lr", cfg.get("lr_override"))),
        "dropout": _float_or_none(hyp.get("dropout", hyp.get("dropout_override"))),
        "pool": hyp.get("pool", hyp.get("pool_override", cfg.get("pool"))),
        "kernel": _int_or_none(hyp.get("kernel", cfg.get("kernel"))),
        "channels": _int_or_none(hyp.get("channels", cfg.get("channels"))),
        "model_key": r.get("model_key", ""),
        "n_params": n_params,
        "y": y, "probs": probs, "fold_aucs": fold_aucs,
        "fold_std": float(np.std(fold_aucs, ddof=1)) if len(fold_aucs) > 1 else 0.0,
        "timestamp": str(r.get("timestamp", "")),
        "file": str(path),
    }


def load_ext_json(pattern):
    """Any single campaign JSON (reproduction references).
    Returns a pooled record or None."""
    xs = sorted(glob.glob(str(PROJECT_ROOT / pattern)))
    if not xs:
        return None
    with open(xs[-1]) as fh:
        r = json.load(fh)
    y, probs, fold_aucs = _pool_vectors(r)
    return {"file": xs[-1], "y": y, "probs": probs, "fold_aucs": fold_aucs}


# ── plotting helpers (mirrors 37/55/56/57/58's _champion_brackets — always drawn)
def _champion_brackets(ax, fam, x_of, anchor_x, values, alpha=0.05, fontsize=7.0):
    """ALWAYS-drawn vs-reference brackets: bold black + stars when
    significant (Holm), light gray with p_adj printed when ns. Widest span
    on top; fits under y=0.97 on the 0-1 axis. Rows carry 'bs'."""
    if not fam:
        return
    pairs = []
    for pr in fam:
        xa, xb = sorted((x_of[pr["bs"]], anchor_x))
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
        description="CNN batch-size sweep at the locked champion config: pooled-OOF bars "
                    "+ always-drawn paired DeLong vs the bs256 reference")
    ap.add_argument("--ref", type=int, default=256,
                    help="reference batch size = the 05a default (default: 256). "
                         "The DeLong family anchors here.")
    ap.add_argument("--run-dirs", nargs="*", default=None,
                    help="run dirs holding bs*/models/cnn/cv_results JSONs "
                         "(default: runs/cnn_sweep/batch_dp0.2_meanmax_lr3e-4)")
    ap.add_argument("--runtag", default="cnn_batch")
    ap.add_argument("--repro-globs", nargs="*", default=None,
                    help="reproduction-reference globs ('label=path' form; default: "
                         "lr-campaign 3e-4 arm + kernel-recheck k19 arm)")
    ap.add_argument("--alpha", type=float, default=ALPHA)
    ap.add_argument("--data-label", default="flank5-19mer",
                    help="data variant label for title/caption")
    args = ap.parse_args()

    ref_bs = int(args.ref)
    run_dirs = args.run_dirs if args.run_dirs else ["runs/cnn_sweep/batch_dp0.2_meanmax_lr3e-4"]
    files = find_jsons(run_dirs)
    print(f"Run dirs: {run_dirs}\nFound {len(files)} cv_results JSONs")
    if not files:
        raise SystemExit("No cv_results_*.json found under given run dirs.")

    # load + dedupe per bs, latest timestamp wins
    by_bs = {}
    for f in files:
        try:
            rec = load_bs_json(f)
        except (OSError, ValueError, KeyError) as e:
            print(f"  WARN: unreadable {f} ({e}) — skipped")
            continue
        if rec is None:
            print(f"  WARN: no bs tag in {f} — skipped")
            continue
        prev = by_bs.get(rec["bs"])
        if prev is None or rec["timestamp"] >= prev["timestamp"]:
            by_bs[rec["bs"]] = rec

    if not by_bs:
        raise SystemExit("No usable batch-size JSONs loaded.")
    present = sorted(by_bs)
    swept = [b for b in present if b != ref_bs]
    print(f"  loaded {len(present)} batch sizes: " + " ".join(bs_str(b) for b in present))
    if ref_bs not in by_bs:
        raise SystemExit(f"--ref {bs_str(ref_bs)} not among loaded values "
                         f"{[bs_str(b) for b in present]}.")
    if not swept:
        raise SystemExit("Only the reference batch size loaded — nothing to test.")

    # cross-checks: recorded bs vs subdir tag; carried-config consistency
    for b in present:
        rec = by_bs[b]
        flag = "OK" if rec["tag_ok"] else "MISMATCH"
        print(f"  {bs_str(b):<6} json batch_size={b} subdir tag={rec['bs_tag']} "
              f"[{flag}]")
    for name, vals in (("dropout", {by_bs[b]["dropout"] for b in present}),
                       ("pool", {by_bs[b]["pool"] for b in present}),
                       ("lr", {by_bs[b]["lr"] for b in present}),
                       ("kernel", {by_bs[b]["kernel"] for b in present}),
                       ("channels", {by_bs[b]["channels"] for b in present})):
        if None in vals or len(vals) != 1:
            raise SystemExit(f"Inconsistent/missing {name} across bs JSONs: "
                             f"{sorted(vals, key=str)} — a single carried config "
                             "is required (data-driven title).")
    dp_fix = by_bs[present[0]]["dropout"]
    pool_fix = by_bs[present[0]]["pool"]
    lr_fix = by_bs[present[0]]["lr"]
    k_fix = by_bs[present[0]]["kernel"]
    c_fix = by_bs[present[0]]["channels"]

    # row-identity check: all bs values must share the same pooled y_true
    ref_y = by_bs[present[0]]["y"]
    for b in present[1:]:
        yb = by_bs[b]["y"]
        if len(yb) != len(ref_y) or not (yb == ref_y).all():
            raise SystemExit(
                f"Row-identity FAILED: {bs_str(b)} y_true differs from "
                f"{bs_str(present[0])} (folds/labels differ — DeLong invalid)")
    print(f"  row-identity OK: {len(ref_y)} pooled rows shared across "
          f"{len(present)} batch sizes; config k{k_fix} c{c_fix} "
          f"dp{dp_fix:.1f} {pool_fix} lr{lr_str(lr_fix)}")
    y = ref_y

    # pooled OOF AUC per bs (+ assert vs DeLong AUC)
    pooled = {}
    for b in present:
        rec = by_bs[b]
        a = float(roc_auc_score(y, rec["probs"]))
        auc_d, _, _ = delong_test(y, rec["probs"], rec["probs"])[:3]
        assert abs(a - auc_d) < 1e-9, f"bs{b}: sklearn AUC != DeLong AUC"
        rec["pooled_auc"] = a
        pooled[b] = a
        print(f"  {bs_str(b):<6} {rec['model_key']:<22} pooled AUC={a:.4f} "
              f"fold-std={rec['fold_std']:.4f} n_params={rec['n_params']}  "
              f"{Path(rec['file']).name}")

    # reproduction: ref bs256 vs BOTH reference arms (same config)
    repros = []
    globs = (args.repro_globs if args.repro_globs
             else [f"{lbl}={pat}" for lbl, pat in DEFAULT_REPRO_GLOBS])
    for spec in globs:
        label, pat = (spec.split("=", 1) if "=" in spec else (spec, spec))
        ext = load_ext_json(pat)
        if ext is not None and len(ext["y"]) == len(y) and (ext["y"] == y).all():
            ext_auc = float(roc_auc_score(y, ext["probs"]))
            ident = sum(1 for a, b in zip(by_bs[ref_bs]["fold_aucs"], ext["fold_aucs"])
                        if a == b)
            repros.append(dict(label=label, auc=ext_auc,
                               delta=pooled[ref_bs] - ext_auc, n_ident=ident,
                               n_folds=len(ext["fold_aucs"]),
                               file=Path(ext["file"]).name))
            print(f"  reproduction vs {label}: {bs_str(ref_bs)} pooled "
                  f"{pooled[ref_bs]:.4f} vs {ext_auc:.4f} -> delta "
                  f"{repros[-1]['delta']:+.4f}; bit-identical folds "
                  f"{ident}/{repros[-1]['n_folds']}")
        else:
            print(f"  WARN: reproduction reference not found / rows differ "
                  f"({label}) — skipped")

    # ── DeLong family: each swept bs vs the reference (Holm) ──
    pr_ = by_bs[ref_bs]["probs"]
    fam = []
    for b in swept:
        auc_b, auc_r, dl, se, z, pv = delong_full(y, by_bs[b]["probs"], pr_)
        fam.append(dict(bs=b, ref=ref_bs,
                        name_a=f"cnn_simple_k{k_fix}_c{c_fix}_dp{dp_fix:.1f}"
                               f"_{pool_fix}_lr{lr_str(lr_fix)}_bs{b}",
                        name_b=f"cnn_simple_k{k_fix}_c{c_fix}_dp{dp_fix:.1f}"
                               f"_{pool_fix}_lr{lr_str(lr_fix)}_bs{ref_bs}",
                        auc_a=auc_b, auc_b=auc_r, delta=dl, se=se, z=z, p=pv))
    holm_family(fam)
    nsig = sum(1 for r_ in fam if r_["p_adj"] < args.alpha)
    print(f"\nDeLong family vs reference {bs_str(ref_bs)} (default): "
          f"{len(fam)} pairs, {nsig} significant (Holm, alpha={args.alpha})")
    for r_ in sorted(fam, key=lambda r_: r_["bs"]):
        print(f"  {bs_str(r_['bs']):<6} vs {bs_str(ref_bs)}: "
              f"delta={r_['delta']:+.4f} se={r_['se']:.5f} p={r_['p']:.3g} "
              f"p_adj={r_['p_adj']:.3g} ({stars(r_['p_adj'])})")

    # ── all-pairs DeLong (delta = larger-bs − smaller-bs) ──
    allpairs = []
    for i, ba in enumerate(present):
        for bb in present[i + 1:]:
            auc_a, auc_b, _dl, se, _z, pv = delong_full(
                y, by_bs[ba]["probs"], by_bs[bb]["probs"])
            delta = auc_b - auc_a
            z = float(delta / se) if se > 0 else 0.0
            allpairs.append(dict(bs_a=ba, bs_b=bb,
                                 name_a=f"cnn_simple_k{k_fix}_c{c_fix}_dp{dp_fix:.1f}"
                                        f"_{pool_fix}_lr{lr_str(lr_fix)}_bs{ba}",
                                 name_b=f"cnn_simple_k{k_fix}_c{c_fix}_dp{dp_fix:.1f}"
                                        f"_{pool_fix}_lr{lr_str(lr_fix)}_bs{bb}",
                                 auc_a=auc_a, auc_b=auc_b, delta=delta,
                                 se=se, z=z, p=pv))
    holm_family(allpairs)
    print(f"all-pairs family: {len(allpairs)} pairs, "
          f"{sum(1 for r_ in allpairs if r_['p_adj'] < args.alpha)} significant (Holm)")

    # ── champion edge is data-driven: moves to a significant beater only ──
    beaters = [r_ for r_ in fam if r_["delta"] > 0 and r_["p_adj"] < args.alpha]
    champion_bs = (max(beaters, key=lambda r_: r_["delta"])["bs"]
                   if beaters else ref_bs)
    best_swept = max(swept, key=lambda b: pooled[b])
    if beaters:
        verdict = (f"DEFAULT DOES NOT STAND: {bs_str(champion_bs)} significantly "
                   f"beats {bs_str(ref_bs)} (p_adj "
                   f"{min(r_['p_adj'] for r_ in beaters):.2g})")
    else:
        verdict = (f"DEFAULT STANDS: no swept batch size significantly beats "
                   f"{bs_str(ref_bs)}; best swept = {bs_str(best_swept)} "
                   f"(pooled {pooled[best_swept]:.4f}, ns)")
    print(f"\n  VERDICT: {verdict}")

    # ── figure ──
    run_dir = PROJECT_ROOT / "runs" / args.runtag
    plots_dir = run_dir / "plots"
    results_dir = run_dir / "results"
    plots_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    order = [ref_bs] + sorted(swept, key=lambda b: -pooled[b])
    xs = list(range(len(order)))
    x_of = {b: i for i, b in enumerate(order)}
    vals = [pooled[b] for b in order]
    errs = [by_bs[b]["fold_std"] for b in order]
    labels = []
    for b in order:
        if b == ref_bs:
            labels.append(f"{bs_str(b)}\n(reference,\ndefault)")
        elif b == champion_bs and beaters:
            labels.append(f"{bs_str(b)}\n(champion:\nbeats default)")
        elif b == best_swept and not beaters:
            labels.append(f"{bs_str(b)}\n(highest\nswept, ns)")
        else:
            labels.append(f"{bs_str(b)}")

    fig, ax = plt.subplots(figsize=(max(7, len(order) * 2.0), 5.8))
    for x, b, a, e in zip(xs, order, vals, errs):
        if b == ref_bs:  # 05a default: grey/hatched reference bar
            ax.bar(x, a, yerr=e, capsize=3, width=0.62, color=C_REF,
                   hatch="///", edgecolor="black",
                   linewidth=2.5 if champion_bs == ref_bs else 0.8)
        else:
            ax.bar(x, a, yerr=e, capsize=3, width=0.62, color=C_ESMC,
                   edgecolor="black", linewidth=2.5 if b == champion_bs else 0.6)
    for x, a, e in zip(xs, vals, errs):
        ax.text(x, a + e + 0.006, f"{a:.3f}", ha="center", fontsize=8.5,
                fontweight="bold")
    _champion_brackets(ax, fam, x_of, x_of[ref_bs], vals, args.alpha)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("AUC-ROC (pooled OOF; error bars = outer-fold std)")
    ax.set_ylim(0, 1.0)
    ax.axhline(0.5, color="gray", lw=0.8, ls=":")
    ax.grid(axis="y", alpha=0.3)
    ax.set_title(f"1-layer CNN batch-size sweep at k{k_fix}, c{c_fix}, "
                 f"dp{dp_fix:.1f}, {pool_fix}, lr{lr_str(lr_fix)} "
                 f"on {args.data_label} windows\n"
                 f"(reference {bs_str(ref_bs)} = 05a default; bold edge = "
                 "champion, moves only on a significant beater)", fontsize=11)
    fig.tight_layout()
    png = plots_dir / "cnn_batch_auc.png"
    fig.savefig(png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  wrote {png}")

    # bar CSV
    bar_csv = plots_dir / "cnn_batch_auc.csv"
    with open(bar_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["batch_size", "lr", "dropout", "pool",
                                           "model_key", "kernel", "channels",
                                           "pooled_auc", "fold_std", "reference",
                                           "champion", "file"])
        w.writeheader()
        for b in order:
            rec = by_bs[b]
            w.writerow({"batch_size": b, "lr": f"{rec['lr']:g}",
                        "dropout": f"{rec['dropout']:.1f}", "pool": rec["pool"],
                        "model_key": rec["model_key"], "kernel": rec["kernel"],
                        "channels": rec["channels"],
                        "pooled_auc": f"{pooled[b]:.6f}",
                        "fold_std": f"{rec['fold_std']:.6f}",
                        "reference": str(b == ref_bs),
                        "champion": str(b == champion_bs),
                        "file": Path(rec["file"]).name})
    print(f"  wrote {bar_csv}")

    # summary CSV (with the recorded-vs-subdir cross-check columns)
    summ_csv = results_dir / "cnn_batch_summary.csv"
    with open(summ_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["batch_size", "bs_subdir_tag",
                                           "bs_recorded_json", "bs_tag_match",
                                           "lr_recorded_json",
                                           "dropout_recorded_json",
                                           "pool_recorded_json", "model_key",
                                           "kernel", "channels", "pooled_auc",
                                           "fold_std", "fold_aucs", "n_rows",
                                           "n_params", "file"])
        w.writeheader()
        for b in present:
            rec = by_bs[b]
            w.writerow({"batch_size": b,
                        "bs_subdir_tag": rec["bs_tag"] if rec["bs_tag"] is not None else "",
                        "bs_recorded_json": b,
                        "bs_tag_match": str(rec["tag_ok"]),
                        "lr_recorded_json": f"{rec['lr']:g}",
                        "dropout_recorded_json": f"{rec['dropout']:.1f}",
                        "pool_recorded_json": rec["pool"],
                        "model_key": rec["model_key"], "kernel": rec["kernel"],
                        "channels": rec["channels"],
                        "pooled_auc": f"{pooled[b]:.6f}",
                        "fold_std": f"{rec['fold_std']:.6f}",
                        "fold_aucs": ";".join(f"{a:.6f}" for a in rec["fold_aucs"]),
                        "n_rows": len(y), "n_params": rec["n_params"],
                        "file": Path(rec["file"]).name})
    print(f"  wrote {summ_csv}")

    # vs-reference stats TSV
    stats_tsv = results_dir / "cnn_batch_delong_stats.tsv"
    with open(stats_tsv, "w", newline="") as fh:
        fields = ["family", "batch_size", "ref_batch_size", "name_a", "name_b",
                  "auc_a", "auc_b", "delta", "se", "z", "p", "p_adj", "significant"]
        w = csv.DictWriter(fh, fieldnames=fields, delimiter="\t")
        w.writeheader()
        for r_ in sorted(fam, key=lambda r_: r_["bs"]):
            w.writerow({"family": "vs_reference", "batch_size": r_["bs"],
                        "ref_batch_size": r_["ref"],
                        "name_a": r_["name_a"], "name_b": r_["name_b"],
                        "auc_a": f"{r_['auc_a']:.6f}", "auc_b": f"{r_['auc_b']:.6f}",
                        "delta": f"{r_['delta']:+.6f}", "se": f"{r_['se']:.6f}",
                        "z": f"{r_['z']:.4f}", "p": f"{r_['p']:.3e}",
                        "p_adj": f"{r_['p_adj']:.3e}",
                        "significant": str(r_["p_adj"] < args.alpha)})
    print(f"  wrote {stats_tsv}")

    # all-pairs TSV
    ap_tsv = results_dir / "cnn_batch_delong_allpairs.tsv"
    with open(ap_tsv, "w", newline="") as fh:
        fields = ["family", "bs_a", "bs_b", "name_a", "name_b",
                  "auc_a", "auc_b", "delta", "se", "z", "p", "p_adj", "significant"]
        w = csv.DictWriter(fh, fieldnames=fields, delimiter="\t")
        w.writeheader()
        for r_ in sorted(allpairs, key=lambda r_: (r_["bs_a"], r_["bs_b"])):
            w.writerow({"family": "allpairs", "bs_a": r_["bs_a"], "bs_b": r_["bs_b"],
                        "name_a": r_["name_a"], "name_b": r_["name_b"],
                        "auc_a": f"{r_['auc_a']:.6f}", "auc_b": f"{r_['auc_b']:.6f}",
                        "delta": f"{r_['delta']:+.6f}", "se": f"{r_['se']:.6f}",
                        "z": f"{r_['z']:.4f}", "p": f"{r_['p']:.3e}",
                        "p_adj": f"{r_['p_adj']:.3e}",
                        "significant": str(r_["p_adj"] < args.alpha)})
    print(f"  wrote {ap_tsv}")

    # caption (house convention: lives OUTSIDE the figure, as .txt)
    cap = (f"1-layer CNN batch-size sweep at the locked champion config "
           f"k{k_fix}, c{c_fix}, dropout {dp_fix:.1f}, pool {pool_fix}, lr "
           f"{lr_str(lr_fix)} on {args.data_label} windows (ESM-C-300M; flat "
           "6-fold). Bars: pooled out-of-fold AUC over 6 outer buckets (same "
           "vector DeLong tests); error bars: std of the 6 outer-fold AUCs. "
           f"Grey hatched bar: reference {bs_str(ref_bs)} = the 05a default, "
           "re-run in this campaign with the same per-fold seeds. Bold edge = "
           "champion — it stays on the reference unless a swept batch size "
           "significantly beats it (paired DeLong, Holm). Brackets ALWAYS "
           "drawn: bold black + stars when significant, light gray with "
           "p_adj when ns. Selection rule: keep the reference unless a "
           "black bracket appears; pooled paired DeLong decides — not "
           "nominal margins. "
           + (f"Reproduction: {bs_str(ref_bs)} pooled {pooled[ref_bs]:.4f} vs "
              + "; ".join(f"{rp['label']} {rp['auc']:.4f} (delta {rp['delta']:+.4f}, "
                          f"{rp['n_ident']}/{rp['n_folds']} folds bit-identical)"
                          for rp in repros) + ". " if repros else "")
           + f"VERDICT: {verdict}. "
           "y-axis 0-1; chance = 0.5. Ignores F1/MCC (fixed 0.5 threshold).")
    cap_txt = plots_dir / "cnn_batch_auc_caption.txt"
    cap_txt.write_text(cap + "\n")
    print(f"  wrote {cap_txt}")
    print("\n" + "=" * 60 + "\n  CAPTION (paste below the figure):\n" + "=" * 60)
    print(cap)
    print("=" * 60)


if __name__ == "__main__":
    main()
