#!/usr/bin/env python3
"""58_cnn_kernel_recheck_performance.py — kernel re-check under the round-2 regime.

FINAL round-2 sweep of the CNN campaign: the round-1 kernel choice re-checked
at the carried champion config — cnn_simple @ c128, dropout 0.2, pool
meanmax, lr 3e-4 (top-level), flat 6-fold h6pepcut1. Bars: k19 (reference =
the round-1 pick, in-campaign rerun), then the other kernels by pooled AUC
desc.

  * REFERENCE = k19, the standing round-1 pick, re-run in this campaign.
    Grey/hatched bar labelled "reference: k19 (round-1 pick)"; it carries
    the champion styling (bold edge) UNLESS a swept kernel significantly
    beats it — the bold edge is data-driven and moves to a significant
    beater only. The kernel pick CHANGES only on a significant beater
    (parsimony is reported but does not move the pick by itself).
  * DeLong family = each other kernel vs the reference (Holm over the
    family); brackets ALWAYS drawn (bold black + stars when significant,
    light gray with p_adj printed when ns).
  * k17-vs-k19 gets a dedicated duel row + caption note — k17 is the
    parsimony candidate (fewer params; diff reported data-driven).
  * Reproduction: k19 vs the lr campaign's 3e-4 arm (same config) — pooled
    delta, bit-identical fold count and max per-fold drift (cross-node
    reruns are NOT bit-identical; drift stat reported).
  * Context: the data-driven champion's pooled AUC vs the ORIGINAL GAP
    champion (channel-sweep c128, dp0.0) via paired pooled DeLong.
  * Titles/labels are DATA-DRIVEN (kernel, channels, dropout, pool, lr read
    from the JSONs; kernel cross-checked against the model_key suffix).

Inputs: cv_results_*.json under --run-dirs (flat models/cnn layout), one
per kernel, model keys cnn_simple (k3) / cnn_simple_kN. Latest timestamp
wins per kernel.

Outputs (default --runtag cnn_kernel_recheck):
    runs/<runtag>/plots/cnn_kernel_recheck_auc.png            (bars + always-drawn brackets)
    runs/<runtag>/plots/cnn_kernel_recheck_auc.csv            (bar values)
    runs/<runtag>/plots/cnn_kernel_recheck_auc_caption.txt   (caption; house convention: outside)
    runs/<runtag>/results/cnn_kernel_recheck_summary.csv     (incl. kernel/config cross-checks)
    runs/<runtag>/results/cnn_kernel_recheck_delong_stats.tsv (vs-reference family, Holm)
    runs/<runtag>/results/cnn_kernel_recheck_delong_allpairs.tsv

Usage (repo root):
    python src/investigation/58_cnn_kernel_recheck_performance.py \\
        --run-dirs runs/cnn_sweep/kernel_dp0.2_meanmax_lr3e-4 \\
        --runtag cnn_sweep/kernel_dp0.2_meanmax_lr3e-4 \\
        --data-label "flank5 rmdup h6_pepcut1, flat 6-fold, 30/5, perfold"

Stats code copied verbatim from 35_cnn_kernel_performance.py (which copied
it from 18_encodings_sweep_delong.py — whose import chain is broken
upstream). Bracket helper mirrors 37/55/56/57's _champion_brackets.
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

K_MODEL_RE = re.compile(r"cnn_simple(?:_k(\d+))?$")
DEFAULT_LR_REF_GLOB = ("runs/cnn_sweep/lr_dp0.2_poolmeanmax/lr3e-4/models/cnn/"
                       "cv_results_*.json")
DEFAULT_ORIG_GLOB = ("runs/cnn_sweep/channels/models/cnn/"
                     "cv_results_cnn_simple_k19_c128_*.json")


def lr_str(v):
    """0.0003 -> '3e-4' (sweep notation)."""
    s = f"{v:.0e}"
    return s.replace("e-0", "e-").replace("e+0", "e+")


def k_str(v):
    return f"k{v}"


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
        for pat in ("models/cnn/cv_results_cnn_simple*.json", "models/cnn/cv_results_*.json",
                    "models/*/cv_results_*.json", "cv_results_cnn_simple*.json"):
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


def load_kernel_json(path):
    """One kernel-recheck JSON -> record keyed by kernel; None if not a
    cnn_simple variant. Authoritative kernel = config.hyperparameters.kernel;
    model_key suffix recorded for cross-check (cnn_simple -> k3)."""
    with open(path) as fh:
        r = json.load(fh)
    cfg = r.get("config") or {}
    hyp = cfg.get("hyperparameters") or {}
    k = _int_or_none(hyp.get("kernel", cfg.get("kernel")))
    mk = str(r.get("model_key", ""))
    m = K_MODEL_RE.fullmatch(mk)
    if not m:
        return None
    k_mk = int(m.group(1)) if m.group(1) else 3
    if k is None:
        k = k_mk  # model-key fallback only
    y, probs, fold_aucs = _pool_vectors(r)
    n_params = cfg.get("n_params", hyp.get("n_params", ""))
    return {
        "kernel": int(k),
        "kernel_model_key": k_mk,
        "tag_ok": (k == k_mk),
        "lr": _float_or_none(cfg.get("lr", cfg.get("lr_override"))),
        "dropout": _float_or_none(hyp.get("dropout", hyp.get("dropout_override"))),
        "pool": hyp.get("pool", hyp.get("pool_override", cfg.get("pool"))),
        "channels": _int_or_none(hyp.get("channels", cfg.get("channels"))),
        "model_key": mk,
        "n_params": n_params,
        "y": y, "probs": probs, "fold_aucs": fold_aucs,
        "fold_std": float(np.std(fold_aucs, ddof=1)) if len(fold_aucs) > 1 else 0.0,
        "timestamp": str(r.get("timestamp", "")),
        "file": str(path),
    }


def load_ext_json(pattern):
    """Any single campaign JSON (reproduction / original-champion context).
    Returns a pooled record or None."""
    xs = sorted(glob.glob(str(PROJECT_ROOT / pattern)))
    if not xs:
        return None
    with open(xs[-1]) as fh:
        r = json.load(fh)
    y, probs, fold_aucs = _pool_vectors(r)
    return {"file": xs[-1], "y": y, "probs": probs, "fold_aucs": fold_aucs}


# ── plotting helpers (mirrors 37/55/56/57's _champion_brackets — always drawn)
def _champion_brackets(ax, fam, x_of, anchor_x, values, alpha=0.05, fontsize=7.0):
    """ALWAYS-drawn vs-reference brackets: bold black + stars when
    significant (Holm), light gray with p_adj printed when ns. Widest span
    on top; fits under y=0.97 on the 0-1 axis. Rows carry 'kernel'."""
    if not fam:
        return
    pairs = []
    for pr in fam:
        xa, xb = sorted((x_of[pr["kernel"]], anchor_x))
        pairs.append((xa, xb, pr["p"], pr["p_adj"], pr["p_adj"] < alpha))
    pairs.sort(key=lambda t: -abs(t[1] - t[0]))
    y0 = max(values) * 1.08
    max_lvl = len(pairs)
    headroom = 0.97 - y0 - max(values) * 0.03
    step = (min(max(values) * 0.085, headroom / (max_lvl - 1 + 0.35))
            if max_lvl > 1 else max(values) * 0.085)
    if step < max(values) * 0.05:
        fontsize = 6.0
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
        description="CNN kernel re-check under the round-2 regime: pooled-OOF bars + "
                    "always-drawn paired DeLong vs the k19 reference")
    ap.add_argument("--ref", type=int, default=19,
                    help="reference kernel = the standing round-1 pick "
                         "(default: 19). The DeLong family anchors here.")
    ap.add_argument("--run-dirs", nargs="*", default=None,
                    help="run dirs holding models/cnn/cv_results JSONs "
                         "(default: runs/cnn_sweep/kernel_dp0.2_meanmax_lr3e-4)")
    ap.add_argument("--runtag", default="cnn_kernel_recheck")
    ap.add_argument("--lr-ref-glob", default=DEFAULT_LR_REF_GLOB,
                    help="glob of the lr campaign's 3e-4 arm JSON for the "
                         "reproduction delta (cross-node)")
    ap.add_argument("--orig-champion-glob", default=DEFAULT_ORIG_GLOB,
                    help="glob of the ORIGINAL GAP champion JSON for context "
                         "(default: channel-sweep c128)")
    ap.add_argument("--alpha", type=float, default=ALPHA)
    ap.add_argument("--data-label", default="flank5-19mer",
                    help="data variant label for title/caption")
    args = ap.parse_args()

    ref_k = int(args.ref)
    run_dirs = args.run_dirs if args.run_dirs else ["runs/cnn_sweep/kernel_dp0.2_meanmax_lr3e-4"]
    files = find_jsons(run_dirs)
    print(f"Run dirs: {run_dirs}\nFound {len(files)} cv_results JSONs")
    if not files:
        raise SystemExit("No cv_results_*.json found under given run dirs.")

    # load + dedupe per kernel, latest timestamp wins
    by_k = {}
    for f in files:
        try:
            rec = load_kernel_json(f)
        except (OSError, ValueError, KeyError) as e:
            print(f"  WARN: unreadable {f} ({e}) — skipped")
            continue
        if rec is None:
            print(f"  WARN: not a cnn_simple kernel model in {f} — skipped")
            continue
        prev = by_k.get(rec["kernel"])
        if prev is None or rec["timestamp"] >= prev["timestamp"]:
            by_k[rec["kernel"]] = rec

    if not by_k:
        raise SystemExit("No usable kernel JSONs loaded.")
    present = sorted(by_k)
    swept = [k for k in present if k != ref_k]
    print(f"  loaded {len(present)} kernels: " + " ".join(k_str(k) for k in present))
    if ref_k not in by_k:
        raise SystemExit(f"--ref k{ref_k} not among loaded kernels "
                         f"{[k_str(k) for k in present]}.")
    if not swept:
        raise SystemExit("Only the reference kernel loaded — nothing to test.")

    # cross-checks: hyp kernel vs model_key suffix; carried-config consistency
    for k in present:
        rec = by_k[k]
        flag = "OK" if rec["tag_ok"] else "MISMATCH"
        print(f"  {k_str(k):<4} json kernel={k} model_key suffix={rec['kernel_model_key']} "
              f"[{flag}]")
    for name, vals in (("dropout", {by_k[k]["dropout"] for k in present}),
                       ("pool", {by_k[k]["pool"] for k in present}),
                       ("lr", {by_k[k]["lr"] for k in present}),
                       ("channels", {by_k[k]["channels"] for k in present})):
        if None in vals or len(vals) != 1:
            raise SystemExit(f"Inconsistent/missing {name} across kernel JSONs: "
                             f"{sorted(vals, key=str)} — a single carried config "
                             "is required (data-driven title).")
    dp_fix, pool_fix = (by_k[present[0]]["dropout"], by_k[present[0]]["pool"])
    lr_fix, c_fix = (by_k[present[0]]["lr"], by_k[present[0]]["channels"])

    # row-identity check: all kernels must share the same pooled y_true
    ref_y = by_k[present[0]]["y"]
    for k in present[1:]:
        yk = by_k[k]["y"]
        if len(yk) != len(ref_y) or not (yk == ref_y).all():
            raise SystemExit(
                f"Row-identity FAILED: k{k} y_true differs from "
                f"k{present[0]} (folds/labels differ — DeLong invalid)")
    print(f"  row-identity OK: {len(ref_y)} pooled rows shared across "
          f"{len(present)} kernels; regime c{c_fix} dp{dp_fix:.1f} "
          f"{pool_fix} lr{lr_str(lr_fix)}")
    y = ref_y

    # pooled OOF AUC per kernel (+ assert vs DeLong AUC)
    pooled = {}
    for k in present:
        rec = by_k[k]
        a = float(roc_auc_score(y, rec["probs"]))
        auc_d, _, _ = delong_test(y, rec["probs"], rec["probs"])[:3]
        assert abs(a - auc_d) < 1e-9, f"k{k}: sklearn AUC != DeLong AUC"
        rec["pooled_auc"] = a
        pooled[k] = a
        print(f"  {k_str(k):<4} {rec['model_key']:<22} pooled AUC={a:.4f} "
              f"fold-std={rec['fold_std']:.4f} n_params={rec['n_params']}  "
              f"{Path(rec['file']).name}")

    # reproduction: ref k19 vs the lr campaign's 3e-4 arm (same config, cross-node)
    repro = None
    lrr = load_ext_json(args.lr_ref_glob)
    if lrr is not None and len(lrr["y"]) == len(y) and (lrr["y"] == y).all():
        lr_auc = float(roc_auc_score(y, lrr["probs"]))
        ident = sum(1 for a, b in zip(by_k[ref_k]["fold_aucs"], lrr["fold_aucs"])
                    if a == b)
        drift = max(abs(a - b) for a, b in zip(by_k[ref_k]["fold_aucs"], lrr["fold_aucs"]))
        repro = dict(lr_auc=lr_auc, delta=pooled[ref_k] - lr_auc,
                     n_ident=ident, n_folds=len(lrr["fold_aucs"]),
                     max_drift=drift, file=Path(lrr["file"]).name)
        print(f"  reproduction: {k_str(ref_k)} pooled {pooled[ref_k]:.4f} vs "
              f"lr-campaign 3e-4 arm {lr_auc:.4f} -> delta {repro['delta']:+.4f}; "
              f"bit-identical folds {repro['n_ident']}/{repro['n_folds']}, "
              f"max fold drift {repro['max_drift']:.4f} (cross-node rerun)")
    else:
        print("  WARN: lr-campaign 3e-4 arm JSON not found / rows differ — "
              "reproduction delta skipped")

    # ── DeLong family: each other kernel vs the reference (Holm) ──
    pr_ = by_k[ref_k]["probs"]
    fam = []
    for k in swept:
        auc_k, auc_r, dl, se, z, pv = delong_full(y, by_k[k]["probs"], pr_)
        fam.append(dict(kernel=k, ref=ref_k,
                        name_a=f"cnn_simple_k{k}_c{c_fix}_dp{dp_fix:.1f}"
                               f"_{pool_fix}_lr{lr_str(lr_fix)}",
                        name_b=f"cnn_simple_k{ref_k}_c{c_fix}_dp{dp_fix:.1f}"
                               f"_{pool_fix}_lr{lr_str(lr_fix)}",
                        auc_a=auc_k, auc_b=auc_r, delta=dl, se=se, z=z, p=pv))
    holm_family(fam)
    nsig = sum(1 for r_ in fam if r_["p_adj"] < args.alpha)
    print(f"\nDeLong family vs reference {k_str(ref_k)} (round-1 pick): "
          f"{len(fam)} pairs, {nsig} significant (Holm, alpha={args.alpha})")
    for r_ in sorted(fam, key=lambda r_: r_["kernel"]):
        print(f"  {k_str(r_['kernel']):<4} vs {k_str(ref_k)}: "
              f"delta={r_['delta']:+.4f} se={r_['se']:.5f} p={r_['p']:.3g} "
              f"p_adj={r_['p_adj']:.3g} ({stars(r_['p_adj'])})")

    # ── all-pairs DeLong (delta = larger-k − smaller-k) ──
    allpairs = []
    for i, ka in enumerate(present):
        for kb in present[i + 1:]:
            auc_a, auc_b, _dl, se, _z, pv = delong_full(
                y, by_k[ka]["probs"], by_k[kb]["probs"])
            delta = auc_b - auc_a
            z = float(delta / se) if se > 0 else 0.0
            allpairs.append(dict(kernel_a=ka, kernel_b=kb,
                                 name_a=f"cnn_simple_k{ka}_c{c_fix}_dp{dp_fix:.1f}"
                                        f"_{pool_fix}_lr{lr_str(lr_fix)}",
                                 name_b=f"cnn_simple_k{kb}_c{c_fix}_dp{dp_fix:.1f}"
                                        f"_{pool_fix}_lr{lr_str(lr_fix)}",
                                 auc_a=auc_a, auc_b=auc_b, delta=delta,
                                 se=se, z=z, p=pv))
    holm_family(allpairs)
    print(f"all-pairs family: {len(allpairs)} pairs, "
          f"{sum(1 for r_ in allpairs if r_['p_adj'] < args.alpha)} significant (Holm)")

    # ── champion edge is data-driven: moves to a significant beater only ──
    beaters = [r_ for r_ in fam if r_["delta"] > 0 and r_["p_adj"] < args.alpha]
    champion_k = (max(beaters, key=lambda r_: r_["delta"])["kernel"]
                  if beaters else ref_k)
    best_swept = max(swept, key=lambda v: pooled[v])
    if beaters:
        verdict = (f"PICK CHANGES: {k_str(champion_k)} significantly beats "
                   f"{k_str(ref_k)} (p_adj {min(r_['p_adj'] for r_ in beaters):.2g})")
    else:
        verdict = (f"PICK HOLDS: no kernel significantly beats {k_str(ref_k)}; "
                   f"best other = {k_str(best_swept)} "
                   f"(pooled {pooled[best_swept]:.4f}, ns)")
    print(f"\n  VERDICT: {verdict}")

    # ── k17-vs-k19 duel: parsimony candidate ──
    duel = None
    if 17 in by_k and ref_k in by_k and 17 != ref_k:
        lo, hi = sorted([17, ref_k])
        row = next(r_ for r_ in allpairs
                   if {r_["kernel_a"], r_["kernel_b"]} == {17, ref_k})
        # report as k17 − ref_k (parsimony direction)
        d17 = pooled[17] - pooled[ref_k]
        se17, p17 = row["se"], row["p"]
        p17_adj = row["p_adj"]
        param_diff = (by_k[ref_k]["n_params"] - by_k[17]["n_params"]
                      if isinstance(by_k[ref_k]["n_params"], int)
                      and isinstance(by_k[17]["n_params"], int) else None)
        duel = dict(delta=d17, se=se17, p=p17, p_adj=p17_adj,
                    param_diff=param_diff)
        print(f"\n  DUEL parsimony, k17 vs {k_str(ref_k)}: delta(k17 − ref) "
              f"={d17:+.4f} se={se17:.5f} p={p17:.3g} p_adj={p17_adj:.3g} "
              f"({stars(p17_adj)})"
              + (f"; k17 uses {param_diff:,} fewer params"
                 if param_diff is not None else ""))

    # context: data-driven champion vs the ORIGINAL GAP champion (dp0.0 run)
    context = None
    orig = load_ext_json(args.orig_champion_glob)
    if orig is not None and len(orig["y"]) == len(y) and (orig["y"] == y).all():
        orig_auc = float(roc_auc_score(y, orig["probs"]))
        ch_delta = pooled[champion_k] - orig_auc
        _a, _b, _d, _se, _z, ch_p = delong_full(y, by_k[champion_k]["probs"],
                                               orig["probs"])
        context = dict(orig_auc=orig_auc, delta=ch_delta, p=ch_p,
                       file=Path(orig["file"]).name)
        print(f"  context: {k_str(champion_k)} pooled {pooled[champion_k]:.4f} vs "
              f"ORIGINAL GAP champion (dp0.0) {orig_auc:.4f} -> delta "
              f"{ch_delta:+.4f}, paired p={ch_p:.2g}")
    else:
        print("  WARN: original GAP champion JSON not found / rows differ — "
              "context comparison skipped")

    # ── figure ──
    run_dir = PROJECT_ROOT / "runs" / args.runtag
    plots_dir = run_dir / "plots"
    results_dir = run_dir / "results"
    plots_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    order = [ref_k] + sorted(swept, key=lambda v: -pooled[v])
    xs = list(range(len(order)))
    x_of = {v: i for i, v in enumerate(order)}
    vals = [pooled[v] for v in order]
    errs = [by_k[v]["fold_std"] for v in order]
    labels = []
    for v in order:
        if v == ref_k:
            labels.append(f"{k_str(v)}\n(reference,\nround-1 pick)")
        elif v == champion_k and beaters:
            labels.append(f"{k_str(v)}\n(champion:\nbeats ref)")
        elif v == best_swept and not beaters:
            labels.append(f"{k_str(v)}\n(highest\nother, ns)")
        else:
            labels.append(f"{k_str(v)}")

    fig, ax = plt.subplots(figsize=(max(10, len(order) * 1.15), 5.8))
    for x, v, a, e in zip(xs, order, vals, errs):
        if v == ref_k:  # round-1 pick: grey/hatched reference bar
            ax.bar(x, a, yerr=e, capsize=3, width=0.62, color=C_REF,
                   hatch="///", edgecolor="black",
                   linewidth=2.5 if champion_k == ref_k else 0.8)
        else:
            ax.bar(x, a, yerr=e, capsize=3, width=0.62, color=C_ESMC,
                   edgecolor="black", linewidth=2.5 if v == champion_k else 0.6)
    for x, a, e in zip(xs, vals, errs):
        ax.text(x, a + e + 0.006, f"{a:.3f}", ha="center", fontsize=8,
                fontweight="bold")
    _champion_brackets(ax, fam, x_of, x_of[ref_k], vals, args.alpha)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("AUC-ROC (pooled OOF; error bars = outer-fold std)")
    ax.set_ylim(0, 1.0)
    ax.axhline(0.5, color="gray", lw=0.8, ls=":")
    ax.grid(axis="y", alpha=0.3)
    ax.set_title(f"1-layer CNN kernel re-check at c{c_fix}, dp{dp_fix:.1f}, "
                 f"{pool_fix}, lr{lr_str(lr_fix)} on {args.data_label} windows\n"
                 f"(reference {k_str(ref_k)} = round-1 pick; bold edge = "
                 "champion, moves only on a significant beater)", fontsize=11)
    fig.tight_layout()
    png = plots_dir / "cnn_kernel_recheck_auc.png"
    fig.savefig(png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  wrote {png}")

    # bar CSV
    bar_csv = plots_dir / "cnn_kernel_recheck_auc.csv"
    with open(bar_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["kernel", "dropout", "pool", "lr",
                                           "model_key", "channels", "pooled_auc",
                                           "fold_std", "n_params", "reference",
                                           "champion", "file"])
        w.writeheader()
        for v in order:
            rec = by_k[v]
            w.writerow({"kernel": v, "dropout": f"{rec['dropout']:.1f}",
                        "pool": rec["pool"], "lr": f"{rec['lr']:g}",
                        "model_key": rec["model_key"], "channels": rec["channels"],
                        "pooled_auc": f"{pooled[v]:.6f}",
                        "fold_std": f"{rec['fold_std']:.6f}",
                        "n_params": rec["n_params"],
                        "reference": str(v == ref_k),
                        "champion": str(v == champion_k),
                        "file": Path(rec["file"]).name})
    print(f"  wrote {bar_csv}")

    # summary CSV (with the recorded-vs-model-key cross-check columns)
    summ_csv = results_dir / "cnn_kernel_recheck_summary.csv"
    with open(summ_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["kernel", "kernel_model_key_suffix",
                                           "kernel_match", "dropout", "pool", "lr",
                                           "model_key", "channels", "pooled_auc",
                                           "fold_std", "fold_aucs", "n_rows",
                                           "n_params", "file"])
        w.writeheader()
        for v in present:
            rec = by_k[v]
            w.writerow({"kernel": v,
                        "kernel_model_key_suffix": rec["kernel_model_key"],
                        "kernel_match": str(rec["tag_ok"]),
                        "dropout": f"{rec['dropout']:.1f}", "pool": rec["pool"],
                        "lr": f"{rec['lr']:g}",
                        "model_key": rec["model_key"], "channels": rec["channels"],
                        "pooled_auc": f"{pooled[v]:.6f}",
                        "fold_std": f"{rec['fold_std']:.6f}",
                        "fold_aucs": ";".join(f"{a:.6f}" for a in rec["fold_aucs"]),
                        "n_rows": len(y), "n_params": rec["n_params"],
                        "file": Path(rec["file"]).name})
    print(f"  wrote {summ_csv}")

    # vs-reference stats TSV
    stats_tsv = results_dir / "cnn_kernel_recheck_delong_stats.tsv"
    with open(stats_tsv, "w", newline="") as fh:
        fields = ["family", "kernel", "ref_kernel", "name_a", "name_b",
                  "auc_a", "auc_b", "delta", "se", "z", "p", "p_adj", "significant"]
        w = csv.DictWriter(fh, fieldnames=fields, delimiter="\t")
        w.writeheader()
        for r_ in sorted(fam, key=lambda r_: r_["kernel"]):
            w.writerow({"family": "vs_reference", "kernel": r_["kernel"],
                        "ref_kernel": r_["ref"],
                        "name_a": r_["name_a"], "name_b": r_["name_b"],
                        "auc_a": f"{r_['auc_a']:.6f}", "auc_b": f"{r_['auc_b']:.6f}",
                        "delta": f"{r_['delta']:+.6f}", "se": f"{r_['se']:.6f}",
                        "z": f"{r_['z']:.4f}", "p": f"{r_['p']:.3e}",
                        "p_adj": f"{r_['p_adj']:.3e}",
                        "significant": str(r_["p_adj"] < args.alpha)})
    print(f"  wrote {stats_tsv}")

    # all-pairs TSV
    ap_tsv = results_dir / "cnn_kernel_recheck_delong_allpairs.tsv"
    with open(ap_tsv, "w", newline="") as fh:
        fields = ["family", "kernel_a", "kernel_b", "name_a", "name_b",
                  "auc_a", "auc_b", "delta", "se", "z", "p", "p_adj", "significant"]
        w = csv.DictWriter(fh, fieldnames=fields, delimiter="\t")
        w.writeheader()
        for r_ in sorted(allpairs, key=lambda r_: (r_["kernel_a"], r_["kernel_b"])):
            w.writerow({"family": "allpairs", "kernel_a": r_["kernel_a"],
                        "kernel_b": r_["kernel_b"],
                        "name_a": r_["name_a"], "name_b": r_["name_b"],
                        "auc_a": f"{r_['auc_a']:.6f}", "auc_b": f"{r_['auc_b']:.6f}",
                        "delta": f"{r_['delta']:+.6f}", "se": f"{r_['se']:.6f}",
                        "z": f"{r_['z']:.4f}", "p": f"{r_['p']:.3e}",
                        "p_adj": f"{r_['p_adj']:.3e}",
                        "significant": str(r_["p_adj"] < args.alpha)})
    print(f"  wrote {ap_tsv}")

    # caption (house convention: lives OUTSIDE the figure, as .txt)
    cap = (f"1-layer CNN kernel re-check under the round-2 regime — "
           f"c{c_fix}, dropout {dp_fix:.1f}, pool {pool_fix}, lr "
           f"{lr_str(lr_fix)} on {args.data_label} windows (ESM-C-300M; flat "
           "6-fold). The round-1 kernel choice re-checked under meanmax. "
           "Bars: pooled out-of-fold AUC over 6 outer buckets (same vector "
           "DeLong tests); error bars: std of the 6 outer-fold AUCs. Grey "
           f"hatched bar: reference {k_str(ref_k)} = the round-1 pick, "
           "re-run in this campaign. Bold edge = champion — it stays on the "
           "reference unless a kernel significantly beats it (paired DeLong, "
           "Holm). Brackets ALWAYS drawn: bold black + stars when "
           "significant, light gray with p_adj when ns. Selection rule: the "
           "kernel pick changes ONLY on a significant beater; pooled paired "
           "DeLong decides — not nominal margins. "
           + (f"Parsimony duel: k17 vs {k_str(ref_k)} — delta(k17 − ref) "
              f"{duel['delta']:+.4f} (p_adj {duel['p_adj']:.2g}, "
              f"{stars(duel['p_adj'])})"
              + (f"; k17 uses {duel['param_diff']:,} fewer params "
                 f"({by_k[17]['n_params']:,} vs {by_k[ref_k]['n_params']:,})"
                 if duel["param_diff"] is not None else "")
              + ". " if duel is not None else "")
           + (f"Reproduction: {k_str(ref_k)} pooled {pooled[ref_k]:.4f} vs the "
              f"lr campaign's 3e-4 arm {repro['lr_auc']:.4f} -> delta "
              f"{repro['delta']:+.4f}; {repro['n_ident']}/{repro['n_folds']} "
              f"fold AUCs bit-identical, max fold drift "
              f"{repro['max_drift']:.4f} (cross-node rerun — same config, "
              "different compute node). " if repro is not None else "")
           + (f"Context: {k_str(champion_k)} pooled {pooled[champion_k]:.4f} vs "
              f"the ORIGINAL GAP champion (dp0.0) {context['orig_auc']:.4f}: "
              f"delta {context['delta']:+.4f} (paired p={context['p']:.2g}). "
              if context is not None else "")
           + f"VERDICT: {verdict}. "
           "y-axis 0-1; chance = 0.5. Ignores F1/MCC (fixed 0.5 threshold).")
    cap_txt = plots_dir / "cnn_kernel_recheck_auc_caption.txt"
    cap_txt.write_text(cap + "\n")
    print(f"  wrote {cap_txt}")
    print("\n" + "=" * 60 + "\n  CAPTION (paste below the figure):\n" + "=" * 60)
    print(cap)
    print("=" * 60)


if __name__ == "__main__":
    main()
