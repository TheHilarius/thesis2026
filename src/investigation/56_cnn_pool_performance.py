#!/usr/bin/env python3
"""56_cnn_pool_performance.py — 1-layer CNN pooling sweep at the champion config.

Round-2 headline of the CNN campaign: pooling strategy swept at the standing
champion config — cnn_simple k19 @ c128, dropout 0.2, 05a defaults
(lr 1e-3, bs 256), flat 6-fold h6_pepcut1. Bars: mean (GAP reference),
then swept pools by pooled AUC desc.

  * REFERENCE = mean (GAP), the standing default, re-run in this campaign.
    Grey/hatched bar labelled "reference: mean/GAP (default)"; it carries
    the champion styling (bold edge) UNLESS a swept pool significantly
    beats it — the bold edge is data-driven and moves to a significant
    beater only.
  * DeLong family = each swept pool vs the reference (Holm over the
    family); brackets ALWAYS drawn (bold black + stars when significant,
    light gray with p_adj printed when ns).
  * The two winners are separated prominently: the meanmax-vs-max pair is
    reported as a dedicated block (paired DeLong + fold dominance —
    wins/6 + one-sided sign-test p) and noted in the caption.
  * Reproduction: pool=mean is a same-seeds rerun of the dropout
    campaign's dp run — pooled delta + count of bit-identical fold AUCs
    (GPU drift folds) printed + captioned.
  * Context: the data-driven champion's pooled AUC vs the ORIGINAL GAP
    champion (channel-sweep c128, dp0.0) via paired pooled DeLong.
  * Interpretation (labelled as such in the caption): max/meanmax sidestep
    pad dilution — naive GAP averages all 19 window positions incl. padding
    columns, diluting the signal; max/meanmax select the strongest
    activations per channel instead.
  * Titles/labels are DATA-DRIVEN (kernel, channels, dropout, pool read
    from the JSONs; pool cross-checked against the pool{X} subdir tag).

Inputs: cv_results_*.json under --run-dirs, one per pool value, located at
pool*/models/cnn/ (or models/cnn/). Latest timestamp wins per pool.

Outputs (default --runtag cnn_pool):
    runs/<runtag>/plots/cnn_pool_auc.png            (bars + always-drawn brackets)
    runs/<runtag>/plots/cnn_pool_auc.csv            (bar values)
    runs/<runtag>/plots/cnn_pool_auc_caption.txt    (caption; house convention: outside)
    runs/<runtag>/results/cnn_pool_summary.csv     (incl. pool/dropout cross-checks)
    runs/<runtag>/results/cnn_pool_delong_stats.tsv (vs-reference family, Holm)
    runs/<runtag>/results/cnn_pool_delong_allpairs.tsv

Usage (repo root):
    python src/investigation/56_cnn_pool_performance.py \\
        --run-dirs runs/cnn_sweep/pool_dp0.2 --runtag cnn_sweep/pool_dp0.2 \\
        --data-label "flank5 rmdup h6_pepcut1, flat 6-fold, 30/5, perfold"

Stats code copied verbatim from 35_cnn_kernel_performance.py (which copied
it from 18_encodings_sweep_delong.py — whose import chain is broken
upstream). Bracket helper mirrors 37/55's _champion_brackets (always drawn).
"""

import argparse
import csv
import glob
import json
import re
import sys
from math import comb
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

POOL_DIR_RE = re.compile(r"pool([a-z]+)")
DEFAULT_DP_REF_GLOB = "runs/cnn_sweep/dropout/dp{dp:.1f}/models/cnn/cv_results_*.json"
DEFAULT_ORIG_GLOB = ("runs/cnn_sweep/channels/models/cnn/"
                     "cv_results_cnn_simple_k19_c128_*.json")


def sign_p_greater(k, n):
    """One-sided sign-test p-value: P(>= k wins out of n) under p=0.5."""
    return float(sum(comb(n, i) for i in range(k, n + 1)) * (0.5 ** n))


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
        for pat in ("pool*/models/cnn/cv_results_*.json", "pool*/models/*/cv_results_*.json",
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


def load_pool_json(path):
    """One pool-sweep JSON -> record keyed by pool; None if no pool found.
    Authoritative pool = config.hyperparameters.pool (fallback:
    pool_override); subdir tag pool{X} recorded for cross-check."""
    with open(path) as fh:
        r = json.load(fh)
    cfg = r.get("config") or {}
    hyp = cfg.get("hyperparameters") or {}
    pool = hyp.get("pool", hyp.get("pool_override", cfg.get("pool")))
    m = POOL_DIR_RE.search(str(path))
    pool_tag = m.group(1) if m else None
    if pool is None and pool_tag is None:
        return None
    if pool is None:
        pool = pool_tag  # subdir fallback only
    pool = str(pool)
    y, probs, fold_aucs = _pool_vectors(r)
    n_params = cfg.get("n_params", hyp.get("n_params", ""))
    return {
        "pool": pool,
        "pool_tag": pool_tag,
        "tag_ok": (pool_tag is None) or (pool_tag == pool),
        "dropout": _float_or_none(hyp.get("dropout", hyp.get("dropout_override"))),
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
    """Any single campaign JSON (reproduction / original-champion context).
    Returns a pooled record or None."""
    xs = sorted(glob.glob(str(PROJECT_ROOT / pattern)))
    if not xs:
        return None
    with open(xs[-1]) as fh:
        r = json.load(fh)
    y, probs, fold_aucs = _pool_vectors(r)
    return {"file": xs[-1], "y": y, "probs": probs, "fold_aucs": fold_aucs}


# ── plotting helpers (mirrors 37/55's _champion_brackets — always drawn) ─
def _champion_brackets(ax, fam, x_of, anchor_x, values, alpha=0.05, fontsize=7.0):
    """ALWAYS-drawn vs-reference brackets: bold black + stars when
    significant (Holm), light gray with p_adj printed when ns. Widest span
    on top; fits under y=0.97 on the 0-1 axis. Rows carry 'pool'."""
    if not fam:
        return
    pairs = []
    for pr in fam:
        xa, xb = sorted((x_of[pr["pool"]], anchor_x))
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
        description="CNN pooling sweep at the champion config: pooled-OOF bars + "
                    "always-drawn paired DeLong vs the mean/GAP reference")
    ap.add_argument("--ref", default="mean",
                    help="reference pool = the standing default (default: mean/GAP). "
                         "The DeLong family anchors here.")
    ap.add_argument("--run-dirs", nargs="*", default=None,
                    help="run dirs holding pool*/models/cnn/cv_results JSONs "
                         "(default: runs/cnn_sweep/pool_dp0.2)")
    ap.add_argument("--runtag", default="cnn_pool")
    ap.add_argument("--dp-ref-glob", default=DEFAULT_DP_REF_GLOB,
                    help="glob of the dropout-campaign dp JSON for the "
                         "reproduction delta ({dp} substituted data-driven)")
    ap.add_argument("--orig-champion-glob", default=DEFAULT_ORIG_GLOB,
                    help="glob of the ORIGINAL GAP champion JSON for context "
                         "(default: channel-sweep c128)")
    ap.add_argument("--alpha", type=float, default=ALPHA)
    ap.add_argument("--data-label", default="flank5-19mer",
                    help="data variant label for title/caption")
    args = ap.parse_args()

    run_dirs = args.run_dirs if args.run_dirs else ["runs/cnn_sweep/pool_dp0.2"]
    files = find_jsons(run_dirs)
    print(f"Run dirs: {run_dirs}\nFound {len(files)} cv_results JSONs")
    if not files:
        raise SystemExit("No cv_results_*.json found under given run dirs.")

    # load + dedupe per pool, latest timestamp wins
    by_pool = {}
    for f in files:
        try:
            rec = load_pool_json(f)
        except (OSError, ValueError, KeyError) as e:
            print(f"  WARN: unreadable {f} ({e}) — skipped")
            continue
        if rec is None:
            print(f"  WARN: no pool tag in {f} — skipped")
            continue
        prev = by_pool.get(rec["pool"])
        if prev is None or rec["timestamp"] >= prev["timestamp"]:
            by_pool[rec["pool"]] = rec

    if not by_pool:
        raise SystemExit("No usable pool JSONs loaded.")
    ref_pool = str(args.ref)
    present = sorted(by_pool)
    swept = [p for p in present if p != ref_pool]
    print(f"  loaded {len(present)} pool values: " + " ".join(present))
    if ref_pool not in by_pool:
        raise SystemExit(f"--ref {ref_pool!r} not among loaded pools {present}.")
    if not swept:
        raise SystemExit("Only the reference pool loaded — nothing to test.")

    # cross-checks: recorded pool vs subdir tag; dropout/kernel/channels consistency
    for p in present:
        rec = by_pool[p]
        flag = "OK" if rec["tag_ok"] else "MISMATCH"
        print(f"  pool={p:<10} json pool={p} subdir tag={rec['pool_tag']} "
              f"dropout={rec['dropout']} [{flag}]")
    dps = {by_pool[p]["dropout"] for p in present}
    if None in dps or len(dps) != 1:
        raise SystemExit(f"Inconsistent/missing dropout across pool JSONs: {sorted(dps, key=str)} "
                         "— a single sweep dropout is required (data-driven title).")
    dp_fix = dps.pop()
    kfix = {by_pool[p]["kernel"] for p in present}
    cfix = {by_pool[p]["channels"] for p in present}
    if None in kfix or len(kfix) != 1 or None in cfix or len(cfix) != 1:
        raise SystemExit(f"Inconsistent/missing kernel/channels across JSONs: "
                         f"k={sorted(kfix, key=str)} c={sorted(cfix, key=str)} "
                         "— data-driven title needs one config.")
    k_fix, c_fix = kfix.pop(), cfix.pop()

    # row-identity check: all pools must share the same pooled y_true
    ref_y = by_pool[present[0]]["y"]
    for p in present[1:]:
        yp = by_pool[p]["y"]
        if len(yp) != len(ref_y) or not (yp == ref_y).all():
            raise SystemExit(
                f"Row-identity FAILED: pool={p} y_true differs from "
                f"{present[0]} (folds/labels differ — DeLong invalid)")
    print(f"  row-identity OK: {len(ref_y)} pooled rows shared across "
          f"{len(present)} pools; config k{k_fix} c{c_fix} dp{dp_fix:.1f}")
    y = ref_y

    # pooled OOF AUC per pool (+ assert vs DeLong AUC)
    pooled = {}
    for p in present:
        rec = by_pool[p]
        a = float(roc_auc_score(y, rec["probs"]))
        auc_d, _, _ = delong_test(y, rec["probs"], rec["probs"])[:3]
        assert abs(a - auc_d) < 1e-9, f"pool={p}: sklearn AUC != DeLong AUC"
        rec["pooled_auc"] = a
        pooled[p] = a
        print(f"  {p:<10} {rec['model_key']:<22} pooled AUC={a:.4f} "
              f"fold-std={rec['fold_std']:.4f} n_params={rec['n_params']}  "
              f"{Path(rec['file']).name}")

    # reproduction: ref (mean/GAP) vs the dropout-campaign dp run (same seeds)
    repro = None
    dp_glob = args.dp_ref_glob.format(dp=dp_fix)
    dpr = load_ext_json(dp_glob)
    if dpr is not None and len(dpr["y"]) == len(y) and (dpr["y"] == y).all():
        dp_auc = float(roc_auc_score(y, dpr["probs"]))
        ident = sum(1 for a, b in zip(by_pool[ref_pool]["fold_aucs"], dpr["fold_aucs"])
                    if a == b)
        repro = dict(dp_auc=dp_auc, delta=pooled[ref_pool] - dp_auc,
                     n_ident=ident, n_folds=len(dpr["fold_aucs"]),
                     file=Path(dpr["file"]).name)
        print(f"  reproduction: pool={ref_pool} pooled {pooled[ref_pool]:.4f} vs "
              f"dropout-campaign dp{dp_fix:.1f} {dp_auc:.4f} -> delta "
              f"{repro['delta']:+.4f}; bit-identical folds "
              f"{repro['n_ident']}/{repro['n_folds']} (rest = GPU drift)")
    else:
        print("  WARN: dropout-campaign dp JSON not found / rows differ — "
              "reproduction delta skipped")

    # ── DeLong family: each swept pool vs the reference (Holm) ──
    pr_ = by_pool[ref_pool]["probs"]
    fam = []
    for p in swept:
        auc_p, auc_r, dl, se, z, pv = delong_full(y, by_pool[p]["probs"], pr_)
        fam.append(dict(pool=p, ref=ref_pool,
                        name_a=f"cnn_simple_k{k_fix}_c{c_fix}_dp{dp_fix:.1f}_{p}",
                        name_b=f"cnn_simple_k{k_fix}_c{c_fix}_dp{dp_fix:.1f}_{ref_pool}",
                        auc_a=auc_p, auc_b=auc_r, delta=dl, se=se, z=z, p=pv))
    holm_family(fam)
    nsig = sum(1 for r_ in fam if r_["p_adj"] < args.alpha)
    print(f"\nDeLong family vs reference {ref_pool} (GAP default): "
          f"{len(fam)} pairs, {nsig} significant (Holm, alpha={args.alpha})")
    for r_ in sorted(fam, key=lambda r_: r_["pool"]):
        print(f"  {r_['pool']:<10} vs {ref_pool}: delta={r_['delta']:+.4f} "
              f"se={r_['se']:.5f} p={r_['p']:.3g} p_adj={r_['p_adj']:.3g} "
              f"({stars(r_['p_adj'])})")

    # ── all-pairs DeLong (delta = b − a in sorted-pool order) ──
    allpairs = []
    for i, pa in enumerate(present):
        for pb in present[i + 1:]:
            auc_a, auc_b, _dl, se, _z, pv = delong_full(
                y, by_pool[pa]["probs"], by_pool[pb]["probs"])
            delta = auc_b - auc_a
            z = float(delta / se) if se > 0 else 0.0
            allpairs.append(dict(pool_a=pa, pool_b=pb,
                                 name_a=f"cnn_simple_k{k_fix}_c{c_fix}_dp{dp_fix:.1f}_{pa}",
                                 name_b=f"cnn_simple_k{k_fix}_c{c_fix}_dp{dp_fix:.1f}_{pb}",
                                 auc_a=auc_a, auc_b=auc_b, delta=delta,
                                 se=se, z=z, p=pv))
    holm_family(allpairs)
    print(f"all-pairs family: {len(allpairs)} pairs, "
          f"{sum(1 for r_ in allpairs if r_['p_adj'] < args.alpha)} significant (Holm)")

    # ── the two winners, separated: meanmax-vs-max dedicated block ──
    duel = None
    if "meanmax" in by_pool and "max" in by_pool:
        row = next(r_ for r_ in allpairs
                   if {r_["pool_a"], r_["pool_b"]} == {"meanmax", "max"})
        fa = by_pool["meanmax"]["fold_aucs"]
        fb = by_pool["max"]["fold_aucs"]
        wins = sum(1 for a, b in zip(fa, fb) if a > b)
        losses = sum(1 for a, b in zip(fa, fb) if a < b)
        n_f = len(fa)
        sign_p = (sign_p_greater(wins, n_f) if wins >= losses
                  else sign_p_greater(losses, n_f))
        duel = dict(row=row, wins=wins, losses=losses, n_folds=n_f, sign_p=sign_p)
        print(f"\n  DUEL meanmax vs max: delta={row['delta']:+.4f} (meanmax − max) "
              f"se={row['se']:.5f} p={row['p']:.3g} p_adj={row['p_adj']:.3g} "
              f"({stars(row['p_adj'])}); fold dominance: meanmax wins "
              f"{wins}/{n_f} folds, one-sided sign-test p={sign_p:.3g}")
        if pooled["meanmax"] < pooled["max"]:
            print("  NOTE: pooled AUC favors max — duel direction reported as-is")

    # ── champion edge is data-driven: moves to a significant beater only ──
    beaters = [r_ for r_ in fam if r_["delta"] > 0 and r_["p_adj"] < args.alpha]
    champion_pool = (max(beaters, key=lambda r_: r_["delta"])["pool"]
                     if beaters else ref_pool)
    best_swept = max(swept, key=lambda d: pooled[d])
    if beaters:
        verdict = (f"DEFAULT DOES NOT STAND: {champion_pool} significantly beats "
                   f"{ref_pool} (p_adj {min(r_['p_adj'] for r_ in beaters):.2g})")
    else:
        verdict = (f"DEFAULT STANDS: no swept pool significantly beats {ref_pool}; "
                   f"best swept = {best_swept} (pooled {pooled[best_swept]:.4f}, ns)")
    print(f"\n  VERDICT: {verdict}")

    # context: data-driven champion vs the ORIGINAL GAP champion (dp0.0 run)
    context = None
    orig = load_ext_json(args.orig_champion_glob)
    if orig is not None and len(orig["y"]) == len(y) and (orig["y"] == y).all():
        orig_auc = float(roc_auc_score(y, orig["probs"]))
        ch_delta = pooled[champion_pool] - orig_auc
        _a, _b, _d, _se, _z, ch_p = delong_full(y, by_pool[champion_pool]["probs"],
                                               orig["probs"])
        context = dict(orig_auc=orig_auc, delta=ch_delta, p=ch_p,
                       file=Path(orig["file"]).name)
        print(f"  context: champion {champion_pool} pooled {pooled[champion_pool]:.4f} "
              f"vs ORIGINAL GAP champion (dp0.0) {orig_auc:.4f} -> delta "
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

    order = [ref_pool] + sorted(swept, key=lambda d: -pooled[d])
    xs = list(range(len(order)))
    x_of = {p: i for i, p in enumerate(order)}
    vals = [pooled[p] for p in order]
    errs = [by_pool[p]["fold_std"] for p in order]
    labels = []
    for p in order:
        if p == ref_pool:
            labels.append(f"{p}\n(reference,\nGAP default)")
        elif p == champion_pool and beaters:
            labels.append(f"{p}\n(champion:\nbeats default)")
        elif p == best_swept and not beaters:
            labels.append(f"{p}\n(highest\nswept, ns)")
        else:
            labels.append(f"{p}")

    fig, ax = plt.subplots(figsize=(max(7, len(order) * 1.9), 5.8))
    for x, p, v, e in zip(xs, order, vals, errs):
        if p == ref_pool:  # standing default: grey/hatched reference bar
            ax.bar(x, v, yerr=e, capsize=3, width=0.62, color=C_REF,
                   hatch="///", edgecolor="black",
                   linewidth=2.5 if champion_pool == ref_pool else 0.8)
        else:
            ax.bar(x, v, yerr=e, capsize=3, width=0.62, color=C_ESMC,
                   edgecolor="black", linewidth=2.5 if p == champion_pool else 0.6)
    for x, v, e in zip(xs, vals, errs):
        ax.text(x, v + e + 0.006, f"{v:.3f}", ha="center", fontsize=8.5,
                fontweight="bold")
    _champion_brackets(ax, fam, x_of, x_of[ref_pool], vals, args.alpha)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("AUC-ROC (pooled OOF; error bars = outer-fold std)")
    ax.set_ylim(0, 1.0)
    ax.axhline(0.5, color="gray", lw=0.8, ls=":")
    ax.grid(axis="y", alpha=0.3)
    ax.set_title(f"1-layer CNN pooling sweep at k{k_fix}, c{c_fix}, dp{dp_fix:.1f} "
                 f"on {args.data_label} windows\n"
                 f"(reference {ref_pool}/GAP = standing default; bold edge = "
                 "champion, moves only on a significant beater)", fontsize=11)
    fig.tight_layout()
    png = plots_dir / "cnn_pool_auc.png"
    fig.savefig(png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  wrote {png}")

    # bar CSV
    bar_csv = plots_dir / "cnn_pool_auc.csv"
    with open(bar_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["pool", "dropout", "model_key", "kernel",
                                          "channels", "pooled_auc", "fold_std",
                                          "reference", "champion", "file"])
        w.writeheader()
        for p in order:
            rec = by_pool[p]
            w.writerow({"pool": p, "dropout": f"{rec['dropout']:.1f}",
                        "model_key": rec["model_key"], "kernel": rec["kernel"],
                        "channels": rec["channels"],
                        "pooled_auc": f"{pooled[p]:.6f}",
                        "fold_std": f"{rec['fold_std']:.6f}",
                        "reference": str(p == ref_pool),
                        "champion": str(p == champion_pool),
                        "file": Path(rec["file"]).name})
    print(f"  wrote {bar_csv}")

    # summary CSV (with the recorded-vs-subdir cross-check columns)
    summ_csv = results_dir / "cnn_pool_summary.csv"
    with open(summ_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["pool", "pool_subdir_tag",
                                           "pool_recorded_json", "pool_tag_match",
                                           "dropout_recorded_json", "model_key",
                                           "kernel", "channels", "pooled_auc",
                                           "fold_std", "fold_aucs", "n_rows",
                                           "n_params", "file"])
        w.writeheader()
        for p in present:
            rec = by_pool[p]
            w.writerow({"pool": p,
                        "pool_subdir_tag": rec["pool_tag"] or "",
                        "pool_recorded_json": p,
                        "pool_tag_match": str(rec["tag_ok"]),
                        "dropout_recorded_json": f"{rec['dropout']:.1f}",
                        "model_key": rec["model_key"], "kernel": rec["kernel"],
                        "channels": rec["channels"],
                        "pooled_auc": f"{pooled[p]:.6f}",
                        "fold_std": f"{rec['fold_std']:.6f}",
                        "fold_aucs": ";".join(f"{a:.6f}" for a in rec["fold_aucs"]),
                        "n_rows": len(y), "n_params": rec["n_params"],
                        "file": Path(rec["file"]).name})
    print(f"  wrote {summ_csv}")

    # vs-reference stats TSV
    stats_tsv = results_dir / "cnn_pool_delong_stats.tsv"
    with open(stats_tsv, "w", newline="") as fh:
        fields = ["family", "pool", "ref_pool", "name_a", "name_b",
                  "auc_a", "auc_b", "delta", "se", "z", "p", "p_adj", "significant"]
        w = csv.DictWriter(fh, fieldnames=fields, delimiter="\t")
        w.writeheader()
        for r_ in sorted(fam, key=lambda r_: r_["pool"]):
            w.writerow({"family": "vs_reference", "pool": r_["pool"],
                        "ref_pool": r_["ref"],
                        "name_a": r_["name_a"], "name_b": r_["name_b"],
                        "auc_a": f"{r_['auc_a']:.6f}", "auc_b": f"{r_['auc_b']:.6f}",
                        "delta": f"{r_['delta']:+.6f}", "se": f"{r_['se']:.6f}",
                        "z": f"{r_['z']:.4f}", "p": f"{r_['p']:.3e}",
                        "p_adj": f"{r_['p_adj']:.3e}",
                        "significant": str(r_["p_adj"] < args.alpha)})
    print(f"  wrote {stats_tsv}")

    # all-pairs TSV
    ap_tsv = results_dir / "cnn_pool_delong_allpairs.tsv"
    with open(ap_tsv, "w", newline="") as fh:
        fields = ["family", "pool_a", "pool_b", "name_a", "name_b",
                  "auc_a", "auc_b", "delta", "se", "z", "p", "p_adj", "significant"]
        w = csv.DictWriter(fh, fieldnames=fields, delimiter="\t")
        w.writeheader()
        for r_ in sorted(allpairs, key=lambda r_: (r_["pool_a"], r_["pool_b"])):
            w.writerow({"family": "allpairs", "pool_a": r_["pool_a"],
                        "pool_b": r_["pool_b"],
                        "name_a": r_["name_a"], "name_b": r_["name_b"],
                        "auc_a": f"{r_['auc_a']:.6f}", "auc_b": f"{r_['auc_b']:.6f}",
                        "delta": f"{r_['delta']:+.6f}", "se": f"{r_['se']:.6f}",
                        "z": f"{r_['z']:.4f}", "p": f"{r_['p']:.3e}",
                        "p_adj": f"{r_['p_adj']:.3e}",
                        "significant": str(r_["p_adj"] < args.alpha)})
    print(f"  wrote {ap_tsv}")

    # caption (house convention: lives OUTSIDE the figure, as .txt)
    cap = (f"1-layer CNN pooling sweep at the champion config k{k_fix}, "
           f"c{c_fix}, dropout {dp_fix:.1f} on {args.data_label} windows "
           "(ESM-C-300M; 05a defaults: lr 1e-3, bs 256, flat 6-fold). Bars: "
           "pooled out-of-fold AUC over 6 outer buckets (same vector DeLong "
           "tests); error bars: std of the 6 outer-fold AUCs. Grey hatched "
           f"bar: reference {ref_pool}/GAP = the standing default, re-run in "
           "this campaign with the same per-fold seeds. Bold edge = champion "
           "— it stays on the reference unless a swept pool significantly "
           "beats it (paired DeLong, Holm). Brackets ALWAYS drawn: bold "
           "black + stars when significant, light gray with p_adj when ns. "
           "Selection rule: keep the reference unless a black bracket "
           "appears. "
           + (f"Duel of the winners: meanmax vs max — paired delta "
              f"{duel['row']['delta']:+.4f} (p_adj {duel['row']['p_adj']:.2g}); "
              f"meanmax wins {duel['wins']}/{duel['n_folds']} outer folds "
              f"(sign dominance; one-sided sign-test p={duel['sign_p']:.3g}). "
              if duel is not None else "")
           + (f"Reproduction: {ref_pool} pooled {pooled[ref_pool]:.4f} vs the "
              f"dropout-campaign dp{dp_fix:.1f} run {repro['dp_auc']:.4f} -> "
              f"delta {repro['delta']:+.4f}; {repro['n_ident']}/{repro['n_folds']} "
              "fold AUCs bit-identical, the rest fold-level GPU drift "
              "(same seeds). " if repro is not None else "")
           + (f"Context: champion {champion_pool} pooled "
              f"{pooled[champion_pool]:.4f} vs the ORIGINAL GAP champion "
              f"(dp0.0) {context['orig_auc']:.4f}: delta {context['delta']:+.4f} "
              f"(paired p={context['p']:.2g}). " if context is not None else "")
           + "Working interpretation (INTERPRETATION, not a tested claim): "
           "naive GAP averages all 19 window positions incl. padding "
           "columns, diluting the signal; max/meanmax instead select the "
           "strongest per-channel activations, sidestepping pad dilution. "
           f"VERDICT: {verdict}. "
           "y-axis 0-1; chance = 0.5. Ignores F1/MCC (fixed 0.5 threshold).")
    cap_txt = plots_dir / "cnn_pool_auc_caption.txt"
    cap_txt.write_text(cap + "\n")
    print(f"  wrote {cap_txt}")
    print("\n" + "=" * 60 + "\n  CAPTION (paste below the figure):\n" + "=" * 60)
    print(cap)
    print("=" * 60)


if __name__ == "__main__":
    main()
