#!/usr/bin/env python3
"""57_cnn_lr_performance.py — 1-layer CNN learning-rate sweep at the carried anchor.

Round-2 FINAL sweep of the CNN campaign: lr swept at the carried champion
config — cnn_simple k19 @ c128, dropout 0.2, pool meanmax, flat 6-fold
h6pepcut1, 05a defaults (bs 256, epochs 30, patience 5). Bars: lr1e-3
(05a default reference), then swept lr values by pooled AUC desc.

  * REFERENCE = lr1e-3, the 05a default at the carried config, re-run in
    this campaign. Grey/hatched bar labelled "reference: lr 1e-3
    (default)"; it carries the champion styling (bold edge) UNLESS a swept
    lr significantly beats it — the bold edge is data-driven and moves to
    a significant beater only.
  * DeLong family = each swept lr vs the reference (Holm over the
    family); brackets ALWAYS drawn (bold black + stars when significant,
    light gray with p_adj printed when ns). Round-2 protocol note: pooled
    paired DeLong decides — not nominal margins or fold sign-counts.
  * If lr3e-4 significantly beats the reference, the 3e-4-vs-1e-4 pair
    (the two top arms) gets a dedicated row + caption note.
  * Reproduction: lr1e-3 is a same-seeds rerun of the pool campaign's
    meanmax arm — pooled delta + count of bit-identical fold AUCs
    (GPU drift folds) printed + captioned.
  * Context: the data-driven champion's pooled AUC vs the ORIGINAL GAP
    champion (channel-sweep c128, dp0.0) via paired pooled DeLong.
  * Titles/labels are DATA-DRIVEN (kernel, channels, dropout, pool, lr,
    batch size read from the JSONs; lr cross-checked against the lr{X}
    subdir tag).

Inputs: cv_results_*.json under --run-dirs, one per lr value, located at
lr*/models/cnn/ (or models/cnn/). Latest timestamp wins per lr.

Outputs (default --runtag cnn_lr):
    runs/<runtag>/plots/cnn_lr_auc.png            (bars + always-drawn brackets)
    runs/<runtag>/plots/cnn_lr_auc.csv            (bar values)
    runs/<runtag>/plots/cnn_lr_auc_caption.txt    (caption; house convention: outside)
    runs/<runtag>/results/cnn_lr_summary.csv      (incl. lr/dropout/pool cross-checks)
    runs/<runtag>/results/cnn_lr_delong_stats.tsv (vs-reference family, Holm)
    runs/<runtag>/results/cnn_lr_delong_allpairs.tsv

Usage (repo root):
    python src/investigation/57_cnn_lr_performance.py \\
        --run-dirs runs/cnn_sweep/lr_dp0.2_poolmeanmax \\
        --runtag cnn_sweep/lr_dp0.2_poolmeanmax \\
        --data-label "flank5 rmdup h6_pepcut1, flat 6-fold, 30/5, perfold"

Stats code copied verbatim from 35_cnn_kernel_performance.py (which copied
it from 18_encodings_sweep_delong.py — whose import chain is broken
upstream). Bracket helper mirrors 37/55/56's _champion_brackets.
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

LR_DIR_RE = re.compile(r"lr([0-9]+(?:[eE][+-]?\d+)?|(?:\d*\.\d+))")
DEFAULT_MM_REF_GLOB = ("runs/cnn_sweep/pool_dp0.2/poolmeanmax/models/cnn/"
                        "cv_results_*.json")
DEFAULT_ORIG_GLOB = ("runs/cnn_sweep/channels/models/cnn/"
                     "cv_results_cnn_simple_k19_c128_*.json")


def lr_str(v):
    """0.001 -> '1e-3' (sweep notation; matches the lr{X} subdir tags)."""
    s = f"{v:.0e}"
    return s.replace("e-0", "e-").replace("e+0", "e+")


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
        for pat in ("lr*/models/cnn/cv_results_*.json", "lr*/models/*/cv_results_*.json",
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


def load_lr_json(path):
    """One lr-sweep JSON -> record keyed by lr; None if no lr found.
    Authoritative lr = config.lr (top-level; fallback lr_override); subdir
    tag lr{X} recorded for cross-check."""
    with open(path) as fh:
        r = json.load(fh)
    cfg = r.get("config") or {}
    hyp = cfg.get("hyperparameters") or {}
    lr = _float_or_none(cfg.get("lr", cfg.get("lr_override")))
    m = LR_DIR_RE.search(str(path))
    lr_tag = _float_or_none(m.group(1)) if m else None
    lr_tag_raw = m.group(1) if m else None
    if lr is None and lr_tag is None:
        return None
    if lr is None:
        lr = lr_tag  # subdir fallback only
    y, probs, fold_aucs = _pool_vectors(r)
    n_params = cfg.get("n_params", hyp.get("n_params", ""))
    return {
        "lr": float(lr),
        "lr_tag": lr_tag,
        "lr_tag_raw": lr_tag_raw,
        "tag_ok": (lr_tag is None) or (abs(lr_tag - lr) < 1e-12),
        "dropout": _float_or_none(hyp.get("dropout", hyp.get("dropout_override"))),
        "pool": hyp.get("pool", hyp.get("pool_override", cfg.get("pool"))),
        "kernel": _int_or_none(hyp.get("kernel", cfg.get("kernel"))),
        "channels": _int_or_none(hyp.get("channels", cfg.get("channels"))),
        "batch_size": _int_or_none(cfg.get("batch_size")),
        "epochs": _int_or_none(cfg.get("epochs")),
        "patience": _int_or_none(cfg.get("patience")),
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


# ── plotting helpers (mirrors 37/55/56's _champion_brackets — always drawn)
def _champion_brackets(ax, fam, x_of, anchor_x, values, alpha=0.05, fontsize=7.0):
    """ALWAYS-drawn vs-reference brackets: bold black + stars when
    significant (Holm), light gray with p_adj printed when ns. Widest span
    on top; fits under y=0.97 on the 0-1 axis. Rows carry 'lr'."""
    if not fam:
        return
    pairs = []
    for pr in fam:
        xa, xb = sorted((x_of[pr["lr"]], anchor_x))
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
        description="CNN learning-rate sweep at the carried champion config: pooled-OOF "
                    "bars + always-drawn paired DeLong vs the lr1e-3 reference")
    ap.add_argument("--ref", default="1e-3",
                    help="reference lr = the 05a default (default: 1e-3). "
                         "The DeLong family anchors here.")
    ap.add_argument("--run-dirs", nargs="*", default=None,
                    help="run dirs holding lr*/models/cnn/cv_results JSONs "
                         "(default: runs/cnn_sweep/lr_dp0.2_poolmeanmax)")
    ap.add_argument("--runtag", default="cnn_lr")
    ap.add_argument("--mm-ref-glob", default=DEFAULT_MM_REF_GLOB,
                    help="glob of the pool campaign's meanmax JSON for the "
                         "reproduction delta")
    ap.add_argument("--orig-champion-glob", default=DEFAULT_ORIG_GLOB,
                    help="glob of the ORIGINAL GAP champion JSON for context "
                         "(default: channel-sweep c128)")
    ap.add_argument("--alpha", type=float, default=ALPHA)
    ap.add_argument("--data-label", default="flank5-19mer",
                    help="data variant label for title/caption")
    args = ap.parse_args()

    ref_lr = _float_or_none(args.ref)
    if ref_lr is None:
        raise SystemExit(f"Cannot parse --ref {args.ref!r} as a learning rate.")
    run_dirs = args.run_dirs if args.run_dirs else ["runs/cnn_sweep/lr_dp0.2_poolmeanmax"]
    files = find_jsons(run_dirs)
    print(f"Run dirs: {run_dirs}\nFound {len(files)} cv_results JSONs")
    if not files:
        raise SystemExit("No cv_results_*.json found under given run dirs.")

    # load + dedupe per lr, latest timestamp wins
    by_lr = {}
    for f in files:
        try:
            rec = load_lr_json(f)
        except (OSError, ValueError, KeyError) as e:
            print(f"  WARN: unreadable {f} ({e}) — skipped")
            continue
        if rec is None:
            print(f"  WARN: no lr tag in {f} — skipped")
            continue
        prev = by_lr.get(rec["lr"])
        if prev is None or rec["timestamp"] >= prev["timestamp"]:
            by_lr[rec["lr"]] = rec

    if not by_lr:
        raise SystemExit("No usable lr JSONs loaded.")
    present = sorted(by_lr)
    swept = [v for v in present if v != ref_lr]
    print(f"  loaded {len(present)} lr values: " + " ".join(lr_str(v) for v in present))
    if ref_lr not in by_lr:
        raise SystemExit(f"--ref {lr_str(ref_lr)} not among loaded values "
                         f"{[lr_str(v) for v in present]}.")
    if not swept:
        raise SystemExit("Only the reference lr loaded — nothing to test.")

    # cross-checks: recorded lr vs subdir tag; dropout/pool/kernel/channels consistency
    for v in present:
        rec = by_lr[v]
        flag = "OK" if rec["tag_ok"] else "MISMATCH"
        print(f"  {lr_str(v):<5} json lr={v:g} subdir tag="
              f"{lr_str(rec['lr_tag']) if rec['lr_tag'] is not None else None} "
              f"dropout={rec['dropout']} pool={rec['pool']} [{flag}]")
    dps = {by_lr[v]["dropout"] for v in present}
    pls = {by_lr[v]["pool"] for v in present}
    if None in dps or len(dps) != 1 or None in pls or len(pls) != 1:
        raise SystemExit(f"Inconsistent/missing dropout/pool across lr JSONs: "
                         f"dp={sorted(dps, key=str)} pool={sorted(pls, key=str)} "
                         "— a single carried config is required.")
    dp_fix, pool_fix = dps.pop(), pls.pop()
    kfix = {by_lr[v]["kernel"] for v in present}
    cfix = {by_lr[v]["channels"] for v in present}
    if None in kfix or len(kfix) != 1 or None in cfix or len(cfix) != 1:
        raise SystemExit(f"Inconsistent/missing kernel/channels across JSONs: "
                         f"k={sorted(kfix, key=str)} c={sorted(cfix, key=str)} "
                         "— data-driven title needs one config.")
    k_fix, c_fix = kfix.pop(), cfix.pop()
    bss = {by_lr[v]["batch_size"] for v in present}
    bs_fix = bss.pop() if len(bss) == 1 and None not in bss else None

    # row-identity check: all lr values must share the same pooled y_true
    ref_y = by_lr[present[0]]["y"]
    for v in present[1:]:
        yv = by_lr[v]["y"]
        if len(yv) != len(ref_y) or not (yv == ref_y).all():
            raise SystemExit(
                f"Row-identity FAILED: lr={lr_str(v)} y_true differs from "
                f"{lr_str(present[0])} (folds/labels differ — DeLong invalid)")
    print(f"  row-identity OK: {len(ref_y)} pooled rows shared across "
          f"{len(present)} lr values; config k{k_fix} c{c_fix} "
          f"dp{dp_fix:.1f} {pool_fix}"
          + (f" bs{bs_fix}" if bs_fix is not None else ""))
    y = ref_y

    # pooled OOF AUC per lr (+ assert vs DeLong AUC)
    pooled = {}
    for v in present:
        rec = by_lr[v]
        a = float(roc_auc_score(y, rec["probs"]))
        auc_d, _, _ = delong_test(y, rec["probs"], rec["probs"])[:3]
        assert abs(a - auc_d) < 1e-9, f"lr={v}: sklearn AUC != DeLong AUC"
        rec["pooled_auc"] = a
        pooled[v] = a
        print(f"  {lr_str(v):<5} {rec['model_key']:<22} pooled AUC={a:.4f} "
              f"fold-std={rec['fold_std']:.4f} n_params={rec['n_params']}  "
              f"{Path(rec['file']).name}")

    # reproduction: ref (lr default) vs the pool campaign's meanmax run (same seeds)
    repro = None
    mm = load_ext_json(args.mm_ref_glob)
    if mm is not None and len(mm["y"]) == len(y) and (mm["y"] == y).all():
        mm_auc = float(roc_auc_score(y, mm["probs"]))
        ident = sum(1 for a, b in zip(by_lr[ref_lr]["fold_aucs"], mm["fold_aucs"])
                    if a == b)
        repro = dict(mm_auc=mm_auc, delta=pooled[ref_lr] - mm_auc,
                     n_ident=ident, n_folds=len(mm["fold_aucs"]),
                     file=Path(mm["file"]).name)
        print(f"  reproduction: {lr_str(ref_lr)} pooled {pooled[ref_lr]:.4f} vs "
              f"pool-campaign meanmax {mm_auc:.4f} -> delta "
              f"{repro['delta']:+.4f}; bit-identical folds "
              f"{repro['n_ident']}/{repro['n_folds']} (rest = GPU drift)")
    else:
        print("  WARN: pool-campaign meanmax JSON not found / rows differ — "
              "reproduction delta skipped")

    # ── DeLong family: each swept lr vs the reference (Holm) ──
    pr_ = by_lr[ref_lr]["probs"]
    fam = []
    for v in swept:
        auc_v, auc_r, dl, se, z, pv = delong_full(y, by_lr[v]["probs"], pr_)
        fam.append(dict(lr=v, ref=ref_lr,
                        name_a=f"cnn_simple_k{k_fix}_c{c_fix}_dp{dp_fix:.1f}"
                               f"_{pool_fix}_{lr_str(v)}",
                        name_b=f"cnn_simple_k{k_fix}_c{c_fix}_dp{dp_fix:.1f}"
                               f"_{pool_fix}_{lr_str(ref_lr)}",
                        auc_a=auc_v, auc_b=auc_r, delta=dl, se=se, z=z, p=pv))
    holm_family(fam)
    nsig = sum(1 for r_ in fam if r_["p_adj"] < args.alpha)
    print(f"\nDeLong family vs reference {lr_str(ref_lr)} (default): "
          f"{len(fam)} pairs, {nsig} significant (Holm, alpha={args.alpha})")
    for r_ in sorted(fam, key=lambda r_: r_["lr"]):
        print(f"  {lr_str(r_['lr']):<5} vs {lr_str(ref_lr)}: "
              f"delta={r_['delta']:+.4f} se={r_['se']:.5f} p={r_['p']:.3g} "
              f"p_adj={r_['p_adj']:.3g} ({stars(r_['p_adj'])})")

    # ── all-pairs DeLong (delta = b − a in float-sorted order) ──
    allpairs = []
    for i, va in enumerate(present):
        for vb in present[i + 1:]:
            auc_a, auc_b, _dl, se, _z, pv = delong_full(
                y, by_lr[va]["probs"], by_lr[vb]["probs"])
            delta = auc_b - auc_a
            z = float(delta / se) if se > 0 else 0.0
            allpairs.append(dict(lr_a=va, lr_b=vb,
                                 name_a=f"cnn_simple_k{k_fix}_c{c_fix}_dp{dp_fix:.1f}"
                                        f"_{pool_fix}_{lr_str(va)}",
                                 name_b=f"cnn_simple_k{k_fix}_c{c_fix}_dp{dp_fix:.1f}"
                                        f"_{pool_fix}_{lr_str(vb)}",
                                 auc_a=auc_a, auc_b=auc_b, delta=delta,
                                 se=se, z=z, p=pv))
    holm_family(allpairs)
    print(f"all-pairs family: {len(allpairs)} pairs, "
          f"{sum(1 for r_ in allpairs if r_['p_adj'] < args.alpha)} significant (Holm)")

    # ── champion edge is data-driven: moves to a significant beater only ──
    beaters = [r_ for r_ in fam if r_["delta"] > 0 and r_["p_adj"] < args.alpha]
    champion_lr = (max(beaters, key=lambda r_: r_["delta"])["lr"]
                   if beaters else ref_lr)
    best_swept = max(swept, key=lambda v: pooled[v])
    if beaters:
        verdict = (f"DEFAULT DOES NOT STAND: {lr_str(champion_lr)} significantly "
                  f"beats {lr_str(ref_lr)} (p_adj "
                  f"{min(r_['p_adj'] for r_ in beaters):.2g})")
    else:
        verdict = (f"DEFAULT STANDS: no swept lr significantly beats "
                  f"{lr_str(ref_lr)}; best swept = {lr_str(best_swept)} "
                  f"(pooled {pooled[best_swept]:.4f}, ns)")
    print(f"\n  VERDICT: {verdict}")

    # ── if 3e-4 beats the reference, decide between the two top arms ──
    duel = None
    lr_3e4 = next((v for v in present if abs(v - 3e-4) < 1e-12), None)
    lr_1e4 = next((v for v in present if abs(v - 1e-4) < 1e-12), None)
    beats_ref_3e4 = any(r_["lr"] == lr_3e4 and r_["p_adj"] < args.alpha
                        and r_["delta"] > 0 for r_ in fam) if lr_3e4 is not None else False
    if beats_ref_3e4 and lr_1e4 is not None:
        lo, hi = sorted([lr_1e4, lr_3e4])
        row = next(r_ for r_ in allpairs
                   if {r_["lr_a"], r_["lr_b"]} == {lr_1e4, lr_3e4})
        duel = dict(row=row, hi=hi)
        print(f"\n  DUEL of the top arms, {lr_str(lr_3e4)} vs {lr_str(lr_1e4)}: "
              f"delta={row['delta']:+.4f} ({lr_str(hi)} − {lr_str(lo)}) "
              f"se={row['se']:.5f} p={row['p']:.3g} p_adj={row['p_adj']:.3g} "
              f"({stars(row['p_adj'])})")

    # context: data-driven champion vs the ORIGINAL GAP champion (dp0.0 run)
    context = None
    orig = load_ext_json(args.orig_champion_glob)
    if orig is not None and len(orig["y"]) == len(y) and (orig["y"] == y).all():
        orig_auc = float(roc_auc_score(y, orig["probs"]))
        ch_delta = pooled[champion_lr] - orig_auc
        _a, _b, _d, _se, _z, ch_p = delong_full(y, by_lr[champion_lr]["probs"],
                                               orig["probs"])
        context = dict(orig_auc=orig_auc, delta=ch_delta, p=ch_p,
                       file=Path(orig["file"]).name)
        print(f"  context: champion {lr_str(champion_lr)} pooled "
              f"{pooled[champion_lr]:.4f} vs ORIGINAL GAP champion (dp0.0) "
              f"{orig_auc:.4f} -> delta {ch_delta:+.4f}, paired p={ch_p:.2g}")
    else:
        print("  WARN: original GAP champion JSON not found / rows differ — "
              "context comparison skipped")

    # ── figure ──
    run_dir = PROJECT_ROOT / "runs" / args.runtag
    plots_dir = run_dir / "plots"
    results_dir = run_dir / "results"
    plots_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    order = [ref_lr] + sorted(swept, key=lambda v: -pooled[v])
    xs = list(range(len(order)))
    x_of = {v: i for i, v in enumerate(order)}
    vals = [pooled[v] for v in order]
    errs = [by_lr[v]["fold_std"] for v in order]
    labels = []
    for v in order:
        if v == ref_lr:
            labels.append(f"{lr_str(v)}\n(reference,\ndefault)")
        elif v == champion_lr and beaters:
            labels.append(f"{lr_str(v)}\n(champion:\nbeats default)")
        elif v == best_swept and not beaters:
            labels.append(f"{lr_str(v)}\n(highest\nswept, ns)")
        else:
            labels.append(f"{lr_str(v)}")

    fig, ax = plt.subplots(figsize=(max(7, len(order) * 1.9), 5.8))
    for x, v, a, e in zip(xs, order, vals, errs):
        if v == ref_lr:  # 05a default: grey/hatched reference bar
            ax.bar(x, a, yerr=e, capsize=3, width=0.62, color=C_REF,
                   hatch="///", edgecolor="black",
                   linewidth=2.5 if champion_lr == ref_lr else 0.8)
        else:
            ax.bar(x, a, yerr=e, capsize=3, width=0.62, color=C_ESMC,
                   edgecolor="black", linewidth=2.5 if v == champion_lr else 0.6)
    for x, a, e in zip(xs, vals, errs):
        ax.text(x, a + e + 0.006, f"{a:.3f}", ha="center", fontsize=8.5,
                fontweight="bold")
    _champion_brackets(ax, fam, x_of, x_of[ref_lr], vals, args.alpha)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("AUC-ROC (pooled OOF; error bars = outer-fold std)")
    ax.set_ylim(0, 1.0)
    ax.axhline(0.5, color="gray", lw=0.8, ls=":")
    ax.grid(axis="y", alpha=0.3)
    ax.set_title(f"1-layer CNN lr sweep at k{k_fix}, c{c_fix}, dp{dp_fix:.1f}, "
                 f"{pool_fix} on {args.data_label} windows\n"
                 f"(reference {lr_str(ref_lr)} = 05a default; bold edge = "
                 "champion, moves only on a significant beater)", fontsize=11)
    fig.tight_layout()
    png = plots_dir / "cnn_lr_auc.png"
    fig.savefig(png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  wrote {png}")

    # bar CSV
    bar_csv = plots_dir / "cnn_lr_auc.csv"
    with open(bar_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["lr", "dropout", "pool", "model_key",
                                           "kernel", "channels", "pooled_auc",
                                           "fold_std", "reference", "champion",
                                           "file"])
        w.writeheader()
        for v in order:
            rec = by_lr[v]
            w.writerow({"lr": f"{v:g}", "dropout": f"{rec['dropout']:.1f}",
                        "pool": rec["pool"], "model_key": rec["model_key"],
                        "kernel": rec["kernel"], "channels": rec["channels"],
                        "pooled_auc": f"{pooled[v]:.6f}",
                        "fold_std": f"{rec['fold_std']:.6f}",
                        "reference": str(v == ref_lr),
                        "champion": str(v == champion_lr),
                        "file": Path(rec["file"]).name})
    print(f"  wrote {bar_csv}")

    # summary CSV (with the recorded-vs-subdir cross-check columns)
    summ_csv = results_dir / "cnn_lr_summary.csv"
    with open(summ_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["lr", "lr_subdir_tag",
                                           "lr_recorded_json", "lr_tag_match",
                                           "dropout_recorded_json",
                                           "pool_recorded_json", "model_key",
                                           "kernel", "channels", "pooled_auc",
                                           "fold_std", "fold_aucs", "n_rows",
                                           "n_params", "file"])
        w.writeheader()
        for v in present:
            rec = by_lr[v]
            w.writerow({"lr": f"{v:g}",
                        "lr_subdir_tag": rec.get("lr_tag_raw") or "",
                        "lr_recorded_json": f"{v:g}",
                        "lr_tag_match": str(rec["tag_ok"]),
                        "dropout_recorded_json": f"{rec['dropout']:.1f}",
                        "pool_recorded_json": rec["pool"],
                        "model_key": rec["model_key"], "kernel": rec["kernel"],
                        "channels": rec["channels"],
                        "pooled_auc": f"{pooled[v]:.6f}",
                        "fold_std": f"{rec['fold_std']:.6f}",
                        "fold_aucs": ";".join(f"{a:.6f}" for a in rec["fold_aucs"]),
                        "n_rows": len(y), "n_params": rec["n_params"],
                        "file": Path(rec["file"]).name})
    print(f"  wrote {summ_csv}")

    # vs-reference stats TSV
    stats_tsv = results_dir / "cnn_lr_delong_stats.tsv"
    with open(stats_tsv, "w", newline="") as fh:
        fields = ["family", "lr", "ref_lr", "name_a", "name_b",
                  "auc_a", "auc_b", "delta", "se", "z", "p", "p_adj", "significant"]
        w = csv.DictWriter(fh, fieldnames=fields, delimiter="\t")
        w.writeheader()
        for r_ in sorted(fam, key=lambda r_: r_["lr"]):
            w.writerow({"family": "vs_reference", "lr": f"{r_['lr']:g}",
                        "ref_lr": f"{r_['ref']:g}",
                        "name_a": r_["name_a"], "name_b": r_["name_b"],
                        "auc_a": f"{r_['auc_a']:.6f}", "auc_b": f"{r_['auc_b']:.6f}",
                        "delta": f"{r_['delta']:+.6f}", "se": f"{r_['se']:.6f}",
                        "z": f"{r_['z']:.4f}", "p": f"{r_['p']:.3e}",
                        "p_adj": f"{r_['p_adj']:.3e}",
                        "significant": str(r_["p_adj"] < args.alpha)})
    print(f"  wrote {stats_tsv}")

    # all-pairs TSV
    ap_tsv = results_dir / "cnn_lr_delong_allpairs.tsv"
    with open(ap_tsv, "w", newline="") as fh:
        fields = ["family", "lr_a", "lr_b", "name_a", "name_b",
                  "auc_a", "auc_b", "delta", "se", "z", "p", "p_adj", "significant"]
        w = csv.DictWriter(fh, fieldnames=fields, delimiter="\t")
        w.writeheader()
        for r_ in sorted(allpairs, key=lambda r_: (r_["lr_a"], r_["lr_b"])):
            w.writerow({"family": "allpairs", "lr_a": f"{r_['lr_a']:g}",
                        "lr_b": f"{r_['lr_b']:g}",
                        "name_a": r_["name_a"], "name_b": r_["name_b"],
                        "auc_a": f"{r_['auc_a']:.6f}", "auc_b": f"{r_['auc_b']:.6f}",
                        "delta": f"{r_['delta']:+.6f}", "se": f"{r_['se']:.6f}",
                        "z": f"{r_['z']:.4f}", "p": f"{r_['p']:.3e}",
                        "p_adj": f"{r_['p_adj']:.3e}",
                        "significant": str(r_["p_adj"] < args.alpha)})
    print(f"  wrote {ap_tsv}")

    # caption (house convention: lives OUTSIDE the figure, as .txt)
    cap = (f"1-layer CNN learning-rate sweep at the carried champion config "
           f"k{k_fix}, c{c_fix}, dropout {dp_fix:.1f}, pool {pool_fix} on "
           f"{args.data_label} windows (ESM-C-300M; 05a defaults: "
           + (f"bs {bs_fix}, " if bs_fix is not None else "")
           + "flat 6-fold). Bars: pooled out-of-fold AUC over 6 outer "
           "buckets (same vector DeLong tests); error bars: std of the 6 "
           "outer-fold AUCs. Grey hatched bar: reference lr "
           f"{lr_str(ref_lr)} = the 05a default, re-run in this campaign "
           "with the same per-fold seeds. Bold edge = champion — it stays "
           "on the reference unless a swept lr significantly beats it "
           "(paired DeLong, Holm). Brackets ALWAYS drawn: bold black + "
           "stars when significant, light gray with p_adj when ns. "
           "Selection rule: keep the reference unless a black bracket "
           "appears; pooled paired DeLong decides — not nominal margins "
           "or fold sign-counts. "
           + (f"Duel of the top arms: {lr_str(lr_3e4)} vs {lr_str(lr_1e4)} — "
              f"paired delta {duel['row']['delta']:+.4f} "
              f"(p_adj {duel['row']['p_adj']:.2g}, {stars(duel['row']['p_adj'])}). "
              if duel is not None else "")
           + (f"Reproduction: {lr_str(ref_lr)} pooled {pooled[ref_lr]:.4f} vs "
              f"the pool campaign's meanmax run {repro['mm_auc']:.4f} -> "
              f"delta {repro['delta']:+.4f}; {repro['n_ident']}/{repro['n_folds']} "
              "fold AUCs bit-identical, the rest fold-level GPU drift "
              "(same seeds). " if repro is not None else "")
           + (f"Context: champion {lr_str(champion_lr)} pooled "
              f"{pooled[champion_lr]:.4f} vs the ORIGINAL GAP champion "
              f"(dp0.0) {context['orig_auc']:.4f}: delta {context['delta']:+.4f} "
              f"(paired p={context['p']:.2g}). " if context is not None else "")
           + f"VERDICT: {verdict}. "
           "y-axis 0-1; chance = 0.5. Ignores F1/MCC (fixed 0.5 threshold).")
    cap_txt = plots_dir / "cnn_lr_auc_caption.txt"
    cap_txt.write_text(cap + "\n")
    print(f"  wrote {cap_txt}")
    print("\n" + "=" * 60 + "\n  CAPTION (paste below the figure):\n" + "=" * 60)
    print(cap)
    print("=" * 60)


if __name__ == "__main__":
    main()
