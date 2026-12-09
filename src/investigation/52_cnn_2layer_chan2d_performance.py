#!/usr/bin/env python3
"""52_cnn_2layer_chan2d_performance.py — 2-layer CNN (c1,c2) channel grid.

Phase-4 of the CNN sweep campaign: 16 combos (c1,c2) in {8,16,32,64}^2 at
fixed (k1,k2) read from the JSONs (no hardcoded kernels — titles/labels are
data-driven). Same statistical protocol as 35/36/37:

  * pooled OOF AUC over the 6 outer folds (roc_auc_score on concatenated
    outer-fold predictions — the same vector DeLong tests); fold-std error bars.
  * Paired DeLong two-sided z-test on pooled OOF; Holm correction within the
    vs-winner family (15 pairs); brackets drawn ONLY for significant pairs.
  * Full all-pairs DeLong table (120 pairs, Holm) written for later digging.
  * REF COMPARISONS (paired pooled DeLong, no Holm — separate rows in
    cnn_2layer_chan2d_ref_compare.tsv):
      - grid winner vs 1-layer champion k19 c128 (channel-sweep JSON);
      - grid winner vs the equal-channels (c1=c2) point from the k2 sweep;
      - the equal-channels diagonal grid point that matches the k2-sweep
        config vs that same point (same-config reproduction = rerun noise).
  * Anchor: by default the pooled winner (computed first); --anchor pins a
    combo (e.g. c64x32) if you want a different reference for the family.

Inputs: cv_results_*.json files from the 2D-grid run dir. Authoritative pair
is config.hyperparameters.channels (c1) + .channels2 (c2); filename fallback
tag _c{A}x{B}_. Latest timestamp wins per (c1,c2).

Outputs (default --runtag cnn_2layer_chan2d):
    runs/<runtag>/plots/cnn_2layer_chan2d_heatmap.png   (c1 x c2 grid, annotated)
    runs/<runtag>/plots/cnn_2layer_chan2d_auc.png       (bars by pooled AUC, grey prev-winner baseline bar, brackets vs winner)
    runs/<runtag>/plots/cnn_2layer_chan2d_auc.csv      (bar values)
    runs/<runtag>/results/cnn_2layer_chan2d_summary.csv        (c1,c2,pooled,fold_std,n_params,file)
    runs/<runtag>/results/cnn_2layer_chan2d_delong_stats.tsv   (vs-winner, Holm)
    runs/<runtag>/results/cnn_2layer_chan2d_delong_allpairs.tsv (all 120 pairs, Holm)
    runs/<runtag>/results/cnn_2layer_chan2d_ref_compare.tsv   (winner vs refs + reproduction)

Usage:
    python src/investigation/52_cnn_2layer_chan2d_performance.py \\
        --run-dirs runs/cnn_sweep/layer2_channels --runtag cnn_sweep/layer2_channels \\
        --data-label "flank5 rmdup h6_pepcut1, flat 6-fold, 30/5, perfold"
    # pin an anchor instead of the pooled winner: --anchor c64x32

Stats code copied verbatim from 35_cnn_kernel_performance.py (which copied it
from 18_encodings_sweep_delong.py — which inlined it from
15_padmode_significance.py — its import chain is broken upstream).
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
import matplotlib.patheffects as pe  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from scipy.stats import norm  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

ALPHA = 0.05
C_ESMC = "#EE6677"  # ESM-C padtoken red (thesis convention)

PAIR_FILE_RE = re.compile(r"_c(\d+)x(\d+)_")
ANCHOR_RE = re.compile(r"c?(\d+)\s*[x\u00d7]\s*c?(\d+)")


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
    """'p=0.51, p_adj=1.0' bracket text; stars come from p_adj."""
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


def pair_of_record(r, path):
    """Authoritative (c1, c2): config.hyperparameters.channels + .channels2;
    filename fallback tag _c{A}x{B}_. Returns (int, int) or (None, None)."""
    cfg = r.get("config") or {}
    hyp = cfg.get("hyperparameters") or {}
    c1 = _int_or_none(hyp.get("channels", cfg.get("channels")))
    c2 = _int_or_none(hyp.get("channels2", cfg.get("channels2")))
    if c1 is not None and c2 is not None:
        return c1, c2
    m = PAIR_FILE_RE.search(str(path))
    if m:
        return int(m.group(1)), int(m.group(2))
    return None, None


def kernel_of_record(r, keys):
    """kernel1/kernel2 for data-driven titles; None if absent."""
    cfg = r.get("config") or {}
    hyp = cfg.get("hyperparameters") or {}
    for key in keys:
        k = _int_or_none(hyp.get(key, cfg.get(key)))
        if k is not None:
            return k
    return None


def find_jsons(run_dirs):
    files = []
    for d in run_dirs:
        base = Path(d) if Path(d).is_absolute() else PROJECT_ROOT / d
        for pat in ("models/cnn/cv_results_*.json", "cv_results_*.json"):
            files += sorted(base.glob(pat))
    # dedupe, keep order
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
    else:  # fallback: per-fold AUC from pooled vectors
        from sklearn.metrics import roc_auc_score as _auc
        fold_aucs = [float(_auc(y_parts[i], p_parts[i])) for i in range(len(folds))]
    return (np.concatenate(y_parts), np.concatenate(p_parts), fold_aucs)


def load_grid_json(path):
    """One 2D-grid JSON -> record keyed by (c1, c2); None if no pair found."""
    with open(path) as fh:
        r = json.load(fh)
    c1, c2 = pair_of_record(r, path)
    if c1 is None or c2 is None:
        return None
    y, probs, fold_aucs = _pool_vectors(r)
    cfg = r.get("config") or {}
    hyp = cfg.get("hyperparameters") or {}
    n_params = cfg.get("n_params", hyp.get("n_params", ""))
    return {
        "c1": c1, "c2": c2,
        "k1": kernel_of_record(r, ("kernel1", "kernel")),
        "k2": kernel_of_record(r, ("kernel2",)),
        "model_key": r.get("model_key", ""),
        "n_params": n_params,
        "y": y, "probs": probs, "fold_aucs": fold_aucs,
        "fold_std": float(np.std(fold_aucs, ddof=1)) if len(fold_aucs) > 1 else 0.0,
        "timestamp": str(r.get("timestamp", "")),
        "file": str(path),
    }


def load_ref_json(path, label):
    """Any single campaign JSON -> generic reference record."""
    with open(path) as fh:
        r = json.load(fh)
    y, probs, fold_aucs = _pool_vectors(r)
    cfg = r.get("config") or {}
    hyp = cfg.get("hyperparameters") or {}
    n_params = cfg.get("n_params", hyp.get("n_params", ""))
    return {
        "label": label,
        "model_key": r.get("model_key", ""),
        "channels": _int_or_none(hyp.get("channels", cfg.get("channels"))),
        "channels2": _int_or_none(hyp.get("channels2", cfg.get("channels2"))),
        "kernel1": kernel_of_record(r, ("kernel1", "kernel")),
        "kernel2": kernel_of_record(r, ("kernel2",)),
        "n_params": n_params,
        "y": y, "probs": probs, "fold_aucs": fold_aucs,
        "fold_std": float(np.std(fold_aucs, ddof=1)) if len(fold_aucs) > 1 else 0.0,
        "timestamp": str(r.get("timestamp", "")),
        "file": str(path),
    }


def latest_glob(pattern):
    xs = sorted(glob.glob(str(PROJECT_ROOT / pattern)))
    return Path(xs[-1]) if xs else None


def default_ref1_json():
    """1-layer champion: channel-sweep k19 c128 (largest channels in that run)."""
    cands = sorted(glob.glob(str(
        PROJECT_ROOT / "runs/cnn_sweep/channels/models/cnn/cv_results_cnn_simple_k19_c128_*.json")))
    return Path(cands[-1]) if cands else None


def default_ref2_json(k1, k2):
    """Equal-channels 2-layer point from the k2 sweep: the (k1,k2) c32 JSON.

    NB: glob must pin k1/k2 — a bare *_c32_* glob matches all 9 k2-sweep
    JSONs and 'latest timestamp' would grab the wrong kernel pair."""
    pat = (f"runs/cnn_sweep/layer2_k2/models/cnn/"
           f"cv_results_cnn_2layer_k{k1}_k{k2}_c32_*.json")
    cands = sorted(glob.glob(str(PROJECT_ROOT / pat)))
    return Path(cands[-1]) if cands else None


def normalize_anchor(anchor):
    """'auto' -> None (pooled winner); else 'c64x32' / '64x32' -> (64, 32)."""
    s = str(anchor).strip().lower()
    if s in ("auto", ""):
        return None
    m = ANCHOR_RE.fullmatch(s)
    if m:
        return int(m.group(1)), int(m.group(2))
    raise ValueError(f"Cannot parse --anchor {anchor!r}: use auto or c64x32")


# ── plotting helpers (padmode style, from 18_encodings_sweep_delong) ──────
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


def draw_heatmap(ax, by_pair, pooled, winner, c1_vals, c2_vals, k1, k2):
    """(c1 x c2) grid of pooled AUC, annotated with AUC ± fold-std."""
    M = np.full((len(c1_vals), len(c2_vals)), np.nan)
    S = np.full_like(M, np.nan)
    for (c1, c2), rec in by_pair.items():
        M[c1_vals.index(c1), c2_vals.index(c2)] = pooled[(c1, c2)]
        S[c1_vals.index(c1), c2_vals.index(c2)] = rec["fold_std"]
    masked = np.ma.masked_invalid(M)
    im = ax.imshow(masked, cmap="viridis", aspect="auto", origin="lower")
    stroke = [pe.withStroke(linewidth=2.5, foreground="white")]
    for i in range(len(c1_vals)):
        for j in range(len(c2_vals)):
            if np.isnan(M[i, j]):
                continue
            txt = f"{M[i, j]:.3f}\n\u00b1{S[i, j]:.3f}"
            ax.text(j, i, txt, ha="center", va="center",
                    fontsize=6.6, fontweight="bold", color="black",
                    path_effects=stroke)
    wi, wj = c1_vals.index(winner[0]), c2_vals.index(winner[1])
    ax.add_patch(Rectangle((wj - 0.5, wi - 0.5), 1, 1, fill=False,
                           edgecolor="black", linewidth=2.8))
    ax.set_xticks(range(len(c2_vals)))
    ax.set_xticklabels([f"c{c}" for c in c2_vals], fontsize=9)
    ax.set_yticks(range(len(c1_vals)))
    ax.set_yticklabels([f"c{c}" for c in c1_vals], fontsize=9)
    ax.set_xlabel(f"layer-2 channels c2 (kernel2 k{'' if k2 is None else k2})", fontsize=10)
    ax.set_ylabel(f"layer-1 channels c1 (kernel1 k{'' if k1 is None else k1})", fontsize=10)
    return im


def main():
    ap = argparse.ArgumentParser(
        description="2-layer CNN (c1,c2) channel grid: heatmap + pooled-OOF AUC bars "
                    "+ paired DeLong vs winner + ref comparisons")
    ap.add_argument("--anchor", default="auto",
                    help="anchor combo, e.g. c64x32; default auto = pooled winner "
                         "(computed first).")
    ap.add_argument("--run-dirs", nargs="*", default=None,
                    help="run dirs holding cv_results JSONs (default: "
                         "runs/cnn_sweep/layer2_channels)")
    ap.add_argument("--runtag", default="cnn_2layer_chan2d")
    ap.add_argument("--ref1-json", default=None,
                    help="1-layer champion JSON (default: auto-find channel-sweep "
                         "k19 c128 under runs/cnn_sweep/channels)")
    ap.add_argument("--ref2-json", default=None,
                    help="equal-channels k2-sweep JSON (default: auto-find latest "
                         "c32 2-layer JSON under runs/cnn_sweep/layer2_k2)")
    ap.add_argument("--alpha", type=float, default=ALPHA)
    ap.add_argument("--data-label", default="flank5-19mer",
                    help="data variant label for title/caption")
    args = ap.parse_args()

    anchor_pair = normalize_anchor(args.anchor)
    run_dirs = args.run_dirs if args.run_dirs else ["runs/cnn_sweep/layer2_channels"]
    files = find_jsons(run_dirs)
    print(f"Run dirs: {run_dirs}\nFound {len(files)} cv_results JSONs")
    if not files:
        raise SystemExit("No cv_results_*.json found under given run dirs.")

    # load + dedupe per (c1, c2), latest timestamp wins
    by_pair = {}
    for f in files:
        try:
            rec = load_grid_json(f)
        except (OSError, ValueError, KeyError) as e:
            print(f"  WARN: unreadable {f} ({e}) — skipped")
            continue
        if rec is None:
            print(f"  WARN: no (c1,c2) tag in {f} — skipped")
            continue
        prev = by_pair.get((rec["c1"], rec["c2"]))
        if prev is None or rec["timestamp"] >= prev["timestamp"]:
            by_pair[(rec["c1"], rec["c2"])] = rec

    if not by_pair:
        raise SystemExit("No usable grid JSONs loaded.")
    combos = sorted(by_pair, key=lambda p: (p[0], p[1]))
    print(f"  loaded {len(combos)} (c1,c2) combos: "
          + " ".join(f"c{a}x{b}" for a, b in combos))

    # data-driven kernels: must be consistent across the sweep
    k1s = {by_pair[p]["k1"] for p in combos}
    k2s = {by_pair[p]["k2"] for p in combos}
    if len(k1s) > 1 or len(k2s) > 1:
        raise SystemExit(f"Inconsistent kernels across JSONs: k1={sorted(k1s)} "
                         f"k2={sorted(k2s)} — not a single (k1,k2) grid.")
    k1, k2 = next(iter(k1s)), next(iter(k2s))

    # row-identity check: all combos must share the same pooled y_true
    ref_y = by_pair[combos[0]]["y"]
    for p in combos[1:]:
        yp = by_pair[p]["y"]
        if len(yp) != len(ref_y) or not (yp == ref_y).all():
            raise SystemExit(
                f"Row-identity FAILED: c{p[0]}x{p[1]} y_true differs from "
                f"c{combos[0][0]}x{combos[0][1]} (folds/labels differ — "
                "DeLong on pooled OOF invalid)")
    print(f"  row-identity OK: {len(ref_y)} pooled rows shared across {len(combos)} combos; "
          f"kernels k1={k1}, k2={k2}")
    y = ref_y

    # pooled OOF AUC per combo (+ assert vs DeLong AUC)
    pooled = {}
    for p in combos:
        rec = by_pair[p]
        a = float(roc_auc_score(y, rec["probs"]))
        auc_d, _, _ = delong_test(y, rec["probs"], rec["probs"])[:3]
        assert abs(a - auc_d) < 1e-9, f"c{p[0]}x{p[1]}: sklearn AUC != DeLong AUC"
        rec["pooled_auc"] = a
        pooled[p] = a
    ranked = sorted(combos, key=lambda p: -pooled[p])
    for p in ranked:
        rec = by_pair[p]
        print(f"  c{p[0]:<3}x c{p[1]:<3} {rec['model_key']:<22} pooled AUC={pooled[p]:.4f} "
              f"fold-std={rec['fold_std']:.4f} n_params={rec['n_params']}  "
              f"{Path(rec['file']).name}")

    # anchor: pinned via --anchor, else the pooled winner
    winner = ranked[0]
    if anchor_pair is not None:
        if anchor_pair not in by_pair:
            raise SystemExit(f"--anchor c{anchor_pair[0]}x{anchor_pair[1]} not among "
                             f"loaded combos — check spelling / run completeness.")
        winner = anchor_pair
    print(f"\n  ANCHOR (winner): c{winner[0]}x{winner[1]} "
          f"(pooled AUC={pooled[winner]:.4f})"
          + ("  [pinned via --anchor]" if anchor_pair is not None
             else "  [auto = pooled winner]"))

    # ── DeLong family: each combo vs winner (delta = combo − winner) ──
    pw = by_pair[winner]["probs"]
    fam = []
    for p in combos:
        if p == winner:
            continue
        auc_p, auc_w, d, se, z, pv = delong_full(y, by_pair[p]["probs"], pw)
        fam.append(dict(c1=p[0], c2=p[1],
                        name_a=f"cnn_2layer_k{'' if k1 is None else k1}"
                               f"_k{'' if k2 is None else k2}_c{p[0]}x{p[1]}",
                        name_b=f"cnn_2layer_k{'' if k1 is None else k1}"
                               f"_k{'' if k2 is None else k2}_c{winner[0]}x{winner[1]}",
                        auc_a=auc_p, auc_b=auc_w, delta=d, se=se, z=z, p=pv))
    holm_family(fam)
    nsig = sum(1 for pr in fam if pr["p_adj"] < args.alpha)
    print(f"vs-winner family (anchor c{winner[0]}x{winner[1]}): {len(fam)} pairs, "
          f"{nsig} significant (Holm, alpha={args.alpha})")
    for pr in sorted(fam, key=lambda r: -r["p"]):
        print(f"  c{pr['c1']:>3}x c{pr['c2']:<3} vs c{winner[0]}x{winner[1]}: "
              f"delta={pr['delta']:+.4f} se={pr['se']:.5f} p={pr['p']:.3g} "
              f"p_adj={pr['p_adj']:.3g} ({stars(pr['p_adj'])})")

    # ── all-pairs DeLong (delta = lex-larger combo − lex-smaller combo) ──
    allpairs = []
    for i, pa_ in enumerate(combos):
        for pb_ in combos[i + 1:]:
            auc_a, auc_b, _d, se, _z, pv = delong_full(
                y, by_pair[pa_]["probs"], by_pair[pb_]["probs"])
            delta = auc_b - auc_a
            z = float(delta / se) if se > 0 else 0.0
            allpairs.append(dict(c1_a=pa_[0], c2_a=pa_[1], c1_b=pb_[0], c2_b=pb_[1],
                                 name_a=f"c{pa_[0]}x{pa_[1]}", name_b=f"c{pb_[0]}x{pb_[1]}",
                                 auc_a=auc_a, auc_b=auc_b, delta=delta,
                                 se=se, z=z, p=pv))
    holm_family(allpairs)
    print(f"all-pairs family: {len(allpairs)} pairs, "
          f"{sum(1 for pr in allpairs if pr['p_adj'] < args.alpha)} significant (Holm)")

    # ── refs ──
    ref1_path = (Path(args.ref1_json) if args.ref1_json else default_ref1_json())
    ref2_path = (Path(args.ref2_json) if args.ref2_json else default_ref2_json(k1, k2))
    ref1 = ref2 = None
    if ref1_path is not None and Path(ref1_path).exists():
        ref1 = load_ref_json(ref1_path, "1-layer champion (channel sweep)")
        print(f"\n  ref1 = {ref1['model_key']} c{ref1['channels']} "
              f"[1-layer k{ref1['kernel1']}] from {Path(ref1['file']).name}")
    else:
        print(f"\n  WARN: ref1 JSON not found ({ref1_path}) — ref comparison skipped")
    if ref2_path is not None and Path(ref2_path).exists():
        ref2 = load_ref_json(ref2_path, "equal-channels k2-sweep point")
        print(f"  ref2 = {ref2['model_key']} c{ref2['channels']}"
              f"{'x' + str(ref2['channels2']) if ref2['channels2'] else ''} "
              f"[k1={ref2['kernel1']}, k2={ref2['kernel2']}] from {Path(ref2['file']).name}")
    else:
        print(f"  WARN: ref2 JSON not found ({ref2_path}) — ref comparison skipped")
    for nm, rr in (("ref1", ref1), ("ref2", ref2)):
        if rr is not None and (len(rr["y"]) != len(y) or not (rr["y"] == y).all()):
            print(f"  WARN: {nm} y_true differs from grid rows — "
                  "paired DeLong against it invalid, reporting delta only")
            rr["unpaired"] = True

    ref_rows = []

    def ref_compare(comparison, rec_a, rec_b, note):
        """Paired pooled DeLong row: a minus b; falls back to delta-only if unpaired."""
        auc_a = float(roc_auc_score(rec_a["y"] if rec_a.get("unpaired") else y,
                                    rec_a["probs"]))
        auc_b = float(roc_auc_score(rec_b["y"] if rec_b.get("unpaired") else y,
                                    rec_b["probs"]))
        if rec_a.get("unpaired") or rec_b.get("unpaired"):
            return dict(comparison=comparison, name_a=rec_a["model_key"],
                        name_b=rec_b["model_key"], auc_a=auc_a, auc_b=auc_b,
                        delta=auc_a - auc_b, se=float("nan"), z=float("nan"),
                        p=float("nan"), significant="NA", note=note + " [unpaired]")
        _, _, d, se, z, pv = delong_full(y, rec_a["probs"], rec_b["probs"])
        return dict(comparison=comparison, name_a=rec_a["model_key"],
                    name_b=rec_b["model_key"], auc_a=auc_a, auc_b=auc_b,
                    delta=d, se=se, z=z, p=pv,
                    significant=str(pv < args.alpha), note=note)

    if ref1 is not None:
        ref_rows.append(ref_compare("winner_vs_1layer_champion", by_pair[winner], ref1,
                                    "grid winner vs 1-layer k19 c128 (channel sweep)"))
    if ref2 is not None:
        ref_rows.append(ref_compare("winner_vs_k2sweep_equalc", by_pair[winner], ref2,
                                    "grid winner vs equal-channels (c1=c2) k2-sweep point"))
        diag_c = ref2.get("channels2") or ref2.get("channels")
        diag = ((diag_c, diag_c) if diag_c is not None and (diag_c, diag_c) in by_pair
                else None)
        if diag is not None:
            ref_rows.append(ref_compare(
                f"diagonal_c{diag[0]}x{diag[1]}_vs_k2sweep_equalc", by_pair[diag], ref2,
                "same-config reproduction (rerun noise): grid diagonal vs k2-sweep point"))
    for rw in ref_rows:
        print(f"  {rw['comparison']:<40} delta={rw['delta']:+.4f} "
              f"p={'NA' if rw['p'] != rw['p'] else f'{rw['p']:.3g}'} "
              f"({rw['significant']})  {rw['note']}")

    # ── outputs ──
    run_dir = PROJECT_ROOT / "runs" / args.runtag
    plots_dir = run_dir / "plots"
    results_dir = run_dir / "results"
    plots_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # heatmap
    c1_vals = sorted({p[0] for p in combos})
    c2_vals = sorted({p[1] for p in combos})
    fig, ax = plt.subplots(figsize=(1.35 * len(c2_vals) + 3.2,
                                    1.35 * len(c1_vals) + 2.4))
    im = draw_heatmap(ax, by_pair, pooled, winner, c1_vals, c2_vals, k1, k2)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("pooled OOF AUC", fontsize=9)
    ax.set_title(f"2-layer CNN (c1,c2) channel grid at k1={k1}, k2={k2} "
                 f"on {args.data_label} windows\n"
                 f"(cells: pooled AUC \u00b1 outer-fold std; black box = winner "
                 f"c{winner[0]}x{winner[1]})", fontsize=11)
    fig.tight_layout()
    hm_png = plots_dir / "cnn_2layer_chan2d_heatmap.png"
    fig.savefig(hm_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  wrote {hm_png}")
    # heatmap pattern: row/col means
    row_mean = {c1: float(np.mean([pooled[(c1, c2)] for (a, c2) in combos if a == c1]))
                for c1 in c1_vals}
    col_mean = {c2: float(np.mean([pooled[(c1, c2)] for (c1, b) in combos if b == c2]))
                for c2 in c2_vals}
    print("  c1 row means: " + "  ".join(f"c{v}={m:.4f}" for v, m in row_mean.items()))
    print("  c2 col means: " + "  ".join(f"c{v}={m:.4f}" for v, m in col_mean.items()))
    sym = [pooled[(a, b)] - pooled[(b, a)] for (a, b) in combos
           if a < b and (b, a) in pooled]
    if sym:
        print(f"  asymmetry (c1x c2 minus c2x c1, upper triangle): mean "
              f"{float(np.mean(sym)):+.4f}")

    # baseline bar: previous accumulated winner of the 2-layer family
    # (equal-channels k2-sweep point, ref2), gray hatched, bars-only
    base = None
    if ref2 is not None and len(ref2["y"]) == len(y) and (ref2["y"] == y).all():
        base_auc = float(roc_auc_score(y, ref2["probs"]))
        base = {"auc": base_auc, "std": ref2["fold_std"],
                "label": (f"prev winner\n(k{ref2['kernel1']},{ref2['kernel2']}) "
                          f"c{ref2['channels']}\n= {base_auc:.4f}")}
        print(f"  baseline bar: prev winner (k{ref2['kernel1']},{ref2['kernel2']}) "
              f"c{ref2['channels']} pooled AUC={base_auc:.4f}")
    off = 1 if base is not None else 0

    # bars, ordered by pooled AUC desc (winner first)
    xs = list(range(off, off + len(ranked)))
    vals = [pooled[p] for p in ranked]
    errs = [by_pair[p]["fold_std"] for p in ranked]
    labels = [f"c{p[0]}x{p[1]}\n(winner)" if p == winner else f"c{p[0]}x{p[1]}"
              for p in ranked]
    if base is not None:
        labels = [base["label"]] + labels
        vals_plot = [base["auc"]] + vals
        errs_plot = [base["std"]] + errs
    else:
        vals_plot, errs_plot = vals, errs
    fig, ax = plt.subplots(figsize=(max(11, (len(ranked) + off) * 0.95), 5.8))
    if base is not None:
        ax.bar(0, base["auc"], yerr=base["std"], capsize=3, width=0.72,
               color="#B0B0B0", hatch="///", edgecolor="black", linewidth=0.8)
        ax.text(0, base["auc"] + base["std"] + 0.006, f"{base['auc']:.3f}",
                ha="center", fontsize=7.5, fontweight="bold")
    for x, p, v, e in zip(xs, ranked, vals, errs):
        ax.bar(x, v, yerr=e, capsize=3, width=0.72, color=C_ESMC,
               edgecolor="black", linewidth=2.2 if p == winner else 0.6)
    for x, v, e in zip(xs, vals, errs):
        ax.text(x, v + e + 0.006, f"{v:.3f}", ha="center", fontsize=7.5,
                fontweight="bold")
    x_to_rank = {p: i + off for i, p in enumerate(ranked)}
    pairs = []
    for pr in fam:
        if pr["p_adj"] >= args.alpha:
            continue
        combo = (pr["c1"], pr["c2"])
        xa, xb = sorted((x_to_rank[combo], x_to_rank[winner]))
        pairs.append((xa, xb, pr["p"], pr["p_adj"]))
    _padmode_brackets(ax, pairs, vals_plot)
    ax.set_xticks(list(range(off + len(ranked))))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("AUC-ROC (pooled OOF; error bars = outer-fold std)")
    ax.set_ylim(0, 1.0)
    ax.axhline(0.5, color="gray", lw=0.8, ls=":")
    ax.grid(axis="y", alpha=0.3)
    if base is not None:
        ax.set_title(f"2-layer CNN channel-grid combos at k1={k1}, k2={k2} "
                     f"on {args.data_label} windows\n"
                     f"(bars sorted by pooled OOF AUC; grey = prev winner "
                     f"(k{ref2['kernel1']},{ref2['kernel2']}) c{ref2['channels']}; "
                     f"brackets: paired DeLong vs winner c{winner[0]}x{winner[1]}, "
                     "Holm-adjusted)", fontsize=11)
    else:
        ax.set_title(f"2-layer CNN channel-grid combos at k1={k1}, k2={k2} "
                     f"on {args.data_label} windows\n"
                     f"(bars sorted by pooled OOF AUC; brackets: paired DeLong vs "
                     f"winner c{winner[0]}x{winner[1]}, Holm-adjusted)", fontsize=11)
    fig.tight_layout()
    auc_png = plots_dir / "cnn_2layer_chan2d_auc.png"
    fig.savefig(auc_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {auc_png}")

    # bar CSV
    bar_csv = plots_dir / "cnn_2layer_chan2d_auc.csv"
    with open(bar_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["c1", "c2", "combo", "model_key",
                                           "pooled_auc", "fold_std", "n_params",
                                           "anchor", "file"])
        w.writeheader()
        if base is not None:
            w.writerow({"c1": "", "c2": "", "combo": "baseline_prev_winner",
                        "model_key": ref2["model_key"],
                        "pooled_auc": f"{base['auc']:.6f}",
                        "fold_std": f"{base['std']:.6f}",
                        "n_params": ref2["n_params"], "anchor": False,
                        "file": Path(ref2["file"]).name})
        for p in ranked:
            rec = by_pair[p]
            w.writerow({"c1": p[0], "c2": p[1], "combo": f"c{p[0]}x{p[1]}",
                        "model_key": rec["model_key"],
                        "pooled_auc": f"{pooled[p]:.6f}",
                        "fold_std": f"{rec['fold_std']:.6f}",
                        "n_params": rec["n_params"],
                        "anchor": str(p == winner),
                        "file": Path(rec["file"]).name})
    print(f"  wrote {bar_csv}")

    # summary CSV
    summ_csv = results_dir / "cnn_2layer_chan2d_summary.csv"
    with open(summ_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["c1", "c2", "kernel1", "kernel2",
                                           "model_key", "pooled_auc", "fold_std",
                                           "fold_aucs", "n_rows", "n_params", "file"])
        w.writeheader()
        for p in combos:
            rec = by_pair[p]
            w.writerow({"c1": p[0], "c2": p[1], "kernel1": rec["k1"],
                        "kernel2": rec["k2"], "model_key": rec["model_key"],
                        "pooled_auc": f"{pooled[p]:.6f}",
                        "fold_std": f"{rec['fold_std']:.6f}",
                        "fold_aucs": ";".join(f"{a:.6f}" for a in rec["fold_aucs"]),
                        "n_rows": len(y), "n_params": rec["n_params"],
                        "file": Path(rec["file"]).name})
    print(f"  wrote {summ_csv}")

    # vs-winner stats TSV
    stats_tsv = results_dir / "cnn_2layer_chan2d_delong_stats.tsv"
    with open(stats_tsv, "w", newline="") as fh:
        fields = ["family", "c1", "c2", "anchor_c1", "anchor_c2", "name_a", "name_b",
                  "auc_a", "auc_b", "delta", "se", "z", "p", "p_adj", "significant"]
        w = csv.DictWriter(fh, fieldnames=fields, delimiter="\t")
        w.writeheader()
        for pr in sorted(fam, key=lambda r: (r["c1"], r["c2"])):
            w.writerow({"family": "vs_winner", "c1": pr["c1"], "c2": pr["c2"],
                        "anchor_c1": winner[0], "anchor_c2": winner[1],
                        "name_a": pr["name_a"], "name_b": pr["name_b"],
                        "auc_a": f"{pr['auc_a']:.6f}", "auc_b": f"{pr['auc_b']:.6f}",
                        "delta": f"{pr['delta']:+.6f}", "se": f"{pr['se']:.6f}",
                        "z": f"{pr['z']:.4f}", "p": f"{pr['p']:.3e}",
                        "p_adj": f"{pr['p_adj']:.3e}",
                        "significant": str(pr["p_adj"] < args.alpha)})
    print(f"  wrote {stats_tsv}")

    # all-pairs TSV
    ap_tsv = results_dir / "cnn_2layer_chan2d_delong_allpairs.tsv"
    with open(ap_tsv, "w", newline="") as fh:
        fields = ["family", "c1_a", "c2_a", "c1_b", "c2_b", "name_a", "name_b",
                  "auc_a", "auc_b", "delta", "se", "z", "p", "p_adj", "significant"]
        w = csv.DictWriter(fh, fieldnames=fields, delimiter="\t")
        w.writeheader()
        for pr in sorted(allpairs, key=lambda r: (r["c1_a"], r["c2_a"], r["c1_b"], r["c2_b"])):
            w.writerow({"family": "allpairs", "c1_a": pr["c1_a"], "c2_a": pr["c2_a"],
                        "c1_b": pr["c1_b"], "c2_b": pr["c2_b"],
                        "name_a": pr["name_a"], "name_b": pr["name_b"],
                        "auc_a": f"{pr['auc_a']:.6f}", "auc_b": f"{pr['auc_b']:.6f}",
                        "delta": f"{pr['delta']:+.6f}", "se": f"{pr['se']:.6f}",
                        "z": f"{pr['z']:.4f}", "p": f"{pr['p']:.3e}",
                        "p_adj": f"{pr['p_adj']:.3e}",
                        "significant": str(pr["p_adj"] < args.alpha)})
    print(f"  wrote {ap_tsv}")

    # ref compare TSV
    ref_tsv = results_dir / "cnn_2layer_chan2d_ref_compare.tsv"
    with open(ref_tsv, "w", newline="") as fh:
        fields = ["comparison", "name_a", "name_b", "auc_a", "auc_b", "delta",
                  "se", "z", "p", "significant", "note"]
        w = csv.DictWriter(fh, fieldnames=fields, delimiter="\t")
        w.writeheader()
        for rw in ref_rows:
            w.writerow({"comparison": rw["comparison"],
                        "name_a": rw["name_a"], "name_b": rw["name_b"],
                        "auc_a": f"{rw['auc_a']:.6f}", "auc_b": f"{rw['auc_b']:.6f}",
                        "delta": f"{rw['delta']:+.6f}",
                        "se": "NA" if rw["se"] != rw["se"] else f"{rw['se']:.6f}",
                        "z": "NA" if rw["z"] != rw["z"] else f"{rw['z']:.4f}",
                        "p": "NA" if rw["p"] != rw["p"] else f"{rw['p']:.3e}",
                        "significant": rw["significant"], "note": rw["note"]})
    print(f"  wrote {ref_tsv}")

    # headline verdict
    if ref1 is not None and ref_rows:
        head = ref_rows[0]
        if head["significant"] == "NA":
            verdict = "unpaired (row mismatch)"
        elif head["delta"] > 0 and head["significant"] == "True":
            verdict = "SIGNIFICANTLY BETTER than the 1-layer champion"
        elif head["delta"] < 0 and head["significant"] == "True":
            verdict = "significantly WORSE than the 1-layer champion"
        elif head["delta"] > 0:
            verdict = "nominally better, statistically TIED with the 1-layer champion"
        else:
            verdict = "nominally worse/equal, statistically TIED with the 1-layer champion"
        print(f"\n  HEADLINE: winner c{winner[0]}x{winner[1]} "
              f"(pooled {pooled[winner]:.4f}) vs 1-layer k19 c128 "
              f"({head['auc_b']:.4f}): delta={head['delta']:+.4f} "
              f"p={head['p']:.3g} -> {verdict}")

    cap = (f"2-layer CNN (c1,c2) channel grid at k1={k1}, k2={k2} on "
           f"{args.data_label} windows (ESM-C-300M, naive GAP). Heatmap cells: "
           "pooled out-of-fold AUC over 6 outer buckets \u00b1 outer-fold std "
           "(same vector DeLong tests); black box = pooled winner. Bars: same "
           "values sorted, plus a grey hatched baseline bar = previous "
           "accumulated winner of the 2-layer family "
           + (f"((k{ref2['kernel1']},{ref2['kernel2']}) equal-channels "
              f"c{ref2['channels']}, pooled {base['auc']:.4f}). "
              if base is not None else "(unavailable). ")
           + "Brackets = paired DeLong vs winner "
           f"c{winner[0]}x{winner[1]} (Holm-adjusted, significant pairs only). "
           "Ref rows (paired pooled DeLong, no Holm): winner vs 1-layer "
           + (f"k{ref1['kernel1']} c{ref1['channels']} champion; "
              if ref1 is not None else "champion; ")
           + "winner vs equal-channels k2-sweep point; grid "
           "diagonal vs that same point (reproduction noise). "
           "y-axis 0-1 on bars; chance = 0.5. Ignores F1/MCC (fixed 0.5 threshold).")
    print("\n" + "=" * 60 + "\n  CAPTION (paste below the figure):\n" + "=" * 60)
    print(cap)
    print("=" * 60)


if __name__ == "__main__":
    main()
