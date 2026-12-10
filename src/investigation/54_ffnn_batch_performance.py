#!/usr/bin/env python3
"""54_ffnn_batch_performance.py — FFNN batch-size sweep (ffnn_simple @ w512): champion test, two regimes.

House style of 39/50/51/53_ffnn_*_performance.py with the CHAMPION-TEST
convention of 37_cnn_2layer_k2_performance.py: the DeLong family anchors at
the REFERENCE = standing/default selection (bs 256, the 06a default — gray
hatched bar); a swept batch size is picked ONLY if it significantly beats
the reference (Holm-adjusted paired DeLong). Two regimes, handled
data-driven from the loaded JSONs (config.lr / config.dropout):
  * selection regime (defaults at the reference): the selection rule
    applies; if nothing beats the reference, bs256 stands.
  * sensitivity regime (joint carry at the reference, e.g. lr 1e-4 +
    dp 0.5): the reference label and caption note the carried anchor;
    a significant beater takes the champion edge off the reference.
Brackets are ALWAYS drawn: bold black + stars when significant (Holm),
light gray with the p_adj value printed when non-significant.

Bar height = pooled OOF AUC over the 6 outer folds (roc_auc_score on
concatenated outer-fold predictions — the same vector DeLong tests); error
bars = std of the 6 outer-fold AUCs. Bars left to right: batch size
ascending (64, 256, 512). Batch identity comes from
the per-value subdir name runs/ffnn_sweep/batch_size/bs<value>/ and is
cross-checked against config.batch_size recorded in each JSON; mismatch is
warned and the subdir stays authoritative (routing), the JSON value is kept
in the summary CSV for audit.

Statistical protocol (pooled OOF DeLong, champion-test convention of
37_cnn_2layer_k2_performance.py):
  * DeLong two-sided z-test on the pooled OOF probability vectors; Holm
    correction within the vs-reference family; brackets ALWAYS drawn
    (bold black + stars when significant, light gray with p_adj when not).
  * Full all-pairs DeLong table written for later digging (delta =
    larger-batch minus smaller-batch).

Inputs: cv_results_*.json under runs/ffnn_sweep/batch_size/bs*/models/ffnn/
(--run-dirs, default runs/ffnn_sweep/batch_size). Each JSON carries
config.batch_size, outer_val_predictions {fold: {y_true, y_prob}} and
outer_val_metrics (per-fold auc_roc). Latest timestamp wins per batch tag.

Outputs (default --runtag ffnn_sweep/batch_size):
    runs/ffnn_sweep/batch_size/plots/ffnn_batch_auc.png (+ .csv bar values)
    runs/ffnn_sweep/batch_size/results/ffnn_batch_summary.csv
    runs/ffnn_sweep/batch_size/results/ffnn_batch_delong_stats.tsv  (vs-anchor, Holm)
    runs/ffnn_sweep/batch_size/results/ffnn_batch_delong_allpairs.tsv

Usage:
    python src/investigation/54_ffnn_batch_performance.py \\
        --anchor bs256 --runtag ffnn_sweep/batch_size \\
        --data-label "flank5 rmdup h6_pepcut1, flat 6-fold, 30/5, perfold, w512 1-layer lr1e-3 dp0.0"

Stats code copied verbatim from 39_ffnn_width_performance.py (which itself
inlined it from 18_encodings_sweep_delong.py / 15_padmode_significance.py).
"""

import argparse
import csv
import json
import math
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
C_REF = "#B0B0B0"   # gray reference bar (champion-test convention, 37)
BS_DIR_RE = re.compile(r"^bs(\d+)$")  # per-value subdir tag, e.g. bs256
DEFAULT_RUN_DIRS = ["runs/ffnn_sweep/batch_size"]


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
def bs_tag_of_path(path):
    """batch tag from the bs<value> directory component of the JSON path
    (e.g. .../runs/ffnn_sweep/batch_size/bs256/models/ffnn/x.json -> 'bs256')."""
    for part in Path(path).parts:
        m = BS_DIR_RE.fullmatch(part)
        if m:
            return part
    return None


def recorded_batch(r):
    """batch size as recorded in the JSON (config.batch_size first; falls
    back to config.hyperparameters.batch_size / top-level params.batch_size).
    Returns int/float or None."""
    cfg = r.get("config") or {}
    hyp = cfg.get("hyperparameters") or {}
    cands = [cfg.get("batch_size"), hyp.get("batch_size"),
             (r.get("params") or {}).get("batch_size")]
    for v in cands:
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return v
    return None


def find_jsons(run_dirs):
    files = []
    for d in run_dirs:
        base = Path(d) if Path(d).is_absolute() else PROJECT_ROOT / d
        for pat in ("bs*/models/ffnn/cv_results_*.json",
                    "models/ffnn/cv_results_*.json",
                    "cv_results_*.json"):
            files += sorted(base.glob(pat))
    # dedupe, keep order
    seen, uniq = set(), []
    for f in files:
        if str(f) not in seen:
            seen.add(str(f))
            uniq.append(f)
    return uniq


def load_bs_json(path):
    with open(path) as fh:
        r = json.load(fh)
    tag = bs_tag_of_path(path)
    if tag is None:
        return None
    bs_val = int(tag[2:])
    bs_rec = recorded_batch(r)
    if bs_rec is None:
        print(f"  WARN: no batch_size recorded in {Path(path).name} — subdir {tag} authoritative")
    elif not math.isclose(bs_val, float(bs_rec), rel_tol=1e-09, abs_tol=1e-12):
        print(f"  WARN: batch_size mismatch {Path(path).name}: subdir {tag} vs JSON {bs_rec} "
              "— subdir stays authoritative")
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
    mk = str(r.get("model_key", "")).strip()
    w = hyp.get("width", cfg.get("width_override", cfg.get("width")))
    try:
        model_id = f"{mk}_w{int(w)}" if mk and w is not None else ""
    except (TypeError, ValueError):
        model_id = ""
    return {
        "bs_tag": tag,
        "bs_value": bs_val,
        "bs_value_str": tag[2:],
        "bs_recorded": bs_rec,
        "lr_cfg": cfg.get("lr"),
        "dp_cfg": (hyp.get("dropout") if hyp.get("dropout") is not None
                   else cfg.get("dropout_override")),
        "model_id": model_id,
        "model_key": r.get("model_key", ""),
        "n_params": n_params,
        "y": np.concatenate(y_parts),
        "probs": np.concatenate(p_parts),
        "fold_aucs": fold_aucs,
        "fold_std": float(np.std(fold_aucs, ddof=1)) if len(fold_aucs) > 1 else 0.0,
        "timestamp": str(r.get("timestamp", "")),
        "file": str(path),
    }


# ── plotting helper (champion test, mirroring 37_cnn_2layer_k2) ──────────
def _champion_brackets(ax, fam, tag_key, t_to_x, anchor_x, values, alpha=0.05, fontsize=6.5):
    """ALWAYS-drawn vs-reference brackets: every pair in the family gets a
    bracket — bold black + stars when significant (Holm), light gray with
    the p_adj value printed when non-significant, so an all-ns family is
    still visible on the plot. Widest span on top; fits under y=0.97."""
    if not fam:
        return
    pairs = []
    for pr in fam:
        xa, xb = sorted((t_to_x[pr[tag_key]], anchor_x))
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
        lw = 1.1 if sig else 0.7
        ax.plot([xa, xa, xb, xb], [y_br * 0.985, y_br, y_br, y_br * 0.985],
                color=col, lw=lw)
        txt = (f"{fmt_p_pair(p, p_adj)} ({stars(p_adj)})" if sig
               else f"ns (p_adj={p_adj:.2g})")
        ax.text((xa + xb) / 2, y_br + step * 0.12, txt,
                ha="center", va="bottom", fontsize=fontsize,
                color=col, fontweight="bold" if sig else "normal")


def main():
    ap = argparse.ArgumentParser(
        description="FFNN batch-size sweep (ffnn_simple @ w512, lr 1e-3, dp 0.0): "
                    "pooled-OOF AUC bars + DeLong vs anchor")
    ap.add_argument("--anchor", required=True,
                    help="REQUIRED reference batch tag = standing/default selection, e.g. bs256 "
                         "(bare value '256' also accepted). No default — decided per run.")
    ap.add_argument("--run-dirs", nargs="*", default=list(DEFAULT_RUN_DIRS),
                    help="batch campaign dir(s) holding bs*/models/ffnn/cv_results JSONs (default: runs/ffnn_sweep/batch_size)")
    ap.add_argument("--runtag", default="ffnn_sweep/batch_size")
    ap.add_argument("--alpha", type=float, default=ALPHA)
    ap.add_argument("--data-label", default="flank5-rmdup-19mer flat (L*D)",
                    help="data variant label for title/caption (default: flank5-rmdup-19mer flat (L*D))")
    args = ap.parse_args()

    anchor = str(args.anchor).strip()
    files = find_jsons(args.run_dirs)
    print(f"Run dirs: {args.run_dirs}\nFound {len(files)} cv_results JSONs")
    if not files:
        raise SystemExit("No cv_results_*.json found under given run dirs.")

    # load + dedupe per batch tag, latest timestamp wins
    by_bs = {}
    for f in files:
        try:
            rec = load_bs_json(f)
        except (OSError, ValueError, KeyError) as e:
            print(f"  WARN: unreadable {f} ({e}) — skipped")
            continue
        if rec is None:
            print(f"  WARN: no bs<value> dir component in {f} — skipped")
            continue
        prev = by_bs.get(rec["bs_tag"])
        if prev is None or rec["timestamp"] >= prev["timestamp"]:
            by_bs[rec["bs_tag"]] = rec

    if not by_bs:
        raise SystemExit("No usable JSONs with bs<value> dir tags found.")

    # anchor: full tag, or bare value ('256' -> 'bs256')
    if anchor not in by_bs and not anchor.startswith("bs") and ("bs" + anchor) in by_bs:
        anchor = "bs" + anchor
    if anchor not in by_bs:
        raise SystemExit(f"--anchor {anchor} not among loaded batch tags "
                         f"{sorted(by_bs)} — check anchor spelling / run completeness.")

    # x-axis order: batch size ascending (64, 256, 512)
    present = sorted(by_bs, key=lambda t: by_bs[t]["bs_value"])
    bs_order = ", ".join(by_bs[t]["bs_value_str"] for t in present)
    print(f"  batch order (ascending): {bs_order}")

    # row-identity check: all batch sizes must share the same pooled y_true
    ref_y = by_bs[present[0]]["y"]
    for t in present[1:]:
        yt = by_bs[t]["y"]
        if len(yt) != len(ref_y) or not (yt == ref_y).all():
            raise SystemExit(
                f"Row-identity FAILED: batch {t} y_true differs from {present[0]} "
                "(folds/labels differ — DeLong on pooled OOF invalid)")
    print(f"  row-identity OK: {len(ref_y)} pooled rows shared across {len(present)} batch sizes")
    y = ref_y

    # pooled OOF AUC per batch size (+ assert vs DeLong AUC)
    summary = []
    for t in present:
        rec = by_bs[t]
        pooled = float(roc_auc_score(y, rec["probs"]))
        auc_d = delong_test(y, rec["probs"], rec["probs"])[0]
        assert abs(pooled - auc_d) < 1e-9, f"{t}: sklearn AUC != DeLong AUC"
        rec["pooled_auc"] = pooled
        summary.append(rec)
        bs_disp = str(rec["bs_recorded"]) if rec["bs_recorded"] is not None else "absent"
        print(f"  {rec['bs_tag']:<8} {rec['model_id']:<18} pooled AUC={pooled:.4f} "
              f"fold-std={rec['fold_std']:.4f} n_params={rec['n_params']} "
              f"bs_json={bs_disp}  {Path(rec['file']).name}")

    # ── DeLong family: each batch size vs anchor (delta = bs − anchor) ──
    pa = by_bs[anchor]["probs"]
    fam = []
    for t in present:
        if t == anchor:
            continue
        auc_t, auc_a, d, se, z, p = delong_full(y, by_bs[t]["probs"], pa)
        fam.append(dict(bs_tag=t, anchor=anchor,
                        name_a=f"{by_bs[t]['model_id']}_{t}",
                        name_b=f"{by_bs[anchor]['model_id']}_{anchor}",
                        auc_a=auc_t, auc_b=auc_a, delta=d, se=se, z=z, p=p))
    holm_family(fam)
    nsig = sum(1 for pr in fam if pr["p_adj"] < args.alpha)
    sig_beaters = [pr for pr in fam if pr["delta"] > 0 and pr["p_adj"] < args.alpha]
    ref_is_champion = not sig_beaters
    # regime: data-driven from the loaded JSONs (lr/dropout at the reference)
    ref_rec = by_bs[anchor]
    ref_lr, ref_dp = ref_rec.get("lr_cfg"), ref_rec.get("dp_cfg")
    is_sensitivity = ((ref_lr is not None
                       and not math.isclose(ref_lr, 0.001, rel_tol=0.0, abs_tol=1e-12))
                      or (ref_dp is not None and ref_dp != 0.0))
    lr_disp = f"{ref_lr:g}" if ref_lr is not None else "default"
    dp_disp = f"{ref_dp:g}" if ref_dp is not None else "default"
    print(f"\nchampion-test family (reference {anchor}, the standing/default selection"
          + (", at carried anchor)" if is_sensitivity else ")")
          + f": {len(fam)} pairs, {nsig} significant (Holm, alpha={args.alpha})")
    print(f"  regime: lr={lr_disp}, dropout={dp_disp}"
          + (" — sensitivity (joint carry)" if is_sensitivity else " — selection (defaults)"))
    if sig_beaters:
        print(f"  NOTE: reference significantly BEATEN by "
              f"{', '.join(pr['bs_tag'] for pr in sig_beaters)} — champion edge moves there")
    else:
        print("  champion: reference keeps the selection (nothing significantly beats it)")
    for pr in sorted(fam, key=lambda r: by_bs[r["bs_tag"]]["bs_value"]):
        print(f"  {pr['bs_tag']:<8} vs {anchor}: delta={pr['delta']:+.4f} "
              f"se={pr['se']:.5f} p={pr['p']:.3g} p_adj={pr['p_adj']:.3g} ({stars(pr['p_adj'])})")

    # ── all-pairs DeLong (delta = larger-batch − smaller-batch) ──
    allpairs = []
    for i, ta in enumerate(present):
        for tb in present[i + 1:]:
            auc_a, auc_b, _d, se, _z, p = delong_full(y, by_bs[ta]["probs"], by_bs[tb]["probs"])
            delta = auc_b - auc_a  # larger-batch minus smaller-batch
            z = float(delta / se) if se > 0 else 0.0
            allpairs.append(dict(bs_a=ta, bs_b=tb,
                                 name_a=f"{by_bs[ta]['model_id']}_{ta}",
                                 name_b=f"{by_bs[tb]['model_id']}_{tb}",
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
    t_to_x = {t: x for x, t in enumerate(present)}
    vals = [by_bs[t]["pooled_auc"] for t in present]
    errs = [by_bs[t]["fold_std"] for t in present]
    ref_lbl = "reference:\nbs " + anchor[2:] + "\n(default" + \
              (", at carried anchor)" if is_sensitivity else ")")
    labels = [ref_lbl if t == anchor else t[2:] for t in present]

    fig, ax = plt.subplots(figsize=(max(9, len(present) * 1.1), 5.8))
    beater_tags = {pr["bs_tag"] for pr in sig_beaters}
    for x, t in zip(xs, present):
        v, e = by_bs[t]["pooled_auc"], by_bs[t]["fold_std"]
        if t == anchor:  # reference/standing selection: gray hatch + champion edge
            ax.bar(x, v, yerr=e, capsize=3, width=0.62, color=C_REF,
                   hatch="///", edgecolor="black",
                   linewidth=2.5 if ref_is_champion else 0.6)
        else:
            bold = t in beater_tags  # significant beater gets the champion edge
            ax.bar(x, v, yerr=e, capsize=3, width=0.62, color=C_ESMC,
                   edgecolor="black", linewidth=2.5 if bold else 0.6)
    for x, v, e in zip(xs, vals, errs):
        ax.text(x, v + e + 0.006, f"{v:.3f}", ha="center", fontsize=8, fontweight="bold")

    # data-driven note on the best non-reference value
    non_ref = [t for t in present if t != anchor]
    best_t = max(non_ref, key=lambda t: by_bs[t]["pooled_auc"])
    best_pr = next(pr for pr in fam if pr["bs_tag"] == best_t)
    note_y = by_bs[best_t]["pooled_auc"] + by_bs[best_t]["fold_std"] + 0.028
    if best_pr["p_adj"] < args.alpha:
        ax.text(t_to_x[best_t], note_y,
                f"beats reference (p_adj={best_pr['p_adj']:.2g})",
                ha="center", va="bottom", fontsize=6.5,
                color="black", fontweight="bold")
    else:
        ax.text(t_to_x[best_t], note_y, "highest swept (ns)",
                ha="center", va="bottom", fontsize=6.5,
                color="0.35", style="italic")

    _champion_brackets(ax, fam, "bs_tag", t_to_x, t_to_x[anchor], vals, args.alpha)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_xlabel("batch size (ascending)")
    ax.set_ylabel("AUC-ROC (pooled OOF; error bars = outer-fold std)")
    ax.set_ylim(0, 1.0)  # user spec: y-axis starts at 0
    ax.axhline(0.5, color="gray", lw=0.8, ls=":")
    ax.grid(axis="y", alpha=0.3)
    ax.set_title(f"FFNN batch-size sweep (ffnn_simple @ w512) on {args.data_label}\n"
                 f"(champion test: each batch size vs reference {anchor}, the default selection"
                 + (", at carried anchor)" if is_sensitivity else ")"),
                 fontsize=12)
    fig.tight_layout()
    png = plots_dir / "ffnn_batch_auc.png"
    fig.savefig(png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {png}")

    # ── CSV/TSV outputs ──
    bar_csv = plots_dir / "ffnn_batch_auc.csv"
    with open(bar_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["batch_tag", "batch_value", "model_id",
                                           "pooled_auc", "fold_std", "n_params",
                                           "anchor", "file"])
        w.writeheader()
        for t in present:
            rec = by_bs[t]
            w.writerow({"batch_tag": t, "batch_value": rec["bs_value_str"],
                        "model_id": rec["model_id"],
                        "pooled_auc": f"{rec['pooled_auc']:.6f}",
                        "fold_std": f"{rec['fold_std']:.6f}",
                        "n_params": rec["n_params"],
                        "anchor": str(t == anchor), "file": Path(rec["file"]).name})
    print(f"  wrote {bar_csv}")

    summ_csv = results_dir / "ffnn_batch_summary.csv"
    with open(summ_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["batch_tag", "batch_value", "model_id",
                                           "model_key", "pooled_auc", "fold_std",
                                           "fold_aucs", "n_rows", "n_params",
                                           "batch_recorded_json", "file"])
        w.writeheader()
        for t in present:
            rec = by_bs[t]
            w.writerow({"batch_tag": t, "batch_value": rec["bs_value_str"],
                        "model_id": rec["model_id"], "model_key": rec["model_key"],
                        "pooled_auc": f"{rec['pooled_auc']:.6f}",
                        "fold_std": f"{rec['fold_std']:.6f}",
                        "fold_aucs": ";".join(f"{a:.6f}" for a in rec["fold_aucs"]),
                        "n_rows": len(y), "n_params": rec["n_params"],
                        "batch_recorded_json": (str(rec["bs_recorded"])
                                                if rec["bs_recorded"] is not None else ""),
                        "file": Path(rec["file"]).name})
    print(f"  wrote {summ_csv}")

    stats_tsv = results_dir / "ffnn_batch_delong_stats.tsv"
    with open(stats_tsv, "w", newline="") as fh:
        fields = ["family", "batch_tag", "anchor", "name_a", "name_b",
                  "auc_a", "auc_b", "delta", "se", "z", "p", "p_adj", "significant"]
        w = csv.DictWriter(fh, fieldnames=fields, delimiter="\t")
        w.writeheader()
        for pr in sorted(fam, key=lambda r: by_bs[r["bs_tag"]]["bs_value"]):
            w.writerow({"family": "vs_anchor", "batch_tag": pr["bs_tag"],
                        "anchor": pr["anchor"],
                        "name_a": pr["name_a"], "name_b": pr["name_b"],
                        "auc_a": f"{pr['auc_a']:.6f}", "auc_b": f"{pr['auc_b']:.6f}",
                        "delta": f"{pr['delta']:+.6f}", "se": f"{pr['se']:.6f}",
                        "z": f"{pr['z']:.4f}", "p": f"{pr['p']:.3e}",
                        "p_adj": f"{pr['p_adj']:.3e}",
                        "significant": str(pr["p_adj"] < args.alpha)})
    print(f"  wrote {stats_tsv}")

    ap_tsv = results_dir / "ffnn_batch_delong_allpairs.tsv"
    with open(ap_tsv, "w", newline="") as fh:
        fields = ["family", "batch_a", "batch_b", "name_a", "name_b",
                  "auc_a", "auc_b", "delta", "se", "z", "p", "p_adj", "significant"]
        w = csv.DictWriter(fh, fieldnames=fields, delimiter="\t")
        w.writeheader()
        for pr in allpairs:
            w.writerow({"family": "allpairs", "batch_a": pr["bs_a"], "batch_b": pr["bs_b"],
                        "name_a": pr["name_a"], "name_b": pr["name_b"],
                        "auc_a": f"{pr['auc_a']:.6f}", "auc_b": f"{pr['auc_b']:.6f}",
                        "delta": f"{pr['delta']:+.6f}", "se": f"{pr['se']:.6f}",
                        "z": f"{pr['z']:.4f}", "p": f"{pr['p']:.3e}",
                        "p_adj": f"{pr['p_adj']:.3e}",
                        "significant": str(pr["p_adj"] < args.alpha)})
    print(f"  wrote {ap_tsv}")

    cap = (f"FFNN batch-size sweep (ffnn_simple @ w512, 1 hidden layer, lr {lr_disp}, "
           f"dropout {dp_disp}) on {args.data_label} (ESM-C-300M, raw flatten, no pooling). "
           "Bars: pooled out-of-fold AUC over 6 outer buckets (same vector DeLong "
           "tests); error bars: std of the 6 outer-fold AUCs. x-axis: batch size "
           "ascending. Selection rule (champion test): a swept batch size replaces "
           "the reference only if it SIGNIFICANTLY beats it (Holm-adjusted paired "
           f"DeLong, alpha {args.alpha:g}). The gray hatched bar is the "
           f"reference/standing selection ({anchor}"
           + (", at the carried anchor)" if is_sensitivity else ")")
           + ". Brackets always drawn: bold black + stars for significant pairs, "
           "light gray with p_adj for non-significant pairs. "
           "y-axis 0-1; chance = 0.5. Ignores F1/MCC (fixed 0.5 threshold).")
    if is_sensitivity:
        cap += (f" Sensitivity regime (joint carry: lr {lr_disp}, dropout {dp_disp}): "
                "batch separates only at the carried anchor.")
    print("\n" + "=" * 60 + "\n  CAPTION (paste below the figure):\n" + "=" * 60)
    print(cap)
    print("=" * 60)


if __name__ == "__main__":
    main()
