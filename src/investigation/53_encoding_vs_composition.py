#!/usr/bin/env python3
"""
53_encoding_vs_composition.py -- combined AA-encoding + AA-composition bar
figure: the encodings-only plot (runs/is_encodings_helping_v2) plus the
compositional comparison (runs/try_out_compositional).

Bars: every AA encoding available in the campaign plus AA composition
(handcrafted_compositional deliberately left out). Two variants are
written: sparse excluded (default) and sparse included (_with_sparse).
Brackets: significant BLOSUM50-centred DeLong contrasts (Holm within the
encoding family) plus AA composition vs BLOSUM50 (Holm within the
compositional family, read from compositional_delong_pairs.tsv).

Output:
    runs/is_encodings_helping_v2/plots/
        is_encodings_helping_v2_encodings_only_with_compositional.png
        is_encodings_helping_v2_encodings_only_with_compositional_with_sparse.png
        (+ a _caption.txt next to each)

Run from repo root:
    env_esmc/bin/python src/investigation/53_encoding_vs_composition.py
"""
from __future__ import annotations

import csv
import glob
import importlib.util
import json
import os
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# pin the split BEFORE d18 (and hence config) is imported
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ["THESIS_VARIANT"] = "none"
os.environ["THESIS_SPLIT"] = str(
    PROJECT_ROOT / "data" / "processed" / "df_all_with_folds.csv")

spec = importlib.util.spec_from_file_location(
    "d18", PROJECT_ROOT / "src" / "investigation" / "18_encodings_sweep_delong.py")
d18 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d18)

CAMPAIGN = PROJECT_ROOT / "runs" / "is_encodings_helping_v2"
COMPOSITIONAL = PROJECT_ROOT / "runs" / "try_out_compositional"
PLOTS = CAMPAIGN / "plots"
C_COMP = "#FDB462"          # AA-composition orange (22_compositional_barplot.py)


def main():
    split = pd.read_csv(d18.SPLIT_DATA_PATH)
    fold_vec = split["fold"].to_numpy(dtype=int)
    y = split["label"].to_numpy(dtype=int)
    print(f"Split: {d18.SPLIT_DATA_PATH.name}  n={len(y)}")

    models = {}
    for p in sorted(glob.glob(str(CAMPAIGN / "models" / "*" /
                                 "cv_results_*.json"))):
        m = d18.load_model(p, fold_vec, y, os.path.basename(p))
        models[m["key"]] = m
    # AA composition: cv_results value + the saved compositional DeLong pair
    js = sorted(glob.glob(str(COMPOSITIONAL / "models" / "flat" /
                            "cv_results_xgb_compositional_flat_*.json")))
    s = json.loads(Path(js[-1]).read_text())["cv_summary"]["auc_roc"]
    comp_auc, comp_std = s["mean"], s["std"]
    p_c = p_adj_c = None
    with open(COMPOSITIONAL / "results" /
              "compositional_delong_pairs.tsv") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if {r["arm_a"], r["arm_b"]} == {"compositional", "blosum50"}:
                p_c, p_adj_c = float(r["p_delong"]), float(r["p_holm"])
                break
    if p_c is None:
        raise SystemExit("FATAL: compositional vs blosum50 pair not found")
    p_txt = ("p<0.001" if p_adj_c < 1e-3 else f"p={p_adj_c:.2g}")
    print(f"AA composition: {comp_auc:.4f} +/- {comp_std:.4f}  {p_txt}")

    # two variants: sparse excluded (default) and sparse included
    for suffix, exclude in (("", ("sparse",)), ("_with_sparse", ())):
        encs = [e for e in d18.ENCODINGS
                if e in models and e not in set(exclude)]
        print(f"Encodings plotted [{suffix or 'no sparse'}]: {encs}")

        # DeLong family: pairwise among the plotted encodings, Holm
        fam = []
        for i, a in enumerate(encs):
            for b in encs[i + 1:]:
                _aa, _ab, d, _se, _z, p = d18.delong_full(
                    y, models[a]["probs"], models[b]["probs"])
                fam.append(dict(name_a=a, name_b=b, delta=d, p=p))
        d18.holm_family(fam)

        out_png = (PLOTS / "is_encodings_helping_v2_encodings_only_"
                   f"with_compositional{suffix}.png")
        footnote = d18.plot_encodings_only(
            models, fam, out_png,
            "is_encodings_helping_v2_delong_stats.tsv",
            exclude=exclude,
            extra_bars=[("compositional", "AA composition", comp_auc,
                         comp_std, C_COMP)],
            extra_pairs=[("compositional", "blosum50", p_c, p_adj_c)],
            extra_legend=[("AA encoding", d18.C_SOLO),
                          ("AA composition", C_COMP)],
            extra_footnote=f"AA composition vs BLOSUM50: {p_txt} "
                           f"(compositional family).",
            draw_footnote=False, legend_below=True, stars_only=True,
            title_fontsize=16,
            title="XGBoost performance across encoding schemes and "
                  "compositional data")
        cap = Path(str(out_png).replace(".png", "_caption.txt"))
        cap.write_text(footnote + "\n")
        print(f"  Saved: {cap}")


if __name__ == "__main__":
    main()
