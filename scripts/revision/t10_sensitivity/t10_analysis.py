"""
T10: preprocessing parameter sensitivity and two combinations (ResNet50, EfficientNet-B3, 5 folds).

All T10 runs use the common runner (Phase 1 configuration, seed 42 + fold, fp32 validation).
Reference runs with the published setting (clahe_ref, unsharp_ref, frangi_ref) were trained in the
same way, so each variant is compared with a reference of identical conditions (paired by fold).
Published Phase 1 values (fp16 validation) are listed next to them for information.

Inputs: --run-dir, the runner output folder (metrics.csv) and its plan (--plan);
tables/phase1_preprocessing/tier3_dl_metrics.csv (published Phase 1 values, released).
Outputs (in --out, default = --run-dir): t10_summary.csv, t10_paired.csv, t10_report.md

Usage:
    python scripts/revision/t10_sensitivity/t10_analysis.py --run-dir results/t10 --plan results/t10/t10_plan.csv
"""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
REF = {"clahe_clip4": "clahe_ref", "clahe_tile16": "clahe_ref", "green_then_clahe": "clahe_ref",
       "bengraham_then_clahe": "clahe_ref", "unsharp_sigma1": "unsharp_ref", "unsharp_amount05": "unsharp_ref",
       "frangi_scales1to5": "frangi_ref", "frangi_gamma_auto": "frangi_ref"}
PUB = {"clahe_ref": "clahe", "unsharp_ref": "unsharp_mask", "frangi_ref": "frangi"}
EXTRA_PUB = {"green_then_clahe": "green_channel", "bengraham_then_clahe": "ben_graham"}


def md(df, digits=4):
    """Markdown table without the tabulate package."""
    def f(v):
        if isinstance(v, float):
            return "" if math.isnan(v) else f"{v:.{digits}f}"
        return str(v)
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(f(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    OUT = args.out or args.run_dir
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    m = pd.read_csv(args.run_dir / "metrics.csv")
    plan = pd.read_csv(args.plan)
    p1 = pd.read_csv(ROOT / "tables" / "phase1_preprocessing" / "tier3_dl_metrics.csv")
    summ = []
    for (v, mod), g in m.groupby(["method", "model"], sort=False):
        pub = PUB.get(v)
        pubv = p1[(p1.method == pub) & (p1.model == mod)].auroc.mean() if pub else np.nan
        summ.append({"variant": v, "model": mod, "n_folds": len(g), "auroc_mean": g.auroc.mean(), "auroc_sd": g.auroc.std(),
                     "patient_auroc_mean": g.patient_auroc.mean(), "patient_auroc_sd": g.patient_auroc.std(),
                     "sensitivity": g.sensitivity.mean(), "specificity": g.specificity.mean(),
                     "best_epoch_mean": g.best_epoch.mean(), "epochs_run_mean": g.epochs_run.mean(),
                     "published_phase1_auroc": pubv})
    summ = pd.DataFrame(summ)
    summ.to_csv(OUT / "t10_summary.csv", index=False)
    paired = []
    for v, ref in REF.items():
        for mod in ("resnet50", "efficientnet_b3"):
            a = m[(m.method == v) & (m.model == mod)].set_index("fold").auroc
            b = m[(m.method == ref) & (m.model == mod)].set_index("fold").auroc
            f = a.index.intersection(b.index)
            if len(f) == 0:
                continue
            d = (a[f] - b[f]).values
            bs = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
            row = {"variant": v, "reference": ref, "model": mod, "n_folds": len(d), "mean_diff_auroc": d.mean(),
                   "ci_low": np.percentile(bs, 2.5), "ci_high": np.percentile(bs, 97.5), "n_variant_better": int((d > 0).sum())}
            if v in EXTRA_PUB:  # also against the first step alone (published Phase 1, fp16 validation)
                c = p1[(p1.method == EXTRA_PUB[v]) & (p1.model == mod)].set_index("fold").auroc
                row["vs_published_" + EXTRA_PUB[v]] = (a[f] - c.reindex(f)).mean()
            paired.append(row)
    paired = pd.DataFrame(paired)
    paired.to_csv(OUT / "t10_paired.csv", index=False)
    not_run = sorted(set(plan.run_id) - set(m.run_id))
    failed = pd.read_csv(args.run_dir / "failed.csv") if (args.run_dir / "failed.csv").exists() else pd.DataFrame()
    txt = ["# T10 Preprocessing parameter sensitivity", "",
           f"Runs finished: {len(m)} of {len(plan)}. Not run: {len(not_run)}. Failed: {len(failed)}.", "",
           "## Mean over folds", "", md(summ), "",
           "## Paired by fold against the reference run with the published setting (same runner)", "", md(paired), "",
           "Bootstrap 95% CI: 10,000 resamples of the 5 fold differences."]
    if not_run:
        txt += ["", "Not run (time cap or missing images): " + ", ".join(not_run)]
    (OUT / "t10_report.md").write_text("\n".join(txt) + "\n", encoding="utf-8")
    print("\n".join(txt))


if __name__ == "__main__":
    main()
