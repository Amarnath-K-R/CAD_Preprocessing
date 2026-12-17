"""
Paired augmentation analysis: each augmentation against no augmentation (no training).

Cells: 3 preprocessing methods (raw, clahe, ben_graham) x 3 models = 9 cells.
For each cell and each of the 10 augmentations: fold-level difference
    d_k = AUROC(Phase 2, augmentation, fold k) - AUROC(Phase 1, no augmentation, fold k)
Same method, model and fold (same patients, same split, same per-fold training seed 42 + k).
Reported: mean difference, bootstrap 95% CI (10,000 resamples of the 5 fold differences,
percentile), two-sided Wilcoxon signed-rank p (exact, n = 5), Benjamini-Hochberg adjusted over
the 90 tests. With n = 5 the smallest possible two-sided exact p is 0.0625, so no single cell
can reach p < 0.05 before or after adjustment.
Secondary, labelled: per augmentation pooled over the 9 cells (45 pairs; pairs share folds,
so they are not independent), BH over 10 tests.

Inputs (read only, released): tables/phase1_preprocessing/tier3_dl_metrics.csv (Phase 1),
tables/phase2_augmentation/aug_dl_metrics.csv (Phase 2).
Outputs (in --out, default <OUTPUT_ROOT>/results/revision/):
    augmentation_paired_cells.csv (90 rows), augmentation_paired_pooled_by_aug.csv (10 rows)

Usage:
    python scripts/revision/augmentation_paired/augmentation_paired.py
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from src.config import OUTPUT_ROOT  # noqa: E402

P1 = ROOT / "tables" / "phase1_preprocessing"
P2 = ROOT / "tables" / "phase2_augmentation"


def bh(p):
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(adj, 1.0)
    return out


def boot_ci(d, rng, n=10000):
    idx = rng.integers(0, len(d), size=(n, len(d)))
    m = d[idx].mean(axis=1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path(OUTPUT_ROOT) / "results" / "revision")
    OUT = ap.parse_args().out
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    p1 = pd.read_csv(P1 / "tier3_dl_metrics.csv")
    p2 = pd.read_csv(P2 / "aug_dl_metrics.csv")
    base = p1[p1.method.isin(["raw", "clahe", "ben_graham"])][["method", "model", "fold", "auroc"]]
    m = p2.merge(base.rename(columns={"method": "preprocess_method", "auroc": "auroc_p1"}),
                 on=["preprocess_method", "model", "fold"], how="left")
    m["diff"] = m.auroc - m.auroc_p1
    rows = []
    for (pm, model, aug), g in m.groupby(["preprocess_method", "model", "augmentation"]):
        g = g.sort_values("fold")
        d = g["diff"].dropna().values
        lo, hi = boot_ci(d, rng) if len(d) else (np.nan, np.nan)
        try:
            p = wilcoxon(d, alternative="two-sided", method="exact").pvalue if len(d) >= 1 and np.any(d != 0) else np.nan
        except Exception:
            p = np.nan
        rows.append({"preprocess_method": pm, "model": model, "augmentation": aug, "n_pairs": len(d),
                     "p1_auroc_mean": g.auroc_p1.mean(), "p2_auroc_mean": g.auroc.mean(),
                     "mean_diff": d.mean(), "boot_ci_low": lo, "boot_ci_high": hi,
                     "n_folds_aug_better": int((d > 0).sum()), "wilcoxon_p": p})
    cells = pd.DataFrame(rows)
    cells["wilcoxon_p_bh"] = bh(cells.wilcoxon_p.fillna(1.0))
    cells.to_csv(OUT / "augmentation_paired_cells.csv", index=False)

    pooled = []
    for aug, g in m.groupby("augmentation"):
        d = g["diff"].dropna().values
        lo, hi = boot_ci(d, rng)
        pooled.append({"augmentation": aug, "n_pairs": len(d), "mean_diff": d.mean(), "boot_ci_low": lo,
                       "boot_ci_high": hi, "n_pairs_aug_better": int((d > 0).sum()),
                       "wilcoxon_p": wilcoxon(d, alternative="two-sided").pvalue})
    pooled = pd.DataFrame(pooled)
    pooled["wilcoxon_p_bh"] = bh(pooled.wilcoxon_p)
    pooled.sort_values("mean_diff", ascending=False).to_csv(OUT / "augmentation_paired_pooled_by_aug.csv", index=False)
    print(cells.round(4).to_string())
    print(pooled.round(4).to_string())
    print("NaN AUROC: phase1", int(base.auroc.isna().sum()), "phase2", int(p2.auroc.isna().sum()),
          "| pairs", int(m["diff"].notna().sum()), "of", len(m))


if __name__ == "__main__":
    main()
