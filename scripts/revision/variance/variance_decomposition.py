"""
Variance decomposition of AUROC and saliency agreement (no training).

Fold-level AUROC, ANOVA by ordinary least squares with fold as a block:
  Phase 1 (tables/phase1_preprocessing/tier3_combined.csv, 11 methods x 6 classifiers x 5 folds = 330 runs):
      AUROC ~ fold + architecture + preprocessing + architecture:preprocessing
  Phase 1 deep learning only (165 runs), same model.
  Phase 2 (tables/phase2_augmentation/aug_dl_metrics.csv, 3 methods x 10 augmentations x 3 architectures x 5 folds = 450):
      AUROC ~ fold + architecture + preprocessing + augmentation + all two-way interactions
Saliency IoU (tables/phase4_explainability/consistency_scores.csv, 3 architectures x 55 method pairs x 4 images):
      IoU ~ image + architecture + method_pair + architecture:method_pair
Each term: SS (type II: drop of the residual sum of squares when the term is removed from the
model that holds all terms that do not contain it), partial eta squared = SS / (SS + SS_residual),
eta squared = SS / SS_total, F and p. The designs are balanced, so type I and II agree for main
effects. With one run per cell and fold, the residual is the 3-way (or higher) interaction.

Variance share of a term = eta squared (SS of the term / total SS).

Outputs (in --out, default <OUTPUT_ROOT>/results/revision/): variance_anova.csv

Usage:
    python scripts/revision/variance/variance_decomposition.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import f as fdist

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.config import OUTPUT_ROOT  # noqa: E402

TABLES = ROOT / "tables"


def design(df, terms):
    cols = [np.ones(len(df))]
    for t in terms:
        parts = t.split(":")
        if len(parts) == 1:
            d = pd.get_dummies(df[t].astype(str), drop_first=True, dtype=float)
            cols += [d[c].values for c in d.columns]
        else:
            a = pd.get_dummies(df[parts[0]].astype(str), drop_first=True, dtype=float)
            b = pd.get_dummies(df[parts[1]].astype(str), drop_first=True, dtype=float)
            cols += [a[x].values * b[y].values for x in a.columns for y in b.columns]
    return np.column_stack(cols)


def rss(df, y, terms):
    X = design(df, terms)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ beta
    return float(r @ r), np.linalg.matrix_rank(X)


def anova(df, yname, terms, label):
    d = df.dropna(subset=[yname]).copy()
    y = d[yname].values.astype(float)
    rss_full, rank_full = rss(d, y, terms)
    df_res = len(y) - rank_full
    sst = float(((y - y.mean()) ** 2).sum())
    rows = []
    for t in terms:
        # type II: compare the model of all terms that do not strictly contain t, with and without t
        base = [u for u in terms if not set(t.split(":")) < set(u.split(":"))]
        rss_with, rank_with = rss(d, y, base)
        rss_red, rank_red = rss(d, y, [u for u in base if u != t])
        ss, dfe = rss_red - rss_with, rank_with - rank_red
        F = (ss / dfe) / (rss_full / df_res) if df_res > 0 else np.nan
        rows.append({"analysis": label, "term": t, "df": dfe, "SS": ss, "F": F,
                     "p": 1 - fdist.cdf(F, dfe, df_res) if df_res > 0 else np.nan,
                     "partial_eta_sq": ss / (ss + rss_full), "eta_sq": ss / sst})
    rows.append({"analysis": label, "term": "residual", "df": df_res, "SS": rss_full, "F": np.nan, "p": np.nan,
                 "partial_eta_sq": np.nan, "eta_sq": rss_full / sst})
    rows.append({"analysis": label, "term": "total", "df": len(y) - 1, "SS": sst, "F": np.nan, "p": np.nan,
                 "partial_eta_sq": np.nan, "eta_sq": 1.0})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path(OUTPUT_ROOT) / "results" / "revision")
    OUT = ap.parse_args().out
    OUT.mkdir(parents=True, exist_ok=True)
    p1 = pd.read_csv(TABLES / "phase1_preprocessing" / "tier3_combined.csv")
    p1 = p1.rename(columns={"model": "architecture", "method": "preprocessing"})
    p2 = pd.read_csv(TABLES / "phase2_augmentation" / "aug_dl_metrics.csv")
    p2 = p2.rename(columns={"model": "architecture", "preprocess_method": "preprocessing"})
    sal = pd.read_csv(TABLES / "phase4_explainability" / "consistency_scores.csv")
    sal["method_pair"] = sal.method_a + "|" + sal.method_b
    sal = sal.rename(columns={"model": "architecture", "sample": "image"})
    rows = []
    rows += anova(p1, "auroc", ["fold", "architecture", "preprocessing", "architecture:preprocessing"], "phase1_all_330")
    rows += anova(p1[p1.source == "dl"], "auroc", ["fold", "architecture", "preprocessing", "architecture:preprocessing"],
                  "phase1_dl_165")
    rows += anova(p2, "auroc", ["fold", "architecture", "preprocessing", "augmentation", "architecture:preprocessing",
                                "architecture:augmentation", "preprocessing:augmentation"], "phase2_450")
    rows += anova(sal, "iou", ["image", "architecture", "method_pair", "architecture:method_pair"], "saliency_iou_660")
    rows += anova(sal, "pearson", ["image", "architecture", "method_pair", "architecture:method_pair"], "saliency_pearson_660")
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "variance_anova.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.round(4).to_string())
    print("rows used: p1", p1.auroc.notna().sum(), "p2", p2.auroc.notna().sum(), "sal", sal.iou.notna().sum(),
          "pearson NaN", int(sal.pearson.isna().sum()))


if __name__ == "__main__":
    main()
