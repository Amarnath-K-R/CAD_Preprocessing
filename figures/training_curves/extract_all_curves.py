"""Extract per-epoch training curves for every Phase 1 deep learning run from the training log.

Same parsing rules as extract_curves.py, generalised to all (method, model, fold) runs.
The raw training log is not part of this repository; pass its path with --log.

Usage (from the repository root):
  python figures/training_curves/extract_all_curves.py \
      --log path/to/p1_06_full.txt \
      --tier3 tables/phase1_preprocessing/tier3_dl_metrics.csv

Writes, next to this script:
  all_dl_curves.csv        one row per (method, model, fold, epoch)
  all_dl_fold_summary.csv  one row per (method, model, fold), with a cross-check
                           against tier3_dl_metrics.csv (matches_tier3)
"""
import argparse
import re
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent

re_head = re.compile(r"\[INFO\]\s+(\w+) \| (\w+) \| fold (\d)\s*$")
re_epoch = re.compile(
    r"Epoch\s+(\d+)/(\d+) \| loss=([\d.]+) \| val_auroc=([\d.]+) \| lr=([\d.eE+-]+) \| [\d.]+s( \[best\])?"
)
re_stop = re.compile(r"Early stopping at epoch (\d+) \(no improvement for (\d+) epochs\)")
re_loaded = re.compile(r"Loaded best weights \(epoch (\d+), val_auroc=([\d.]+)\)")
re_done = re.compile(r"DONE fold (\d) \| AUROC=([\d.na]+) .*best_epoch=(\d+)")


def parse(log_path: Path):
    rows, runs, cur = [], [], None
    with open(log_path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.rstrip("\r\n")
            m = re_head.search(line)
            if m:
                cur = {"method": m.group(1), "model": m.group(2), "fold": int(m.group(3)),
                       "max_epochs": None, "early_stop_epoch": None, "loaded_best_epoch": None,
                       "loaded_best_val_auroc": None, "log_test_auroc": None}
                continue
            if cur is None:
                continue
            m = re_epoch.search(line)
            if m:
                cur["max_epochs"] = int(m.group(2))
                rows.append({"method": cur["method"], "model": cur["model"], "fold": cur["fold"],
                             "epoch": int(m.group(1)), "train_loss": float(m.group(3)),
                             "val_auroc": float(m.group(4)), "lr": float(m.group(5))})
                continue
            m = re_stop.search(line)
            if m:
                cur["early_stop_epoch"] = int(m.group(1))
                continue
            m = re_loaded.search(line)
            if m:
                cur["loaded_best_epoch"] = int(m.group(1))
                cur["loaded_best_val_auroc"] = float(m.group(2))
                continue
            m = re_done.search(line)
            if m:
                try:
                    cur["log_test_auroc"] = float(m.group(2))
                except ValueError:
                    cur["log_test_auroc"] = float("nan")
                runs.append(cur)
                cur = None
    return pd.DataFrame(rows), pd.DataFrame(runs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True, type=Path)
    ap.add_argument("--tier3", required=True, type=Path)
    args = ap.parse_args()

    df, runs = parse(args.log)
    key = ["method", "model", "fold"]
    if runs.duplicated(key).any():
        raise SystemExit("Duplicate runs in log: " + str(runs[runs.duplicated(key)][key].values.tolist()))

    g = df.groupby(key)
    summ = g.agg(epochs_run=("epoch", "max"), n_epoch_rows=("epoch", "size"),
                 best_val_auroc_from_curve=("val_auroc", "max")).reset_index()
    summ["argmax_val_auroc_epoch"] = g.apply(lambda x: int(x.loc[x.val_auroc.idxmax(), "epoch"]),
                                             include_groups=False).values
    runs = runs.merge(summ, on=key, how="left")
    runs["epochs_contiguous"] = runs.epochs_run == runs.n_epoch_rows

    t3 = pd.read_csv(args.tier3)[key + ["best_epoch", "best_val_auroc", "auroc"]]
    t3 = t3.rename(columns={"best_epoch": "tier3_best_epoch", "best_val_auroc": "tier3_best_val_auroc",
                            "auroc": "tier3_test_auroc"})
    runs = t3.merge(runs, on=key, how="left", indicator=True)
    runs["in_log"] = runs.pop("_merge") == "both"
    runs["matches_tier3"] = (runs.in_log
                             & (runs.tier3_best_epoch == runs.loaded_best_epoch)
                             & ((runs.tier3_best_val_auroc - runs.loaded_best_val_auroc).abs() < 5e-4)
                             & ((runs.tier3_test_auroc - runs.log_test_auroc).abs() < 5e-4))

    # Curve status. A run whose best epoch and best validation AUROC match the reported
    # result has a valid curve, even if its test AUROC was NaN in this log and was
    # re-scored later from the same saved weights (fp16 inference overflow, fixed in predict()).
    # A run with no best epoch in this log failed here and was retrained later; that
    # retraining is not in this log, so its curve is dropped from all_dl_curves.csv.
    val_ok = (runs.tier3_best_epoch == runs.loaded_best_epoch) & \
             ((runs.tier3_best_val_auroc - runs.loaded_best_val_auroc).abs() < 5e-4)
    runs["curve_status"] = "matches_reported_result"
    runs.loc[val_ok & ~runs.matches_tier3, "curve_status"] = "curve_valid_test_auroc_rescored_later"
    runs.loc[~val_ok, "curve_status"] = "failed_in_this_log_retrained_later_log_missing"
    failed = set(map(tuple, runs.loc[~val_ok, key].values.tolist()))
    df = df[[t not in failed for t in zip(df.method, df.model, df.fold)]].copy()

    best = runs.set_index(key)["loaded_best_epoch"].to_dict()
    last = runs.set_index(key)["epochs_run"].to_dict()
    k = list(zip(df.method, df.model, df.fold))
    df["is_best_epoch"] = [best.get(t) == e for t, e in zip(k, df.epoch)]
    df["is_last_epoch"] = [last.get(t) == e for t, e in zip(k, df.epoch)]
    # The trainer logs val_auroc = 0.0 when roc_auc_score raises, which happened when the
    # model returned NaN probabilities (fp16 overflow, EfficientNet-B3, before the fp32 fix).
    # The logged value is kept; this flag marks it as "not computed", not as a real AUROC of 0.
    df["val_auroc_not_computed"] = df["val_auroc"] == 0.0
    df = df[key + ["epoch", "train_loss", "val_auroc", "lr", "is_best_epoch", "is_last_epoch",
                   "val_auroc_not_computed"]]

    df.to_csv(OUT / "all_dl_curves.csv", index=False)
    runs.to_csv(OUT / "all_dl_fold_summary.csv", index=False)
    print(f"runs in tier3: {len(runs)} | in log: {int(runs.in_log.sum())} | "
          f"match tier3: {int(runs.matches_tier3.sum())} | epoch rows: {len(df)}")
    print(runs.curve_status.value_counts().to_string())
    nc = df[df.val_auroc_not_computed]
    print(f"epochs with val_auroc not computed: {len(nc)} in {nc.groupby(key).ngroups} runs "
          f"({sorted(nc.model.unique())})")
    print("Dropped (failed in this log):", sorted(failed))


if __name__ == "__main__":
    main()
