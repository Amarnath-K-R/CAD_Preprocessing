"""Extract per-epoch training curves for ResNet50 (Raw, Frangi) from logs/p1_06_full.txt.

Read-only on all existing files. Writes:
  revision_v2/curves/resnet50_raw_frangi_curves.csv
  revision_v2/curves/fold_summary.csv
Run from the project root:
  venv/Scripts/python.exe revision_v2/curves/extract_curves.py
"""
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "logs" / "p1_06_full.txt"
TIER3 = ROOT / "scripts" / "phase1_preprocessing" / "results" / "tier3_dl_metrics.csv"
OUT = Path(__file__).resolve().parent

METHODS = ["raw", "frangi"]
MODEL = "resnet50"

re_head = re.compile(r"\[INFO\]\s+(\w+) \| (\w+) \| fold (\d)\s*$")
re_epoch = re.compile(
    r"Epoch\s+(\d+)/(\d+) \| loss=([\d.]+) \| val_auroc=([\d.]+) \| lr=([\d.eE+-]+) \| [\d.]+s( \[best\])?"
)
re_stop = re.compile(r"Early stopping at epoch (\d+) \(no improvement for (\d+) epochs\)")
re_loaded = re.compile(r"Loaded best weights \(epoch (\d+), val_auroc=([\d.]+)\)")
re_done = re.compile(r"DONE fold (\d) \| AUROC=([\d.]+) .*best_epoch=(\d+)")

rows, folds = [], []
cur = None
with open(LOG, encoding="utf-8", errors="replace") as fh:
    for line in fh:
        line = line.rstrip("\r\n")
        m = re_head.search(line)
        if m:
            method, model, fold = m.group(1), m.group(2), int(m.group(3))
            cur = {"method": method, "fold": fold, "max_epochs": None, "early_stop_epoch": None,
                   "patience_logged": None, "loaded_best_epoch": None, "loaded_best_val_auroc": None,
                   "done_best_epoch": None, "test_auroc": None} if (method in METHODS and model == MODEL) else None
            continue
        if cur is None:
            continue
        m = re_epoch.search(line)
        if m:
            cur["max_epochs"] = int(m.group(2))
            rows.append({"method": cur["method"], "fold": cur["fold"], "epoch": int(m.group(1)),
                         "train_loss": float(m.group(3)), "val_auroc": float(m.group(4)),
                         "lr": float(m.group(5)), "best_tag": bool(m.group(6))})
            continue
        m = re_stop.search(line)
        if m:
            cur["early_stop_epoch"], cur["patience_logged"] = int(m.group(1)), int(m.group(2))
            continue
        m = re_loaded.search(line)
        if m:
            cur["loaded_best_epoch"], cur["loaded_best_val_auroc"] = int(m.group(1)), float(m.group(2))
            continue
        m = re_done.search(line)
        if m:
            cur["test_auroc"], cur["done_best_epoch"] = float(m.group(2)), int(m.group(3))
            folds.append(cur)
            cur = None

df = pd.DataFrame(rows)
fs = pd.DataFrame(folds)

# Completeness check: 5 folds per method, contiguous epochs starting at 1.
problems = []
for method in METHODS:
    got = sorted(fs.loc[fs.method == method, "fold"].tolist())
    if got != [0, 1, 2, 3, 4]:
        problems.append(f"{method}: folds found {got}")
for (method, fold), g in df.groupby(["method", "fold"]):
    ep = g["epoch"].tolist()
    if ep != list(range(1, len(ep) + 1)):
        problems.append(f"{method} fold {fold}: epochs not contiguous {ep}")
if problems:
    raise SystemExit("INCOMPLETE LOG:\n" + "\n".join(problems))

# Best epoch: from the log's 'Loaded best weights' line; cross-check with argmax and [best] tags.
fs = fs.sort_values(["method", "fold"]).reset_index(drop=True)
checks = []
for i, r in fs.iterrows():
    g = df[(df.method == r.method) & (df.fold == r.fold)]
    argmax_ep = int(g.loc[g["val_auroc"].idxmax(), "epoch"])  # idxmax = first max, matches strict '>'
    last_tag_ep = int(g.loc[g["best_tag"], "epoch"].max())
    fs.loc[i, "epochs_run"] = int(g["epoch"].max())
    fs.loc[i, "argmax_val_auroc_epoch"] = argmax_ep
    fs.loc[i, "last_best_tag_epoch"] = last_tag_ep
    fs.loc[i, "best_val_auroc_from_curve"] = float(g["val_auroc"].max())
    checks.append(r.loaded_best_epoch == argmax_ep == last_tag_ep == r.done_best_epoch)
fs["best_epoch_sources_agree"] = checks

# Cross-check against the reported results file.
t3 = pd.read_csv(TIER3)
t3 = t3[(t3.model == MODEL) & (t3.method.isin(METHODS))][["method", "fold", "best_epoch", "best_val_auroc", "auroc"]]
fs = fs.merge(t3.rename(columns={"best_epoch": "tier3_best_epoch", "best_val_auroc": "tier3_best_val_auroc",
                                  "auroc": "tier3_test_auroc"}), on=["method", "fold"], how="left")
fs["matches_tier3"] = ((fs.tier3_best_epoch == fs.loaded_best_epoch)
                       & ((fs.tier3_best_val_auroc - fs.loaded_best_val_auroc).abs() < 5e-4)
                       & ((fs.tier3_test_auroc - fs.test_auroc).abs() < 5e-4))

best = fs.set_index(["method", "fold"])["loaded_best_epoch"]
last = fs.set_index(["method", "fold"])["epochs_run"]
df["is_best_epoch"] = [best[(m, f)] == e for m, f, e in zip(df.method, df.fold, df.epoch)]
df["is_last_epoch"] = [last[(m, f)] == e for m, f, e in zip(df.method, df.fold, df.epoch)]
df = df[["method", "fold", "epoch", "train_loss", "val_auroc", "lr", "is_best_epoch", "is_last_epoch"]]

df.to_csv(OUT / "resnet50_raw_frangi_curves.csv", index=False)
fs.to_csv(OUT / "fold_summary.csv", index=False)
pd.set_option("display.width", 250)
print(fs.drop(columns=["max_epochs"]).to_string(index=False))
print("\nrows:", len(df), "| max_epochs logged:", sorted(fs.max_epochs.unique()))
