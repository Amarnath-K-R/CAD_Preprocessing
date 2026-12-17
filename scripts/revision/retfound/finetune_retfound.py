"""
Revision: RETFound fine tuning
Fine tune RETFound (ViT-L/16, colour fundus MAE weights) on the benchmark's own
patient level folds, for comparison with ResNet50, EfficientNet-B3 and ViT-B16.

RETFound: https://github.com/rmaphoh/RETFound_MAE (Zhou et al., Nature 2023).
The RETFound code and weights keep their own licence (CC BY-NC 4.0). They are not part of
this repository and are not covered by its MIT licence. Download the colour fundus weights
(RETFound_mae_natureCFP.pth) from the RETFound repository and pass the path with --weights.

Inputs:
    preprocessed/{method}/      images from Phase 1 script 01 (raw, clahe, ben_graham)
    RETFound CFP weights        RETFound_mae_natureCFP.pth, given with --weights or the
                                RETFOUND_WEIGHTS environment variable. Loaded in place,
                                never copied.

Outputs (in --out, default <OUTPUT_ROOT>/results/retfound/, ignored by git):
    retfound_metrics.csv        one row per (method, fold): image level and patient level
                                test metrics, best epoch, epochs run, time
    retfound_epochs.csv         one row per (method, fold, epoch): training loss,
                                validation AUROC, learning rate, time, GPU memory
    predictions/{method}_fold{k}.csv, predictions/retfound_{method}_f{k}_{val|test}.csv
                                per image validation and test predictions of the best
                                epoch model (the val and test files feed
                                scripts/revision/thresholds/thresholds.py). They hold
                                patient ids and image paths: keep them local, never
                                publish them.
    run_config.json             all settings, package versions, GPU, weights checksum, run time
    logs/finetune_retfound.txt  full log

Recipe (shared with the other deep models of the benchmark):
    patient level 5 fold split from get_patient_splits() (seed 42), same validation split;
    CADDataset input (224 x 224, ImageNet normalisation, no augmentation, as in Phase 1);
    AdamW; cosine learning rate schedule; class weighted cross entropy ("balanced" weights
    from the training images); up to 50 epochs; early stopping on validation AUROC with
    patience 7; the weights of the best validation AUROC are restored; test metrics per
    image at threshold 0.5, CAD as the positive class (as in script 06).
RETFound settings (from RETFound_MAE main_finetune.py, util/lr_decay.py, util/lr_sched.py):
    global average pooling of patch tokens with fc_norm; new linear head initialised with
    trunc_normal(std=2e-5); drop path 0.2; weight decay 0.05 (none on 1-D parameters and
    cls_token / pos_embed); layer wise learning rate decay 0.65; base learning rate 5e-3,
    lr = blr x effective batch / 256; 10 linear warmup epochs then half cycle cosine to
    min_lr 1e-6, updated at every optimiser step.
Memory settings for a 20 GB GPU: bf16 autocast for training, gradient checkpointing,
gradient accumulation. Evaluation runs in fp32.
Additions for this script: patient level test metrics (mean CAD probability over the
images of each patient) are reported next to the image level metrics; early stopping
cannot stop a run before the warmup has ended (--min-epochs, default = warmup epochs).

Usage:
    python scripts/revision/retfound/finetune_retfound.py --weights <path> --smoke
    python scripts/revision/retfound/finetune_retfound.py --weights <path>
    python scripts/revision/retfound/finetune_retfound.py --weights <path> --resume
"""

import argparse
import gc
import hashlib
import json
import logging
import math
import os
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import pandas as pd
import sklearn
import timm
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.utils.class_weight import compute_class_weight
from timm.layers import trunc_normal_
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import OUTPUT_ROOT, RANDOM_SEED
from src.data_loader import CADDataset, get_patient_splits, scan_dataset
from src.utils.metrics import compute_classification_metrics

RESULTS_DIR = Path(OUTPUT_ROOT) / "results" / "retfound"
METHODS_DEF = ["raw", "clahe", "ben_graham"]

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
CFG = {
    "model": "vit_large_patch16_224",        # timm ViT-L/16, same layout as RETFound_mae
    "input_size": 224,
    "num_classes": 2,
    "global_pool": "avg",                    # mean of patch tokens + fc_norm (RETFound)
    "drop_path": 0.2,                        # RETFound default
    "head_init_std": 2e-5,                   # RETFound main_finetune.py
    "effective_batch": 32,                   # same as the benchmark (DL_TRAINING batch_size)
    "micro_batch": 16,                       # per forward pass
    "eval_batch": 64,
    "blr": 5e-3,                             # RETFound default
    "layer_decay": 0.65,                     # RETFound default
    "weight_decay": 0.05,                    # RETFound default
    "min_lr": 1e-6,                          # RETFound default
    "warmup_epochs": 10,                     # RETFound default
    "epochs": 50,                            # benchmark and RETFound
    "patience": 7,                           # benchmark
    "grad_clip": 1.0,                        # benchmark (DLTrainer)
    "num_workers": 4,                        # benchmark
    "train_dtype": "bfloat16",
    "eval_dtype": "float32",
    "grad_checkpointing": True,
    "threshold": 0.5,
}


def _setup_logging(out_dir: Path) -> logging.Logger:
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(out_dir / "logs" / "finetune_retfound.txt", mode="a"),
        ],
    )
    return logging.getLogger("finetune_retfound")


logger = logging.getLogger("finetune_retfound")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _seed_everything(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


def _file_info(path: Path) -> dict:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return {"file": path.name, "size_bytes": path.stat().st_size, "sha256": h.hexdigest()}


def build_retfound(weights_path: Path, cfg: dict) -> nn.Module:
    """RETFound ViT-L/16 with a new binary head.

    Loading: timm vit_large_patch16_224, checkpoint["model"], strict=False. Head and pooling follow RETFound main_finetune.py: global average pooling
    with fc_norm, and head weights from trunc_normal(std=2e-5).
    """
    model = timm.create_model(cfg["model"], pretrained=False, num_classes=cfg["num_classes"],
                              global_pool=cfg["global_pool"], drop_path_rate=cfg["drop_path"],
                              img_size=cfg["input_size"])
    ckpt  = torch.load(weights_path, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt)
    state = {k: v for k, v in state.items() if not k.startswith("head.")}
    if state["pos_embed"].shape != model.pos_embed.shape:
        raise ValueError(f"pos_embed shape {tuple(state['pos_embed'].shape)} does not match "
                         f"the model {tuple(model.pos_embed.shape)}")
    msg = model.load_state_dict(state, strict=False)
    expected_missing = {"head.weight", "head.bias", "fc_norm.weight", "fc_norm.bias"}
    if set(msg.missing_keys) != expected_missing:
        raise RuntimeError(f"Unexpected missing keys: {sorted(set(msg.missing_keys) - expected_missing)}")
    n_decoder = sum(k.startswith("decoder") for k in msg.unexpected_keys)
    logger.info("  RETFound loaded | missing (new): %s | unexpected: %d (%d MAE decoder, %s)",
                sorted(msg.missing_keys), len(msg.unexpected_keys), n_decoder,
                sorted(k for k in msg.unexpected_keys if not k.startswith("decoder")))
    trunc_normal_(model.head.weight, std=cfg["head_init_std"])
    nn.init.zeros_(model.head.bias)
    del ckpt, state
    if cfg["grad_checkpointing"]:
        model.set_grad_checkpointing(True)
    return model


def param_groups_lrd(model: nn.Module, weight_decay: float, layer_decay: float) -> list[dict]:
    """Layer wise learning rate decay, as RETFound util/lr_decay.py param_groups_lrd."""
    no_wd = set(getattr(model, "no_weight_decay", lambda: set())())
    num_layers = len(model.blocks) + 1
    scales = [layer_decay ** (num_layers - i) for i in range(num_layers + 1)]
    groups = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 1 or name in no_wd:
            g_decay, this_decay = "no_decay", 0.0
        else:
            g_decay, this_decay = "decay", weight_decay
        if name in ("cls_token", "pos_embed") or name.startswith("patch_embed"):
            layer_id = 0
        elif name.startswith("blocks"):
            layer_id = int(name.split(".")[1]) + 1
        else:
            layer_id = num_layers
        key = f"layer_{layer_id}_{g_decay}"
        if key not in groups:
            groups[key] = {"lr_scale": scales[layer_id], "weight_decay": this_decay, "params": []}
        groups[key]["params"].append(p)
    return list(groups.values())


def adjust_learning_rate(optimizer, epoch: float, cfg: dict, peak_lr: float) -> float:
    """Linear warmup, then half cycle cosine (RETFound util/lr_sched.py)."""
    if epoch < cfg["warmup_epochs"]:
        lr = peak_lr * epoch / cfg["warmup_epochs"]
    else:
        lr = cfg["min_lr"] + (peak_lr - cfg["min_lr"]) * 0.5 * (
            1.0 + math.cos(math.pi * (epoch - cfg["warmup_epochs"]) /
                           (cfg["epochs"] - cfg["warmup_epochs"])))
    for g in optimizer.param_groups:
        g["lr"] = lr * g["lr_scale"]
    return lr


@torch.no_grad()
def predict(model: nn.Module, loader, device) -> tuple[np.ndarray, np.ndarray, list, list]:
    """Returns raw labels (0 = CAD), P(CAD), patient ids and image paths. Runs in fp32."""
    model.eval()
    labels, probas, pids, paths = [], [], [], []
    for x, y, pid, path in loader:
        x = x.to(device, non_blocking=True)
        logits = model(x.float())
        probas.append(torch.softmax(logits.float(), dim=1)[:, 0].cpu().numpy())
        labels.append(y.numpy())
        pids.extend(pid)
        paths.extend(path)
    return np.concatenate(labels), np.concatenate(probas), pids, paths


def train_one_epoch(model, loader, optimizer, criterion, device, cfg, epoch_idx, peak_lr,
                    accum: int) -> tuple[float, float]:
    """One epoch with bf16 autocast and gradient accumulation. Returns (mean loss, last lr)."""
    model.train()
    n_steps = len(loader)
    total, lr = 0.0, 0.0
    optimizer.zero_grad(set_to_none=True)
    for i, (x, y, _, _) in enumerate(loader):
        if i % accum == 0:
            lr = adjust_learning_rate(optimizer, epoch_idx + i / n_steps, cfg, peak_lr)
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        loss = criterion(logits.float(), y)
        (loss / accum).backward()
        if (i + 1) % accum == 0 or (i + 1) == n_steps:
            if cfg["grad_clip"] > 0:
                nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        total += loss.item()
    return total / max(n_steps, 1), lr


def patient_level(y_true_raw, y_proba, pids) -> tuple[np.ndarray, np.ndarray]:
    df = pd.DataFrame({"pid": pids, "y": y_true_raw, "p": y_proba})
    g = df.groupby("pid").agg(y=("y", "first"), p=("p", "mean"))
    return g["y"].values, g["p"].values


def _done(metrics_csv: Path) -> set:
    if not metrics_csv.exists():
        return set()
    df = pd.read_csv(metrics_csv)
    return {(r.method, int(r.fold)) for r in df.itertuples() if pd.notna(r.auroc)}


def _append(path: Path, rows: list[dict]):
    df = pd.DataFrame(rows)
    df.to_csv(path, mode="a" if path.exists() else "w", header=not path.exists(), index=False)


def _environment() -> dict:
    env = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "timm": timm.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
    }
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        env["gpu"] = p.name
        env["gpu_memory_gb"] = round(p.total_memory / 1024 ** 3, 2)
    return env


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_fold(method, fold_idx, sp, df_all, weights, cfg, device, out_dir, epochs_csv) -> dict:
    _seed_everything(RANDOM_SEED + fold_idx)
    sets = {k: df_all[df_all["patient_id"].isin(set(map(str, sp[f"{k}_patients"])))].copy()
            for k in ("train", "val", "test")}
    logger.info("  %s | fold %d | train %d img / %d pt | val %d / %d | test %d / %d", method, fold_idx,
                len(sets["train"]), sets["train"].patient_id.nunique(),
                len(sets["val"]), sets["val"].patient_id.nunique(),
                len(sets["test"]), sets["test"].patient_id.nunique())

    loader_kw = dict(num_workers=cfg["num_workers"], pin_memory=True,
                     persistent_workers=cfg["num_workers"] > 0)
    train_loader = DataLoader(CADDataset(sets["train"], preprocess_method=method),
                              batch_size=cfg["micro_batch"], shuffle=True, **loader_kw)
    val_loader   = DataLoader(CADDataset(sets["val"], preprocess_method=method),
                              batch_size=cfg["eval_batch"], shuffle=False, **loader_kw)
    test_loader  = DataLoader(CADDataset(sets["test"], preprocess_method=method),
                              batch_size=cfg["eval_batch"], shuffle=False, **loader_kw)

    w = compute_class_weight("balanced", classes=np.array([0, 1]), y=sets["train"]["label"].values)
    criterion = nn.CrossEntropyLoss(weight=torch.FloatTensor(w).to(device))
    logger.info("  class_weights: CAD=%.3f Normal=%.3f", w[0], w[1])

    model = build_retfound(weights, cfg).to(device)
    accum = cfg["effective_batch"] // cfg["micro_batch"]
    peak_lr = cfg["blr"] * cfg["effective_batch"] / 256
    optimizer = torch.optim.AdamW(param_groups_lrd(model, cfg["weight_decay"], cfg["layer_decay"]),
                                  lr=peak_lr)
    logger.info("  peak lr %.3e (blr %.0e x %d / 256) | micro batch %d x accumulation %d",
                peak_lr, cfg["blr"], cfg["effective_batch"], cfg["micro_batch"], accum)

    best_auroc, best_epoch, best_state, no_improve = -1.0, 0, None, 0
    t_run = time.time()
    epoch = 0
    for epoch in range(1, cfg["epochs"] + 1):
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        train_loss, lr = train_one_epoch(model, train_loader, optimizer, criterion, device, cfg,
                                         epoch - 1, peak_lr, accum)
        t_train = time.time() - t0
        mem_train = torch.cuda.max_memory_allocated() / 1024 ** 3
        y_val, p_val, _, _ = predict(model, val_loader, device)
        try:
            val_auroc = float(roc_auc_score((y_val == 0).astype(int), p_val))
        except ValueError:
            val_auroc = float("nan")
        t_epoch = time.time() - t0
        improved = val_auroc > best_auroc
        if improved:
            best_auroc, best_epoch, no_improve = val_auroc, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_improve += 1
        _append(epochs_csv, [{
            "method": method, "fold": fold_idx, "epoch": epoch, "train_loss": train_loss,
            "val_auroc": val_auroc, "lr_peak_group": lr, "train_s": round(t_train, 1),
            "epoch_s": round(t_epoch, 1), "peak_mem_alloc_gb": round(mem_train, 2),
            "peak_mem_reserved_gb": round(torch.cuda.max_memory_reserved() / 1024 ** 3, 2),
            "is_best": improved,
        }])
        logger.info("    Epoch %3d/%d | loss=%.4f | val_auroc=%.4f | lr=%.2e | train %.0fs, "
                    "epoch %.0fs | peak %.1f GB%s", epoch, cfg["epochs"], train_loss, val_auroc, lr,
                    t_train, t_epoch, mem_train, " [best]" if improved else "")
        if no_improve >= cfg["patience"] and epoch >= cfg["min_epochs"]:
            logger.info("    Early stopping at epoch %d (no improvement for %d epochs)",
                        epoch, no_improve)
            break

    model.load_state_dict(best_state)
    logger.info("    Loaded best weights (epoch %d, val_auroc=%.4f)", best_epoch, best_auroc)
    y_raw, p_cad, pids, paths = predict(model, test_loader, device)
    pred_dir = out_dir / "predictions"
    pred_dir.mkdir(exist_ok=True)
    pd.DataFrame({"patient_id": pids, "image_path": paths, "label": y_raw, "p_cad": p_cad}).to_csv(
        pred_dir / f"{method}_fold{fold_idx}.csv", index=False)
    # Validation and test predictions of the best-epoch model, for threshold selection
    y_v, p_v, pids_v, paths_v = predict(model, val_loader, device)
    for split, (yy, pp_, ii, ff) in (("val", (y_v, p_v, pids_v, paths_v)), ("test", (y_raw, p_cad, pids, paths))):
        pd.DataFrame({"patient_id": ii, "filename": [Path(f).name for f in ff], "y_true_cad": (np.asarray(yy) == 0).astype(int),
                      "p_cad": pp_}).to_csv(pred_dir / f"retfound_{method}_f{fold_idx}_{split}.csv", index=False)

    img = compute_classification_metrics((y_raw == 0).astype(int), p_cad, cfg["threshold"])
    yp, pp = patient_level(y_raw, p_cad, pids)
    pat = compute_classification_metrics((yp == 0).astype(int), pp, cfg["threshold"])
    record = {"method": method, "model": "retfound_vit_l", "fold": fold_idx,
              "best_val_auroc": best_auroc, "best_epoch": best_epoch, "epochs_run": epoch,
              "elapsed_s": round(time.time() - t_run, 1),
              "n_test_images": len(y_raw), "n_test_patients": len(yp),
              **img, **{f"patient_{k}": v for k, v in pat.items()}}
    logger.info("  TEST image level: auroc=%.4f auprc=%.4f sens=%.4f spec=%.4f f1=%.4f | "
                "patient level auroc=%.4f", img["auroc"], img["auprc"], img["sensitivity"],
                img["specificity"], img["f1"], pat["auroc"])
    del model, optimizer, best_state, train_loader, val_loader, test_loader
    gc.collect()
    torch.cuda.empty_cache()
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=os.environ.get("RETFOUND_WEIGHTS"),
                        help="path to RETFound_mae_natureCFP.pth (or set RETFOUND_WEIGHTS)")
    parser.add_argument("--methods", nargs="+", default=METHODS_DEF)
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=None, help="override the maximum epochs")
    parser.add_argument("--micro-batch", type=int, default=None)
    parser.add_argument("--min-epochs", type=int, default=None,
                        help="no early stop before this epoch (default: warmup epochs)")
    parser.add_argument("--smoke", action="store_true",
                        help="raw, fold 0, 2 epochs, written to results_smoke/")
    parser.add_argument("--resume", action="store_true", help="skip (method, fold) already done")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if args.weights is None or not Path(args.weights).is_file():
        sys.exit("RETFound weights not found: pass --weights or set RETFOUND_WEIGHTS")
    cfg = dict(CFG)
    if args.smoke:
        args.methods, args.folds, args.epochs = ["raw"], [0], 2
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if args.micro_batch is not None:
        cfg["micro_batch"] = args.micro_batch
    cfg["min_epochs"] = args.min_epochs if args.min_epochs is not None else cfg["warmup_epochs"]
    if cfg["effective_batch"] % cfg["micro_batch"]:
        sys.exit("effective batch must be a multiple of the micro batch")
    out_dir = args.out or RESULTS_DIR.with_name("retfound_smoke" if args.smoke else "retfound")
    out_dir.mkdir(parents=True, exist_ok=True)
    _setup_logging(out_dir)

    if not torch.cuda.is_available():
        sys.exit("A CUDA GPU is required.")
    device = torch.device("cuda")
    metrics_csv, epochs_csv = out_dir / "retfound_metrics.csv", out_dir / "retfound_epochs.csv"

    logger.info("=" * 70)
    logger.info("RETFound fine tuning | methods %s | folds %s | max epochs %d%s", args.methods,
                args.folds, cfg["epochs"], " | SMOKE TEST" if args.smoke else "")
    weights_info = _file_info(Path(args.weights))
    logger.info("Weights: %s | %d bytes | sha256 %s", weights_info["file"],
                weights_info["size_bytes"], weights_info["sha256"])

    df_all = scan_dataset()
    splits = get_patient_splits(df_all)
    done = _done(metrics_csv) if args.resume else set()
    t_all = time.time()
    records = []
    for method in tqdm(args.methods, desc="methods"):
        for fold_idx in tqdm(args.folds, desc=method, leave=False):
            if (method, fold_idx) in done:
                logger.info("  %s fold %d already done, skipped", method, fold_idx)
                continue
            rec = run_fold(method, fold_idx, splits[fold_idx], df_all, Path(args.weights), cfg,
                           device, out_dir, epochs_csv)
            _append(metrics_csv, [rec])
            records.append(rec)

    run_config = {
        "script": "scripts/revision/retfound/finetune_retfound.py",
        "smoke_test": args.smoke,
        "methods": args.methods,
        "folds": args.folds,
        "settings": cfg,
        "peak_lr": cfg["blr"] * cfg["effective_batch"] / 256,
        "accumulation_steps": cfg["effective_batch"] // cfg["micro_batch"],
        "split": {"function": "src.data_loader.get_patient_splits", "seed": RANDOM_SEED,
                  "n_images": len(df_all), "n_patients": int(df_all.patient_id.nunique()),
                  "folds": [{"fold": s["fold"], "train_patients": len(s["train_patients"]),
                             "val_patients": len(s["val_patients"]),
                             "test_patients": len(s["test_patients"])} for s in splits]},
        "weights": weights_info,
        "environment": _environment(),
        "runs_completed_this_call": len(records),
        "wall_time_s_this_call": round(time.time() - t_all, 1),
        "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t_all)),
    }
    cfg_path = out_dir / "run_config.json"
    if cfg_path.exists() and args.resume:
        previous = json.loads(cfg_path.read_text(encoding="utf-8"))
        run_config["previous_calls"] = previous.get("previous_calls", []) + [
            {k: previous[k] for k in ("started", "wall_time_s_this_call", "runs_completed_this_call")
             if k in previous}]
    cfg_path.write_text(json.dumps(run_config, indent=2, default=str), encoding="utf-8")
    logger.info("Done: %d runs in %.1f min. Config: %s", len(records), (time.time() - t_all) / 60,
                cfg_path.name)


if __name__ == "__main__":
    main()
