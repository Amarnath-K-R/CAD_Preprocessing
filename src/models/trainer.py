import logging
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from src.augmentation_config import AUGMENTATION_PARAMS

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Mixup / CutMix helpers (used in Phase 2)
# ---------------------------------------------------------------------------

def _mixup(x: torch.Tensor, y: torch.Tensor, alpha: float = AUGMENTATION_PARAMS["mixup"]["alpha"]):
    lam = float(np.random.beta(alpha, alpha))
    idx = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1 - lam) * x[idx], y, y[idx], lam


def _cutmix(x: torch.Tensor, y: torch.Tensor, alpha: float = AUGMENTATION_PARAMS["cutmix"]["alpha"]):
    lam = float(np.random.beta(alpha, alpha))
    n, c, h, w = x.shape
    idx = torch.randperm(n, device=x.device)
    cut_rat = np.sqrt(1.0 - lam)
    cut_w = int(w * cut_rat)
    cut_h = int(h * cut_rat)
    cx = np.random.randint(w)
    cy = np.random.randint(h)
    x1 = np.clip(cx - cut_w // 2, 0, w)
    x2 = np.clip(cx + cut_w // 2, 0, w)
    y1 = np.clip(cy - cut_h // 2, 0, h)
    y2 = np.clip(cy + cut_h // 2, 0, h)
    x_mix = x.clone()
    x_mix[:, :, y1:y2, x1:x2] = x[idx, :, y1:y2, x1:x2]
    lam_actual = 1.0 - (x2 - x1) * (y2 - y1) / (w * h)
    return x_mix, y, y[idx], lam_actual


# ---------------------------------------------------------------------------
# DLTrainer
# ---------------------------------------------------------------------------

class DLTrainer:
    """
    Full training loop: AMP, cosine LR, early stopping, checkpoint saving.
    Model outputs 2 logits (CrossEntropyLoss); predict() returns P(class-0 = CAD).
    """

    def __init__(
        self,
        model: nn.Module,
        device,
        class_weights: torch.Tensor = None,
        lr: float = 1e-4,
        weight_decay: float = 1e-4,
        epochs: int = 50,
        patience: int = 7,
        grad_clip: float = 1.0,
        mixed_precision: bool = True,
    ):
        self.model          = model.to(device)
        self.device         = device
        self.epochs         = epochs
        self.patience       = patience
        self.grad_clip      = grad_clip
        self.amp_enabled    = mixed_precision and str(device) != "cpu"

        weight = class_weights.to(device) if class_weights is not None else None
        self.criterion = nn.CrossEntropyLoss(weight=weight)

        self.optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=epochs
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_enabled)

        self.best_val_auroc = 0.0
        self.best_epoch     = 0

    # ------------------------------------------------------------------
    def _train_epoch(self, loader, use_mixup: bool, use_cutmix: bool) -> float:
        self.model.train()
        total_loss = 0.0

        for x, y, _, _ in loader:
            x = x.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)

            if use_mixup:
                x, ya, yb, lam = _mixup(x, y)
            elif use_cutmix:
                x, ya, yb, lam = _cutmix(x, y)

            self.optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=self.amp_enabled):
                logits = self.model(x)
                if use_mixup or use_cutmix:
                    loss = lam * self.criterion(logits, ya) + (1 - lam) * self.criterion(logits, yb)
                else:
                    loss = self.criterion(logits, y)

            self.scaler.scale(loss).backward()
            if self.grad_clip > 0:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += loss.item()

        return total_loss / max(len(loader), 1)

    # ------------------------------------------------------------------
    def predict(self, loader) -> tuple[np.ndarray, np.ndarray]:
        """
        Returns (y_true_raw, y_proba_cad).
        y_true_raw : raw dataset labels (0=CAD, 1=Normal)
        y_proba_cad: P(CAD) = softmax(logits)[:, 0]
        """
        self.model.eval()
        labels, probas = [], []

        with torch.no_grad():
            for x, y, _, _ in loader:
                x = x.to(self.device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=False):  # fp32 inference avoids NaN from fp16 overflow
                    logits = self.model(x)
                p = torch.softmax(logits, dim=1)[:, 0].cpu().numpy()
                probas.append(p)
                labels.append(y.numpy())

        return np.concatenate(labels), np.concatenate(probas)

    # ------------------------------------------------------------------
    def fit(
        self,
        train_loader,
        val_loader,
        checkpoint_path: str = None,
        use_mixup: bool = False,
        use_cutmix: bool = False,
    ) -> dict:
        """
        Trains until early stopping or max epochs.
        Loads best weights before returning.
        Returns dict: {best_val_auroc, best_epoch}
        """
        best_state   = None
        no_improve   = 0

        for epoch in range(1, self.epochs + 1):
            t0         = time.time()
            train_loss = self._train_epoch(train_loader, use_mixup, use_cutmix)
            val_true, val_proba = self.predict(val_loader)
            self.scheduler.step()

            try:
                val_auroc = float(roc_auc_score((val_true == 0).astype(int), val_proba))
            except Exception:
                val_auroc = 0.0

            improved = val_auroc > self.best_val_auroc
            if improved:
                self.best_val_auroc = val_auroc
                self.best_epoch     = epoch
                best_state          = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                if checkpoint_path is not None:
                    torch.save(
                        {"model_state": best_state, "epoch": epoch, "val_auroc": val_auroc},
                        checkpoint_path,
                    )
                no_improve = 0
            else:
                no_improve += 1

            lr_now = self.optimizer.param_groups[0]["lr"]
            logger.info(
                "    Epoch %3d/%d | loss=%.4f | val_auroc=%.4f | lr=%.2e | %.1fs%s",
                epoch, self.epochs, train_loss, val_auroc, lr_now,
                time.time() - t0,
                " [best]" if improved else "",
            )

            if no_improve >= self.patience:
                logger.info("    Early stopping at epoch %d (no improvement for %d epochs)",
                            epoch, self.patience)
                break

        if best_state is not None:
            self.model.load_state_dict(best_state)
            logger.info("    Loaded best weights (epoch %d, val_auroc=%.4f)",
                        self.best_epoch, self.best_val_auroc)

        return {"best_val_auroc": self.best_val_auroc, "best_epoch": self.best_epoch}

    # ------------------------------------------------------------------
    def save(self, path: str):
        torch.save(
            {"model_state": self.model.state_dict(),
             "epoch": self.best_epoch,
             "val_auroc": self.best_val_auroc},
            path,
        )

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state"])
