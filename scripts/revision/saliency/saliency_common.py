"""
Saliency helpers of the revision, copied from the Phase 4 scripts (not imported: importing those scripts would
truncate their log files). Logic unchanged:
  scripts/phase4_explainability/01_gradcam.py   GradCAM, _get_target_layer, sample selection
  scripts/phase4_explainability/02_attention_maps.py   _extract_vit_attention
  scripts/phase4_explainability/03_consistency_scores.py   _iou (threshold 0.80), _pearson
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr

BINARIZE_THRESHOLD = 0.80
N_SAMPLES = 4


def phase4_samples(df_all, splits, fold=0, n_samples=N_SAMPLES):
    sp = splits[fold]
    test_pids = set(map(str, sp["test_patients"]))
    df_test = df_all[df_all["patient_id"].isin(test_pids)].copy()
    cad = df_test[df_test["label"] == 0].head(n_samples // 2)
    norm = df_test[df_test["label"] == 1].head(n_samples // 2)
    return pd.concat([cad, norm]).reset_index(drop=True)


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.gradients = None
        self.activations = None
        self._hooks = [target_layer.register_forward_hook(self._save_activation),
                       target_layer.register_full_backward_hook(self._save_gradient)]

    def _save_activation(self, module, input, output):
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def __call__(self, x, class_idx=0):
        self.model.eval()
        logits = self.model(x)
        self.model.zero_grad()
        logits[0, class_idx].backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam).squeeze().cpu().numpy()
        if cam.ndim == 0:
            return np.zeros((7, 7), dtype=np.float32)
        cam = cv2.resize(cam, (224, 224))
        cam = cam - cam.min()
        denom = cam.max()
        if denom > 0:
            cam /= denom
        return cam.astype(np.float32)

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()


def target_layer(model, name):
    if name == "resnet50":
        return model.layer4[-1]
    if name == "efficientnet_b3":
        return model.conv_head
    raise ValueError(name)


def vit_attention(model, x):
    attentions = []

    def _hook(module, input, output):
        if input and input[0] is not None:
            attentions.append(input[0].detach())

    last_block = model.blocks[-1]
    orig = last_block.attn.fused_attn
    last_block.attn.fused_attn = False
    h = last_block.attn.attn_drop.register_forward_hook(_hook)
    with torch.no_grad():
        model(x)
    h.remove()
    last_block.attn.fused_attn = orig
    if not attentions:
        return np.zeros((14, 14), dtype=np.float32)
    attn = attentions[0][0].mean(dim=0)
    cls_attn = attn[0, 1:]
    n = int(cls_attn.shape[0] ** 0.5)
    m = cls_attn.reshape(n, n).cpu().numpy()
    m -= m.min()
    d = m.max()
    if d > 0:
        m /= d
    return m.astype(np.float32)


def iou(a, b, thresh=BINARIZE_THRESHOLD):
    ba, bb = a >= thresh, b >= thresh
    inter, union = np.logical_and(ba, bb).sum(), np.logical_or(ba, bb).sum()
    return float(inter) / float(union) if union > 0 else 0.0


def pearson(a, b):
    a, b = a.ravel(), b.ravel()
    if np.std(a) < 1e-8 or np.std(b) < 1e-8:
        return float("nan")
    return float(pearsonr(a, b)[0])


def maps_for_checkpoint(ckpt_path, model_name, df_sample, img_subdir, device="cuda"):
    """Maps for the Phase 4 sample images from one checkpoint (as Phase 4 scripts 01 and 02)."""
    from src.data_loader import CADDataset
    from src.models.dl_models import build_model
    model = build_model(model_name, pretrained=False)
    state = torch.load(str(ckpt_path), map_location=device, weights_only=True)
    model.load_state_dict(state["model_state"])
    model = model.to(device).eval()
    ds = CADDataset(df_sample, preprocess_method=img_subdir)
    out = []
    if model_name == "vit_b16":
        for i in range(len(df_sample)):
            x = ds[i][0].unsqueeze(0).to(device)
            out.append(vit_attention(model, x))
    else:
        gc = GradCAM(model, target_layer(model, model_name))
        for i in range(len(df_sample)):
            x = ds[i][0].unsqueeze(0).to(device)
            out.append(gc(x, class_idx=0))
        gc.remove_hooks()
    del model
    torch.cuda.empty_cache()
    return out
