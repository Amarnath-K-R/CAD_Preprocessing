"""
Augmentation registry for Phase 2.
All transforms are albumentations Compose objects compatible with CADDataset
(which calls transform(image=img)["image"]).

Every setting comes from src/augmentation_config.py (AUGMENTATION_PARAMS). Those are
the settings that albumentations 2.0.8 applied in the published run. For the same
seed this module gives pixel-identical output to the published code (checked on 200
seeded draws per strategy; see RELEASE_CHECK.md).

Mixup and CutMix are batch-level: handled inside DLTrainer, not here.
"""

import albumentations as A

from src.augmentation_config import AUGMENTATION_PARAMS

AUGMENTATIONS = ["none", "flip", "rotation", "resized_crop", "elastic", "color_jitter",
                 "gaussian_noise", "brightness_contrast", "cutout", "mixup", "cutmix"]


def get_augmentation(name: str) -> A.Compose | None:
    """
    Returns an albumentations Compose for the given augmentation strategy.
    Returns None for 'none' (no augmentation baseline) and for the batch-level
    strategies 'mixup' and 'cutmix'.
    """
    if name not in AUGMENTATIONS:
        raise ValueError(f"Unknown augmentation: '{name}'. Choose from: {', '.join(AUGMENTATIONS)}")
    if name in ("none", "mixup", "cutmix"):
        return None
    steps = [getattr(A, cls)(**kwargs) for cls, kwargs in AUGMENTATION_PARAMS[name].items()]
    return A.Compose(steps)


def get_augmentation_kwargs(name: str) -> dict:
    """
    Returns kwargs to pass to DLTrainer.fit() for batch-level augmentations.
    For all others returns empty dict.
    """
    if name == "mixup":
        return {"use_mixup": True,  "use_cutmix": False}
    if name == "cutmix":
        return {"use_mixup": False, "use_cutmix": True}
    return {"use_mixup": False, "use_cutmix": False}
