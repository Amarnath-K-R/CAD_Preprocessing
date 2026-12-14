"""
Augmentation registry for Phase 2.
All transforms are albumentations Compose objects compatible with CADDataset
(which calls transform(image=img)["image"]).

Mixup and CutMix are batch-level — handled inside DLTrainer, not here.
"""

import albumentations as A
from albumentations.pytorch import ToTensorV2


def _base() -> list:
    """Minimal always-on transforms (resize is handled in CADDataset)."""
    return []


def get_augmentation(name: str) -> A.Compose | None:
    """
    Returns an albumentations Compose for the given augmentation strategy.
    Returns None for 'none' (no augmentation baseline).
    """
    if name == "none":
        return None

    if name == "flip":
        return A.Compose([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
        ])

    if name == "rotation":
        return A.Compose([
            A.Rotate(limit=30, p=0.8),
        ])

    if name == "resized_crop":
        return A.Compose([
            A.RandomResizedCrop(size=(224, 224), scale=(0.8, 1.0), p=0.8),
        ])

    if name == "elastic":
        return A.Compose([
            A.ElasticTransform(alpha=120, sigma=120 * 0.05, p=0.5),
        ])

    if name == "color_jitter":
        return A.Compose([
            A.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.8
            ),
        ])

    if name == "gaussian_noise":
        return A.Compose([
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.5),
        ])

    if name == "brightness_contrast":
        return A.Compose([
            A.RandomBrightnessContrast(
                brightness_limit=0.2, contrast_limit=0.2, p=0.8
            ),
        ])

    if name == "cutout":
        return A.Compose([
            A.CoarseDropout(
                max_holes=8, max_height=32, max_width=32,
                min_holes=1, fill_value=0, p=0.5,
            ),
        ])

    # mixup and cutmix are batch-level — handled in DLTrainer, not here
    if name in ("mixup", "cutmix"):
        return None

    raise ValueError(
        f"Unknown augmentation: '{name}'. "
        f"Choose from: none, flip, rotation, resized_crop, elastic, "
        f"color_jitter, gaussian_noise, brightness_contrast, cutout, mixup, cutmix"
    )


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
