"""
Augmentation settings of Phase 2: one place for every value.

These are the settings that albumentations 2.0.8 actually applied in the published
run. The published code passed two sets of argument names that albumentations 2.x
does not accept and ignores without error:

  Gaussian noise   coded var_limit=(10, 50). Ignored. The library default
                   std_range=(0.2, 0.44) of the maximum value (255) was used,
                   per channel, so the noise SD was 51 to 112 grey levels before
                   clipping (measured 50 to 87 after clipping to 0 to 255).
  Cutout           coded max_holes=8, max_height=32, max_width=32, min_holes=1,
                   fill_value=0. Ignored. The defaults were used: 1 to 2 holes,
                   each side 10% to 20% of the image side (22 to 45 px at 224 px),
                   fill 0.

The values below reproduce the published behaviour exactly. They are written with
the argument names of albumentations 2.0.8, so nothing is ignored any more.
src/augmentations.py builds the transforms from this file, and
src/models/trainer.py reads the Mixup and CutMix alphas from it.

Every transform runs on the 224 x 224 RGB uint8 image before ImageNet
normalisation (CADDataset). Mixup and CutMix run on the normalised batch tensor
and mix each image with a random other image of the same batch.
"""

AUGMENTATION_PARAMS = {
    "flip": {
        "HorizontalFlip": {"p": 0.5},
        "VerticalFlip": {"p": 0.5},
    },
    "rotation": {
        "Rotate": {"limit": 30, "p": 0.8},
    },
    "resized_crop": {
        "RandomResizedCrop": {"size": (224, 224), "scale": (0.8, 1.0),
                              "ratio": (0.75, 1.3333333333333333), "p": 0.8},
    },
    "elastic": {
        "ElasticTransform": {"alpha": 120, "sigma": 6.0, "p": 0.5},
    },
    "color_jitter": {
        "ColorJitter": {"brightness": 0.2, "contrast": 0.2, "saturation": 0.2,
                        "hue": 0.1, "p": 0.8},
    },
    "gaussian_noise": {
        # Effective setting (see above). The published code wrote var_limit=(10, 50).
        "GaussNoise": {"std_range": (0.2, 0.44), "mean_range": (0.0, 0.0),
                       "per_channel": True, "p": 0.5},
    },
    "brightness_contrast": {
        "RandomBrightnessContrast": {"brightness_limit": 0.2, "contrast_limit": 0.2, "p": 0.8},
    },
    "cutout": {
        # Effective setting (see above). The published code wrote max_holes=8,
        # max_height=32, max_width=32, min_holes=1, fill_value=0.
        "CoarseDropout": {"num_holes_range": (1, 2), "hole_height_range": (0.1, 0.2),
                          "hole_width_range": (0.1, 0.2), "fill": 0, "p": 0.5},
    },
    # Batch level, in src/models/trainer.py. lambda ~ Beta(alpha, alpha).
    "mixup": {"alpha": 0.4},
    "cutmix": {"alpha": 1.0},
}
