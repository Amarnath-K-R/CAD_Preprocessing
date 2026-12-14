import timm
import torch.nn as nn

_TIMM_NAMES = {
    "vgg16":           "vgg16",
    "resnet50":        "resnet50",
    "efficientnet_b3": "efficientnet_b3",
    "vit_b16":         "vit_base_patch16_224",
}


def build_model(name: str, num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    """
    Returns a timm model with the classifier head replaced for num_classes outputs.
    All four architectures accept 224x224 ImageNet-normalised RGB input.
    """
    timm_name = _TIMM_NAMES.get(name)
    if timm_name is None:
        raise ValueError(f"Unknown model: {name}. Choose from {list(_TIMM_NAMES)}")
    return timm.create_model(timm_name, pretrained=pretrained, num_classes=num_classes)
