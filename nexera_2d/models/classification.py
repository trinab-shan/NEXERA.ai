import timm

from .model_config import NUM_CLASSES


def build_efficientnet_b0():
    model = timm.create_model(
        "efficientnet_b0",
        pretrained=True,
        num_classes=NUM_CLASSES,
        in_chans=3,
    )
    return model


def build_convnext_tiny():
    model = timm.create_model(
        "convnext_tiny",
        pretrained=True,
        num_classes=NUM_CLASSES,
        in_chans=3,
    )
    return model