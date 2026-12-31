from pathlib import Path
from PIL import Image
import torch

from nexera_2d.config.settings import get_project_root
from nexera_2d.preprocessing.transforms import get_mri_transform
from .classification import (
    build_efficientnet_b0,
    build_convnext_tiny,
)
from .segmentation import (
    build_unet_resnet34,
    build_unetplusplus_resnet34,
)
from .trustseg import build_trustseg_xai


def test_classification_models_forward():
    x = torch.randn(2, 3, 256, 256)

    model_effnet = build_efficientnet_b0()
    y_effnet = model_effnet(x)
    assert y_effnet.shape == (2, 4)

    model_convnext = build_convnext_tiny()
    y_convnext = model_convnext(x)
    assert y_convnext.shape == (2, 4)


def test_segmentation_models_forward():
    x = torch.randn(2, 3, 256, 256)

    model_unet = build_unet_resnet34()
    y_unet = model_unet(x)
    assert y_unet.shape == (2, 1, 256, 256)

    model_unetpp = build_unetplusplus_resnet34()
    y_unetpp = model_unetpp(x)
    assert y_unetpp.shape == (2, 1, 256, 256)


def test_trustseg_xai_forward():
    x = torch.randn(2, 3, 256, 256)

    model_trustseg = build_trustseg_xai()
    y = model_trustseg(x)

    assert "seg_logits" in y
    assert "cls_logits" in y
    assert y["seg_logits"].shape == (2, 1, 256, 256)
    assert y["cls_logits"].shape == (2, 4)


def test_trustseg_xai_real_data_forward():
    project_root = get_project_root()
    image_dir = project_root / "data" / "segmentation_task" / "train" / "images"
    mask_dir = project_root / "data" / "segmentation_task" / "train" / "masks"

    if not image_dir.exists() or not mask_dir.exists():
        return

    image_paths = list(image_dir.glob("*.png")) + list(image_dir.glob("*.jpg"))
    if not image_paths:
        return

    sample_img_path = image_paths[0]
    sample_mask_path = next(mask_dir.glob(sample_img_path.stem + "*"), None)
    assert sample_mask_path is not None, f"No matching mask for {sample_img_path}"

    image = Image.open(sample_img_path)
    mask = Image.open(sample_mask_path)

    transform = get_mri_transform(training=False)
    x, y = transform(image, mask)
    x = x.unsqueeze(0)

    model = build_trustseg_xai()
    model.eval()

    with torch.no_grad():
        outputs = model(x)

    assert isinstance(outputs, dict), f"Expected dict return, got {type(outputs)}"
    assert "seg_logits" in outputs
    assert "cls_logits" in outputs
    assert "guidance" in outputs

    seg_logits = outputs["seg_logits"]
    cls_logits = outputs["cls_logits"]
    guidance = outputs["guidance"]

    assert seg_logits.shape == (1, 1, 256, 256), f"Unexpected seg_logits shape: {seg_logits.shape}"
    assert cls_logits.shape == (1, 4), f"Unexpected cls_logits shape: {cls_logits.shape}"
    assert guidance.shape == (1, 1, 256, 256), f"Unexpected guidance shape: {guidance.shape}"

    assert torch.isfinite(seg_logits).all(), "seg_logits has non-finite values"
    assert torch.isfinite(cls_logits).all(), "cls_logits has non-finite values"
    assert torch.isfinite(guidance).all(), "guidance has non-finite values"


def main():
    test_classification_models_forward()
    test_segmentation_models_forward()
    test_trustseg_xai_forward()
    test_trustseg_xai_real_data_forward()
    print("\nALL MODEL TESTS PASSED")


if __name__ == "__main__":
    main()