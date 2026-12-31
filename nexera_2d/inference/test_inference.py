"""
NEXERA Brain MRI Diagnostic Assistant (2D)
Inference Engine Verification Tests
Tests all 5 models, probability distributions, thresholding, and output structures.
"""

import sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image

# Ensure nexera_2d package is accessible
current_dir = Path(__file__).resolve().parent
package_root = current_dir.parent.parent
if str(package_root) not in sys.path:
    sys.path.insert(0, str(package_root))

from nexera_2d.config.settings import (
    CLASS_TO_IDX,
    IDX_TO_CLASS,
    IMAGE_SIZE,
    NUM_CLASSES,
)
from nexera_2d.inference.predict import (
    SEGMENTATION_THRESHOLD,
    BrainMRIInferenceEngine,
    build_model,
    preprocess_image,
)


def test_preprocessing():
    print("Testing Preprocessing...")
    # 1. Dummy PIL Image
    pil_img = Image.new("RGB", (300, 300), color=(128, 128, 128))
    tensor = preprocess_image(pil_img)
    assert tensor.shape == (1, 3, IMAGE_SIZE, IMAGE_SIZE), f"Bad tensor shape: {tensor.shape}"

    # 2. Dummy 2D numpy / PIL grayscale
    gray_img = Image.new("L", (180, 180), color=64)
    tensor_gray = preprocess_image(gray_img)
    assert tensor_gray.shape == (1, 3, IMAGE_SIZE, IMAGE_SIZE), f"Bad gray tensor shape: {tensor_gray.shape}"

    # 3. Direct Tensor
    dummy_t = torch.randn(3, 512, 512)
    tensor_t = preprocess_image(dummy_t)
    assert tensor_t.shape == (1, 3, IMAGE_SIZE, IMAGE_SIZE)
    print("  [PASSED] Preprocessing verified.")


def test_trustseg_inference():
    print("Testing TrustSeg-XAI Multi-task Inference...")
    engine = BrainMRIInferenceEngine(model="trustseg_xai")
    dummy_input = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)

    result = engine.predict(dummy_input)

    assert result["task"] == "multitask"
    assert "pred_idx" in result
    assert 0 <= result["pred_idx"] < NUM_CLASSES
    assert result["pred_class"] in CLASS_TO_IDX
    assert 0.0 <= result["confidence"] <= 1.0

    # Probabilities sum to 1
    prob_sum = sum(result["probabilities"].values())
    assert abs(prob_sum - 1.0) < 1e-4, f"Probabilities do not sum to 1: {prob_sum}"

    # Segmentation
    assert result["pred_mask"].shape == (IMAGE_SIZE, IMAGE_SIZE)
    assert result["seg_prob"].shape == (IMAGE_SIZE, IMAGE_SIZE)
    assert result["threshold"] == SEGMENTATION_THRESHOLD
    assert result["threshold"] == 0.50
    assert result["pred_mask"].dtype == torch.uint8
    assert isinstance(result["tumor_area_pixels"], int)
    print("  [PASSED] TrustSeg-XAI inference verified.")


def test_classification_baselines():
    print("Testing Classification Baselines (EfficientNet-B0 & ConvNeXt-Tiny)...")
    for model_name in ["efficientnet_b0", "convnext_tiny"]:
        engine = BrainMRIInferenceEngine(model=model_name)
        dummy_input = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)
        result = engine.predict(dummy_input)

        assert result["task"] == "classification"
        assert result["pred_idx"] in range(NUM_CLASSES)
        assert result["pred_class"] == IDX_TO_CLASS[result["pred_idx"]]
        assert 0.0 <= result["confidence"] <= 1.0
        prob_sum = sum(result["probabilities"].values())
        assert abs(prob_sum - 1.0) < 1e-4
        print(f"  [PASSED] {model_name} inference verified.")


def test_segmentation_baselines():
    print("Testing Segmentation Baselines (U-Net & U-Net++ ResNet34)...")
    for model_name in ["unet_resnet34", "unetplusplus_resnet34"]:
        engine = BrainMRIInferenceEngine(model=model_name)
        dummy_input = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)
        result = engine.predict(dummy_input)

        assert result["task"] == "segmentation"
        assert result["pred_mask"].shape == (IMAGE_SIZE, IMAGE_SIZE)
        assert result["seg_prob"].shape == (IMAGE_SIZE, IMAGE_SIZE)
        assert result["threshold"] == 0.50
        assert isinstance(result["tumor_area_pixels"], int)
        print(f"  [PASSED] {model_name} inference verified.")


def test_batch_inference():
    print("Testing Batch Inference...")
    engine = BrainMRIInferenceEngine(model="trustseg_xai")
    batch_input = torch.randn(3, 3, IMAGE_SIZE, IMAGE_SIZE)
    batch_result = engine.predict_batch(batch_input)

    assert "batch" in batch_result
    assert len(batch_result["batch"]) == 3
    for res in batch_result["batch"]:
        assert res["task"] == "multitask"
        assert res["pred_mask"].shape == (IMAGE_SIZE, IMAGE_SIZE)
        prob_sum = sum(res["probabilities"].values())
        assert abs(prob_sum - 1.0) < 1e-4
    print("  [PASSED] Batch inference verified.")


def test_checkpoint_non_invention():
    print("Testing Checkpoint Safety Protocol...")
    try:
        build_model("trustseg_xai", checkpoint_path="non_existent_weights.pth")
        assert False, "Should have raised FileNotFoundError"
    except FileNotFoundError:
        print("  [PASSED] Correctly rejects non-existent checkpoint path without inventing weights.")


def run_all_tests():
    print("=" * 80)
    print("NEXERA 2D INFERENCE ENGINE VERIFICATION")
    print("=" * 80)
    test_preprocessing()
    test_trustseg_inference()
    test_classification_baselines()
    test_segmentation_baselines()
    test_batch_inference()
    test_checkpoint_non_invention()
    print("=" * 80)
    print("ALL INFERENCE TESTS PASSED SUCCESSFULLY!")
    print("=" * 80)


if __name__ == "__main__":
    run_all_tests()
