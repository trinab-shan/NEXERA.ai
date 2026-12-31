"""
NEXERA Brain MRI Diagnostic Assistant (2D)
Grad-CAM++ Verification Test Suite
Tests hook registration, multi-order gradient weighting, CAM normalization,
metric calculation, error handling, and resource cleanup.
"""

import sys
from pathlib import Path
import numpy as np
import torch

# Ensure nexera_2d package is accessible
current_dir = Path(__file__).resolve().parent
package_root = current_dir.parent.parent
if str(package_root) not in sys.path:
    sys.path.insert(0, str(package_root))

from nexera_2d.models.trustseg import build_trustseg_xai
from nexera_2d.explainability.gradcam import (
    TrustSegGradCAMPlusPlus,
    calculate_gradcam_localization_metrics,
)


def test_gradcam_generation():
    print("Testing TrustSegGradCAMPlusPlus CAM Generation...")
    model = build_trustseg_xai()
    model.eval()

    dummy_image = torch.randn(1, 3, 256, 256)

    with TrustSegGradCAMPlusPlus(model) as explainer:
        for target_class in range(4):
            result = explainer.generate(dummy_image, target_class=target_class)

            assert "cam" in result
            assert "probabilities" in result
            assert "forward_prediction" in result
            assert "target_score" in result

            cam = result["cam"]
            probs = result["probabilities"]

            # Spatial dimension check
            assert cam.shape == (256, 256), f"Expected (256, 256), got {cam.shape}"
            assert cam.dtype == np.float32

            # Range normalization check [0, 1]
            assert 0.0 <= cam.min(), f"CAM min {cam.min()} < 0.0"
            assert cam.max() <= 1.0 + 1e-6, f"CAM max {cam.max()} > 1.0"

            # Probability distribution check
            assert abs(probs.sum() - 1.0) < 1e-4, f"Probabilities do not sum to 1: {probs.sum()}"
            assert 0 <= result["forward_prediction"] < 4
            assert isinstance(result["target_score"], float)

    print("  [PASSED] CAM generation and normalization verified across all 4 classes.")


def test_localization_metrics():
    print("Testing Grad-CAM++ Localization Metrics...")
    # 1. Perfect overlap
    mask = np.zeros((256, 256), dtype=np.uint8)
    mask[50:150, 50:150] = 1

    cam_perfect = np.zeros((256, 256), dtype=np.float32)
    cam_perfect[50:150, 50:150] = 1.0

    metrics_perfect = calculate_gradcam_localization_metrics(cam_perfect, mask, threshold=0.5)
    assert abs(metrics_perfect["xai_dice"] - 1.0) < 1e-6
    assert abs(metrics_perfect["xai_iou"] - 1.0) < 1e-6
    assert metrics_perfect["pointing_game"] == 1.0
    assert abs(metrics_perfect["tumor_saliency_fraction"] - 1.0) < 1e-6
    assert not metrics_perfect["degenerate_cam"]

    # 2. Complete disjoint
    cam_disjoint = np.zeros((256, 256), dtype=np.float32)
    cam_disjoint[180:240, 180:240] = 1.0

    metrics_disjoint = calculate_gradcam_localization_metrics(cam_disjoint, mask, threshold=0.5)
    assert metrics_disjoint["xai_dice"] == 0.0
    assert metrics_disjoint["xai_iou"] == 0.0
    assert metrics_disjoint["pointing_game"] == 0.0
    assert metrics_disjoint["tumor_saliency_fraction"] == 0.0
    assert not metrics_disjoint["degenerate_cam"]

    # 3. Degenerate (all zeros)
    cam_zero = np.zeros((256, 256), dtype=np.float32)
    metrics_zero = calculate_gradcam_localization_metrics(cam_zero, mask, threshold=0.5)
    assert metrics_zero["degenerate_cam"] is True
    assert metrics_zero["pointing_game"] == 0.0

    print("  [PASSED] Localization metrics mathematically verified.")


def test_error_handling():
    print("Testing Error Handling and Validation...")
    model = build_trustseg_xai()
    explainer = TrustSegGradCAMPlusPlus(model)

    # Invalid batch size
    try:
        explainer.generate(torch.randn(2, 3, 256, 256), target_class=0)
        assert False, "Should fail on batch size != 1"
    except ValueError as e:
        assert "batch size 1" in str(e)

    # Invalid image dimensions
    try:
        explainer.generate(torch.randn(3, 256, 256), target_class=0)
        assert False, "Should fail on 3D tensor"
    except ValueError as e:
        assert "N,C,H,W" in str(e)

    # Invalid class index
    try:
        explainer.generate(torch.randn(1, 3, 256, 256), target_class=5)
        assert False, "Should fail on class 5"
    except ValueError as e:
        assert "Invalid class" in str(e)

    explainer.close()
    assert explainer.hook_handle is None
    print("  [PASSED] Error handling and cleanup verified.")


def run_all_tests():
    print("=" * 80)
    print("NEXERA 2D GRAD-CAM++ VERIFICATION")
    print("=" * 80)
    test_gradcam_generation()
    test_localization_metrics()
    test_error_handling()
    print("=" * 80)
    print("ALL GRAD-CAM++ TESTS PASSED SUCCESSFULLY!")
    print("=" * 80)


if __name__ == "__main__":
    run_all_tests()
