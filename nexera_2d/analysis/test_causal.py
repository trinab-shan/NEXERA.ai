"""
NEXERA Brain MRI Diagnostic Assistant (2D)
Phase 12: Causal Tumor-Occlusion Faithfulness Verification Test Suite
Source of Truth: notebook.py Phase 12 (Lines 50365-52460)

Tests:
1. Matched background control generation (exact translated shape & fallback)
2. Neutral normalized-image occlusion helper
3. Bootstrap mean confidence interval estimation
4. End-to-end single-sample causal inference with TrustSeg-XAI
5. Aggregate causal metrics calculation and Wilcoxon statistical testing
6. Expert mask loader functionality
"""

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

# Ensure project root is in sys.path
_current_file = Path(__file__).resolve()
_nexera_2d_root = _current_file.parent.parent
_project_root = _nexera_2d_root.parent

for _p in [str(_project_root), str(_nexera_2d_root)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from nexera_2d.analysis.causal import (
    apply_normalized_occlusion,
    bootstrap_mean_confidence_interval,
    build_matched_background_mask,
    calculate_causal_faithfulness_metrics,
    evaluate_causal_sample,
    load_phase11_expert_mask,
    summarize_causal_group,
)
from nexera_2d.models.trustseg import build_trustseg_xai


def test_build_matched_background_mask_translated_exact_shape():
    print("Testing build_matched_background_mask (translated_exact_shape)...")
    # 64x64 canvas, tumor placed at top-left
    tumor_mask = np.zeros((64, 64), dtype=np.uint8)
    tumor_mask[10:20, 10:25] = 1  # 10x15 = 150 pixels

    bg_mask, method = build_matched_background_mask(tumor_mask)

    assert method == "translated_exact_shape", f"Expected translated_exact_shape, got {method}"
    assert bg_mask.shape == tumor_mask.shape
    assert int(bg_mask.sum()) == int(tumor_mask.sum()), f"Expected {tumor_mask.sum()} pixels, got {bg_mask.sum()}"

    # Strictly non-overlapping with original tumor
    overlap = np.logical_and(tumor_mask > 0, bg_mask > 0)
    assert not overlap.any(), "Background mask must not overlap with tumor mask."
    print("  [PASSED] Translated exact shape successfully placed and verified.")


def test_build_matched_background_mask_fallback():
    print("Testing build_matched_background_mask (equal_area_farthest_background fallback)...")
    # Cross shape tumor that spans across the entire canvas:
    # shape_h = 64, shape_w = 64 (cannot be translated without overlap),
    # but total tumor pixels (~496) is well below the background pixel count (3600).
    tumor_mask = np.zeros((64, 64), dtype=np.uint8)
    tumor_mask[:, 30:34] = 1
    tumor_mask[30:34, :] = 1

    bg_mask, method = build_matched_background_mask(tumor_mask)

    assert method == "equal_area_farthest_background", f"Expected equal_area_farthest_background, got {method}"
    assert bg_mask.shape == tumor_mask.shape
    assert int(bg_mask.sum()) == int(tumor_mask.sum())

    # Strictly non-overlapping with original tumor
    overlap = np.logical_and(tumor_mask > 0, bg_mask > 0)
    assert not overlap.any(), "Fallback mask must not overlap with tumor mask."
    print("  [PASSED] Equal-area farthest background fallback successfully verified.")


def test_build_matched_background_mask_errors():
    print("Testing build_matched_background_mask error handling...")
    # Empty mask
    empty_mask = np.zeros((32, 32), dtype=np.uint8)
    try:
        build_matched_background_mask(empty_mask)
        assert False, "Should raise ValueError on empty mask."
    except ValueError as e:
        assert "Tumor mask must be non-empty" in str(e)

    # Invalid dimension
    try:
        build_matched_background_mask(np.ones((2, 32, 32)))
        assert False, "Should raise ValueError on non-2D mask."
    except ValueError as e:
        assert "tumor_mask must be a 2D array" in str(e)

    print("  [PASSED] Mask generator error handling verified.")


def test_apply_normalized_occlusion():
    print("Testing apply_normalized_occlusion...")
    image = torch.randn(1, 3, 32, 32)
    binary_mask = np.zeros((32, 32), dtype=np.uint8)
    binary_mask[8:16, 8:16] = 1

    occluded = apply_normalized_occlusion(image, binary_mask, fill_value=0.0)

    assert occluded.shape == image.shape

    # Check occluded region equals fill_value (0.0) across all channels
    mask_tensor = torch.as_tensor(binary_mask > 0)
    for c in range(3):
        assert torch.all(occluded[0, c][mask_tensor] == 0.0), "Occluded region must equal fill_value."
        assert torch.all(occluded[0, c][~mask_tensor] == image[0, c][~mask_tensor]), "Unoccluded region must remain unchanged."

    print("  [PASSED] Normalized-image occlusion verified.")


def test_apply_normalized_occlusion_errors():
    print("Testing apply_normalized_occlusion error handling...")
    # Not 4D
    try:
        apply_normalized_occlusion(torch.randn(3, 32, 32), np.zeros((32, 32)))
        assert False, "Should raise ValueError on non-4D image."
    except ValueError as e:
        assert "image must have shape N,C,H,W" in str(e)

    # Batch size > 1
    try:
        apply_normalized_occlusion(torch.randn(2, 3, 32, 32), np.zeros((32, 32)))
        assert False, "Should raise ValueError on batch size > 1."
    except ValueError as e:
        assert "Phase 12 expects one MRI at a time" in str(e)

    # Spatial mismatch
    try:
        apply_normalized_occlusion(torch.randn(1, 3, 32, 32), np.zeros((16, 16)))
        assert False, "Should raise ValueError on spatial size mismatch."
    except ValueError as e:
        assert "Mask and MRI spatial sizes must match" in str(e)

    print("  [PASSED] Occlusion helper error handling verified.")


def test_bootstrap_mean_confidence_interval():
    print("Testing bootstrap_mean_confidence_interval...")
    values = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    res = bootstrap_mean_confidence_interval(
        values,
        n_bootstrap=1000,
        confidence_level=0.95,
        seed=42,
    )

    assert "mean" in res
    assert "lower" in res
    assert "upper" in res
    assert res["lower"] <= res["mean"] <= res["upper"], f"Mean {res['mean']} outside [{res['lower']}, {res['upper']}]"
    assert res["n_bootstrap"] == 1000
    assert res["confidence_level"] == 0.95

    # Reproducibility check with same seed
    res2 = bootstrap_mean_confidence_interval(
        values,
        n_bootstrap=1000,
        confidence_level=0.95,
        seed=42,
    )
    assert res["lower"] == res2["lower"], "Bootstrap CI must be deterministic with fixed seed."
    assert res["upper"] == res2["upper"], "Bootstrap CI must be deterministic with fixed seed."

    # Empty array error check
    try:
        bootstrap_mean_confidence_interval([])
        assert False, "Should raise ValueError on empty values."
    except ValueError as e:
        assert "No valid values for bootstrap" in str(e)

    print("  [PASSED] Bootstrap mean confidence interval verified.")


def test_evaluate_causal_sample_with_trustseg():
    print("Testing evaluate_causal_sample with initialized TrustSeg-XAI...")
    model = build_trustseg_xai()
    model.eval()

    image = torch.randn(1, 3, 256, 256)
    tumor_mask = np.zeros((256, 256), dtype=np.uint8)
    tumor_mask[100:130, 100:130] = 1  # 30x30 = 900 pixels
    target_class = 0

    result = evaluate_causal_sample(
        model=model,
        image=image,
        tumor_mask=tumor_mask,
        target_class=target_class,
        fill_value=0.0,
    )

    required_keys = [
        "target_class_idx",
        "target_class_name",
        "original_pred_idx",
        "tumor_occluded_pred_idx",
        "background_occluded_pred_idx",
        "original_target_probability",
        "tumor_occluded_target_probability",
        "background_occluded_target_probability",
        "delta_p_tumor",
        "delta_p_background",
        "faithfulness_margin",
        "tumor_greater_than_background",
        "tumor_flip",
        "background_flip",
        "tumor_pixels",
        "background_pixels",
        "control_method",
    ]

    for k in required_keys:
        assert k in result, f"Missing key in evaluate_causal_sample output: {k}"

    assert result["tumor_pixels"] == 900
    assert result["background_pixels"] == 900
    assert np.isclose(
        result["faithfulness_margin"],
        result["delta_p_tumor"] - result["delta_p_background"],
        atol=1e-7,
    ), "Faithfulness margin must equal delta_p_tumor - delta_p_background."

    print("  [PASSED] End-to-end single-sample causal evaluation verified.")


def test_calculate_causal_faithfulness_metrics():
    print("Testing calculate_causal_faithfulness_metrics...")
    records = [
        {
            "delta_p_tumor": 0.40,
            "delta_p_background": 0.05,
            "faithfulness_margin": 0.35,
            "tumor_greater_than_background": True,
            "tumor_flip": True,
            "background_flip": False,
            "class_name": "glioma",
        },
        {
            "delta_p_tumor": 0.30,
            "delta_p_background": 0.10,
            "faithfulness_margin": 0.20,
            "tumor_greater_than_background": True,
            "tumor_flip": False,
            "background_flip": False,
            "class_name": "glioma",
        },
        {
            "delta_p_tumor": 0.15,
            "delta_p_background": 0.20,
            "faithfulness_margin": -0.05,
            "tumor_greater_than_background": False,
            "tumor_flip": False,
            "background_flip": True,
            "class_name": "meningioma",
        },
    ]

    summary = calculate_causal_faithfulness_metrics(
        records,
        n_bootstrap=500,
        seed=42,
    )

    assert summary["n"] == 3
    assert np.isclose(summary["mean_delta_p_tumor"], (0.40 + 0.30 + 0.15) / 3)
    assert np.isclose(summary["mean_delta_p_background"], (0.05 + 0.10 + 0.20) / 3)
    assert np.isclose(summary["mean_faithfulness_margin"], (0.35 + 0.20 - 0.05) / 3)
    assert np.isclose(summary["tumor_greater_than_background"], 2 / 3)
    assert np.isclose(summary["tumor_flip_rate"], 1 / 3)
    assert np.isclose(summary["background_flip_rate"], 1 / 3)
    assert "wilcoxon_statistic" in summary
    assert "wilcoxon_p_value" in summary
    assert "bootstrap_margin_ci" in summary

    # Test group summary
    group_summary = summarize_causal_group(records, "class_name", "glioma")
    assert group_summary["n"] == 2
    assert np.isclose(group_summary["mean_faithfulness_margin"], 0.275)

    # Edge case: zero margins
    zero_records = [
        {
            "delta_p_tumor": 0.1,
            "delta_p_background": 0.1,
            "faithfulness_margin": 0.0,
            "tumor_greater_than_background": False,
            "tumor_flip": False,
            "background_flip": False,
        }
    ]
    zero_summary = calculate_causal_faithfulness_metrics(zero_records, n_bootstrap=100)
    assert zero_summary["wilcoxon_statistic"] == 0.0
    assert zero_summary["wilcoxon_p_value"] == 1.0

    print("  [PASSED] Aggregate causal faithfulness metrics verified.")


def test_load_expert_mask():
    print("Testing load_phase11_expert_mask...")
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp_path = Path(tmp.name)

    try:
        # Create a synthetic 128x128 mask and save
        mask_arr = np.zeros((128, 128), dtype=np.uint8)
        mask_arr[40:80, 40:80] = 255
        Image.fromarray(mask_arr).save(tmp_path)

        loaded = load_phase11_expert_mask(tmp_path, height=256, width=256)
        assert loaded.shape == (256, 256)
        assert loaded.dtype == np.uint8
        assert loaded.sum() > 0
        assert set(np.unique(loaded)).issubset({0, 1})
    finally:
        if tmp_path.exists():
            tmp_path.unlink()

    print("  [PASSED] Expert mask loading verified.")


def run_all_tests():
    print("=" * 80)
    print("NEXERA 2D PHASE 12: CAUSAL FAITHFULNESS VERIFICATION")
    print("=" * 80)
    test_build_matched_background_mask_translated_exact_shape()
    test_build_matched_background_mask_fallback()
    test_build_matched_background_mask_errors()
    test_apply_normalized_occlusion()
    test_apply_normalized_occlusion_errors()
    test_bootstrap_mean_confidence_interval()
    test_evaluate_causal_sample_with_trustseg()
    test_calculate_causal_faithfulness_metrics()
    test_load_expert_mask()
    print("=" * 80)
    print("ALL CAUSAL FAITHFULNESS TESTS PASSED SUCCESSFULLY!")
    print("=" * 80)


if __name__ == "__main__":
    run_all_tests()
