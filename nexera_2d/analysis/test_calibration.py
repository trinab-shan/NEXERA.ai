"""
NEXERA Brain MRI Diagnostic Assistant (2D)
Phase 14: Classification Calibration Test Suite
Source of Truth: notebook.py Phase 14 (Lines 56088–56578)

Tests:
1. calculate_expected_calibration_error mathematical properties, notebook GREEN tests,
   reliability diagram bin structure, edge cases, and validations.
2. calculate_multiclass_brier_score mathematical properties, notebook GREEN tests,
   per-image output alignment, and validations.
"""

import numpy as np
import pandas as pd
import pytest

from nexera_2d.analysis.calibration import (
    calculate_expected_calibration_error,
    calculate_multiclass_brier_score,
)


def test_ece_notebook_green_tests():
    """Verify exact Phase 14.6 notebook GREEN tests for ECE."""
    perfect_targets = np.asarray([0, 1, 2, 3])
    perfect_probabilities = np.asarray([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])

    perfect_ece, perfect_reliability_df = calculate_expected_calibration_error(
        perfect_targets,
        perfect_probabilities,
        n_bins=15,
    )

    assert abs(perfect_ece) < 1e-12
    assert isinstance(perfect_reliability_df, pd.DataFrame)
    assert len(perfect_reliability_df) == 15

    # Completely overconfident wrong predictions
    wrong_targets = np.asarray([0, 1])
    wrong_probabilities = np.asarray([
        [0.0, 1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
    ])

    wrong_ece, wrong_df = calculate_expected_calibration_error(
        wrong_targets,
        wrong_probabilities,
        n_bins=15,
    )

    # Accuracy = 0.0, confidence = 1.0 -> gap = 1.0, ece = 1.0
    assert abs(wrong_ece - 1.0) < 1e-12


def test_ece_reliability_dataframe_structure_and_bins():
    """Verify reliability dataframe columns, bounds, counts, and NaN handling."""
    targets = np.asarray([0, 1, 2, 3])
    probabilities = np.asarray([
        [0.70, 0.10, 0.10, 0.10],  # conf = 0.70, correct
        [0.10, 0.85, 0.05, 0.00],  # conf = 0.85, correct
        [0.40, 0.40, 0.10, 0.10],  # conf = 0.40 (pred 0, target 2), incorrect
        [0.25, 0.25, 0.25, 0.25],  # conf = 0.25 (pred 0, target 3), incorrect
    ])

    ece, df = calculate_expected_calibration_error(
        targets,
        probabilities,
        n_bins=10,
    )

    assert isinstance(ece, float)
    assert 0.0 <= ece <= 1.0

    expected_cols = [
        "bin_index",
        "lower_bound",
        "upper_bound",
        "n",
        "accuracy",
        "mean_confidence",
        "confidence_minus_accuracy",
    ]
    assert list(df.columns) == expected_cols
    assert len(df) == 10
    assert df["n"].sum() == 4

    # Empty bins must have NaN metrics
    empty_bins = df[df["n"] == 0]
    assert len(empty_bins) > 0
    assert empty_bins["accuracy"].isna().all()
    assert empty_bins["mean_confidence"].isna().all()
    assert empty_bins["confidence_minus_accuracy"].isna().all()

    # Non-empty bins must have valid numeric values
    non_empty_bins = df[df["n"] > 0]
    assert non_empty_bins["accuracy"].notna().all()
    assert non_empty_bins["mean_confidence"].notna().all()
    assert non_empty_bins["confidence_minus_accuracy"].notna().all()


def test_ece_input_validations():
    """Verify error checks for targets and probabilities."""
    # 2D targets
    with pytest.raises(ValueError, match="targets must be one-dimensional."):
        calculate_expected_calibration_error(
            np.zeros((4, 1)),
            np.zeros((4, 4)),
        )

    # Wrong probability shape
    with pytest.raises(ValueError, match="probabilities must have shape N×4."):
        calculate_expected_calibration_error(
            np.zeros(4),
            np.zeros((4, 3)),
        )

    with pytest.raises(ValueError, match="probabilities must have shape N×4."):
        calculate_expected_calibration_error(
            np.zeros(5),
            np.zeros((4, 4)),
        )

    # Non-finite values
    nan_probs = np.full((4, 4), 0.25)
    nan_probs[0, 0] = np.nan
    with pytest.raises(ValueError, match="Non-finite probability detected."):
        calculate_expected_calibration_error(
            np.zeros(4),
            nan_probs,
        )


def test_brier_notebook_green_tests():
    """Verify exact Phase 14.8 notebook GREEN tests for multiclass Brier score."""
    perfect_targets = np.asarray([0, 1, 2, 3])
    perfect_probabilities = np.asarray([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])

    perfect_brier, perfect_per_image = calculate_multiclass_brier_score(
        perfect_targets,
        perfect_probabilities,
        n_classes=4,
    )

    assert abs(perfect_brier) < 1e-12
    assert np.allclose(perfect_per_image, np.zeros(4))

    # Completely wrong confident prediction
    completely_wrong_targets = np.asarray([0])
    completely_wrong_probabilities = np.asarray([[0.0, 1.0, 0.0, 0.0]])

    wrong_brier, wrong_per_image = calculate_multiclass_brier_score(
        completely_wrong_targets,
        completely_wrong_probabilities,
        n_classes=4,
    )

    # (0 - 1)^2 for true class 0 + (1 - 0)^2 for pred class 1 = 1 + 1 = 2.0
    assert abs(wrong_brier - 2.0) < 1e-12
    assert abs(wrong_per_image[0] - 2.0) < 1e-12


def test_brier_calculation_and_uniform():
    """Verify hand-computed Brier scores and shape of per-sample array."""
    targets = np.asarray([0, 2])
    # Class 0: pred = [0.8, 0.1, 0.1, 0.0], target = 0 -> (0.8-1)^2 + 0.1^2 + 0.1^2 = 0.04 + 0.01 + 0.01 = 0.06
    # Class 2: pred = [0.1, 0.1, 0.6, 0.2], target = 2 -> 0.01 + 0.01 + (0.6-1)^2 + 0.04 = 0.02 + 0.16 + 0.04 = 0.22
    probs = np.asarray([
        [0.8, 0.1, 0.1, 0.0],
        [0.1, 0.1, 0.6, 0.2],
    ])

    mean_brier, per_img = calculate_multiclass_brier_score(
        targets,
        probs,
        n_classes=4,
    )

    assert abs(per_img[0] - 0.06) < 1e-12
    assert abs(per_img[1] - 0.22) < 1e-12
    assert abs(mean_brier - 0.14) < 1e-12
    assert per_img.shape == (2,)


def test_brier_input_validations():
    """Verify Brier score dimension, shape, and non-finite error handling."""
    with pytest.raises(ValueError, match="Probability shape does not match targets."):
        calculate_multiclass_brier_score(
            np.zeros(4),
            np.zeros((3, 4)),
        )

    with pytest.raises(ValueError, match="Probability shape does not match targets."):
        calculate_multiclass_brier_score(
            np.zeros(4),
            np.zeros((4, 5)),
            n_classes=4,
        )

    inf_probs = np.full((2, 4), 0.25)
    inf_probs[0, 1] = np.inf
    with pytest.raises(ValueError, match="Non-finite probabilities detected."):
        calculate_multiclass_brier_score(
            np.zeros(2),
            inf_probs,
        )
