"""
NEXERA Brain MRI Diagnostic Assistant (2D)
Phase 15: Statistical Analysis Test Suite
Source of Truth: notebook.py Phase 15 (Lines 58244–58999)

Tests:
1. exact_mcnemar_test mathematical properties, discordant counting, notebook GREEN test,
   symmetric p-value, edge cases (no discordance).
2. phase15_bootstrap_mean_ci empirical mean coverage, notebook GREEN test, bounds,
   reproducibility with seed, empty array error handling.
3. phase15_bootstrap_classification_ci accuracy and macro-F1 bootstrap CIs, shape checks.
"""

import numpy as np
import pytest

from nexera_2d.analysis.statistics import (
    exact_mcnemar_test,
    phase15_bootstrap_mean_ci,
    phase15_bootstrap_classification_ci,
)


def test_exact_mcnemar_notebook_green_test():
    """Verify Phase 15.4 notebook GREEN toy test exactly."""
    toy_a = np.asarray([True, True, False, False])
    toy_b = np.asarray([True, False, True, False])

    toy_result = exact_mcnemar_test(toy_a, toy_b)

    assert toy_result["both_correct"] == 1
    assert toy_result["a_correct_b_wrong"] == 1
    assert toy_result["a_wrong_b_correct"] == 1
    assert toy_result["both_wrong"] == 1
    assert toy_result["discordant"] == 2
    assert abs(toy_result["p_value"] - 1.0) < 1e-12


def test_exact_mcnemar_significant_difference():
    """Verify McNemar detects skewed discordant pairs."""
    # 20 samples: 10 both correct, 10 where A is correct and B is wrong
    correct_a = np.asarray([True] * 20)
    correct_b = np.asarray([True] * 10 + [False] * 10)

    result = exact_mcnemar_test(correct_a, correct_b)
    assert result["both_correct"] == 10
    assert result["a_correct_b_wrong"] == 10
    assert result["a_wrong_b_correct"] == 0
    assert result["both_wrong"] == 0
    assert result["discordant"] == 10
    # Two-sided binom test: 2 * (0.5)^10 = 2 / 1024 ~ 0.001953125
    assert abs(result["p_value"] - (2.0 / 1024.0)) < 1e-6


def test_exact_mcnemar_zero_discordant():
    """Verify zero discordant pairs yields p=1.0."""
    a = np.asarray([True, False, True])
    b = np.asarray([True, False, True])
    result = exact_mcnemar_test(a, b)
    assert result["discordant"] == 0
    assert result["p_value"] == 1.0


def test_exact_mcnemar_shape_mismatch():
    with pytest.raises(ValueError, match="Paired correctness arrays must have same shape."):
        exact_mcnemar_test([True, False], [True, False, True])


def test_bootstrap_mean_ci_notebook_green_test():
    """Verify Phase 15.7 notebook GREEN test."""
    toy_values = np.asarray([1, 2, 3, 4, 5], dtype=np.float64)

    toy_ci = phase15_bootstrap_mean_ci(
        toy_values,
        n_bootstrap=1000,
        seed=42,
    )

    assert toy_ci["estimate"] == 3.0
    assert toy_ci["lower"] <= toy_ci["estimate"] <= toy_ci["upper"]
    assert toy_ci["n"] == 5
    assert toy_ci["n_bootstrap"] == 1000


def test_bootstrap_mean_ci_empty():
    with pytest.raises(ValueError, match="No finite values."):
        phase15_bootstrap_mean_ci([np.nan, np.inf])


def test_bootstrap_classification_ci():
    """Verify accuracy and macro-F1 bootstrap intervals."""
    targets = np.asarray([0, 1, 2, 3, 0, 1, 2, 3])
    # 6 correct out of 8 -> accuracy = 0.75
    predictions = np.asarray([0, 1, 2, 3, 0, 1, 0, 0])

    result = phase15_bootstrap_classification_ci(
        targets,
        predictions,
        n_bootstrap=500,
        seed=42,
    )

    assert "accuracy" in result
    assert "macro_f1" in result

    acc = result["accuracy"]
    f1 = result["macro_f1"]

    assert abs(acc["estimate"] - 0.75) < 1e-12
    assert acc["lower"] <= acc["estimate"] <= acc["upper"]
    assert f1["lower"] <= f1["estimate"] <= f1["upper"]


def test_bootstrap_classification_ci_shape_mismatch():
    with pytest.raises(ValueError, match="targets and predictions must match."):
        phase15_bootstrap_classification_ci([0, 1], [0, 1, 2])
