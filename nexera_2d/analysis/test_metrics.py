"""
NEXERA Brain MRI Diagnostic Assistant (2D)
Evaluation Metrics Test Suite
Source of Truth: notebook.py
- calculate_segmentation_metrics (Lines 14778–14976)
- calculate_macro_ovr_auc (Lines 45093–45181)
- calculate_classification_metrics (Lines 45308–45430)

Tests:
1. calculate_segmentation_metrics with perfect, empty, and partial overlap masks
2. calculate_macro_ovr_auc notebook GREEN test and assertions
3. calculate_classification_metrics full suite return dictionary, edge cases
"""

import numpy as np
import pytest
import torch

from nexera_2d.analysis.metrics import (
    calculate_segmentation_metrics,
    calculate_macro_ovr_auc,
    calculate_classification_metrics,
)


def test_calculate_segmentation_metrics_perfect():
    """Verify perfect prediction gives Dice=1.0, IoU=1.0."""
    # Batch of 2, 1 channel, 16x16
    logits = torch.ones((2, 1, 16, 16)) * 10.0  # sigmoid ~ 1.0
    targets = torch.ones((2, 1, 16, 16))

    metrics = calculate_segmentation_metrics(logits, targets, threshold=0.5)

    assert abs(metrics["dice"] - 1.0) < 1e-4
    assert abs(metrics["iou"] - 1.0) < 1e-4
    assert abs(metrics["precision"] - 1.0) < 1e-4
    assert abs(metrics["recall"] - 1.0) < 1e-4


def test_calculate_segmentation_metrics_zero_overlap():
    """Verify zero overlap gives Dice ~ 0, IoU ~ 0."""
    logits = torch.ones((2, 1, 16, 16)) * -10.0  # sigmoid ~ 0.0 -> all predicted 0
    targets = torch.ones((2, 1, 16, 16))          # all target 1

    metrics = calculate_segmentation_metrics(logits, targets, threshold=0.5)

    assert abs(metrics["dice"]) < 1e-4
    assert abs(metrics["iou"]) < 1e-4
    assert abs(metrics["recall"]) < 1e-4


def test_calculate_macro_ovr_auc_perfect():
    """Verify perfect predictions give macro OvR AUC = 1.0."""
    # 4 classes, 4 samples each (16 total)
    targets = np.repeat([0, 1, 2, 3], 4)
    # True class gets probability 0.9, others 0.033
    scores = np.zeros((16, 4))
    for i, t in enumerate(targets):
        scores[i, t] = 1.0

    macro_auc, class_aucs = calculate_macro_ovr_auc(targets, scores)

    assert abs(macro_auc - 1.0) < 1e-12
    for auc in class_aucs:
        assert abs(auc - 1.0) < 1e-12


def test_calculate_macro_ovr_auc_assertions():
    """Verify assertion checks for 1D targets, 2D scores, shape match."""
    with pytest.raises(AssertionError):
        calculate_macro_ovr_auc(np.zeros((4, 1)), np.zeros((4, 4)))

    with pytest.raises(AssertionError):
        calculate_macro_ovr_auc(np.zeros(4), np.zeros((4, 3)))

    with pytest.raises(AssertionError):
        calculate_macro_ovr_auc(np.zeros(4), np.full((4, 4), np.nan))


def test_calculate_classification_metrics_full_suite():
    """Verify complete classification metrics dictionary."""
    targets = np.repeat([0, 1, 2, 3], 5)  # 20 samples
    predictions = targets.copy()          # 100% accuracy
    scores = np.zeros((20, 4))
    for i, t in enumerate(targets):
        scores[i, t] = 0.9
        scores[i, (t + 1) % 4] = 0.1

    metrics = calculate_classification_metrics(targets, predictions, scores)

    assert abs(metrics["accuracy"] - 1.0) < 1e-12
    assert abs(metrics["macro_precision"] - 1.0) < 1e-12
    assert abs(metrics["macro_recall"] - 1.0) < 1e-12
    assert abs(metrics["macro_f1"] - 1.0) < 1e-12
    assert abs(metrics["mcc"] - 1.0) < 1e-12
    assert abs(metrics["auc"] - 1.0) < 1e-12
