"""
NEXERA Brain MRI Diagnostic Assistant (2D)
Phase 14: Classification Calibration Analysis

Implements canonical metrics for assessing predictive uncertainty:
- Expected Calibration Error (ECE) with reliability diagrams/bins
- Multiclass Brier Score

Source of Truth: notebook.py Phase 14 (Lines 56088–56502)
"""

from typing import Tuple
import numpy as np
import pandas as pd


def calculate_expected_calibration_error(
    targets,
    probabilities,
    n_bins: int = 15,
) -> Tuple[float, pd.DataFrame]:
    """Calculate Expected Calibration Error (ECE) and reliability bin table.

    Exact implementation from notebook.py lines 56088–56309.

    Args:
        targets: 1D array-like of ground-truth integer class indices.
        probabilities: Array-like of shape (N, 4) containing predicted probabilities.
        n_bins: Number of equal-width confidence bins in [0, 1]. Default is 15.

    Returns:
        Tuple of (ece, reliability_df):
            - ece: float, overall expected calibration error
            - reliability_df: pd.DataFrame with columns:
                bin_index, lower_bound, upper_bound, n, accuracy,
                mean_confidence, confidence_minus_accuracy
    """
    targets = np.asarray(
        targets,
        dtype=np.int64,
    )

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64,
    )

    if targets.ndim != 1:
        raise ValueError(
            "targets must be one-dimensional."
        )

    if probabilities.shape != (
        len(targets),
        4,
    ):
        raise ValueError(
            "probabilities must have shape N×4."
        )

    if not np.isfinite(
        probabilities
    ).all():
        raise ValueError(
            "Non-finite probability detected."
        )

    predictions = np.argmax(
        probabilities,
        axis=1,
    )

    confidences = np.max(
        probabilities,
        axis=1,
    )

    correct = (
        predictions
        ==
        targets
    ).astype(
        np.float64
    )

    bin_edges = np.linspace(
        0.0,
        1.0,
        n_bins + 1,
    )

    # 0 ... n_bins-1
    bin_indices = np.floor(
        confidences
        *
        n_bins
    ).astype(
        np.int64
    )

    bin_indices = np.clip(
        bin_indices,
        0,
        n_bins - 1,
    )

    reliability_records = []

    ece = 0.0

    total_n = len(
        targets
    )

    for bin_idx in range(
        n_bins
    ):
        in_bin = (
            bin_indices
            ==
            bin_idx
        )

        bin_n = int(
            in_bin.sum()
        )

        lower = float(
            bin_edges[
                bin_idx
            ]
        )

        upper = float(
            bin_edges[
                bin_idx + 1
            ]
        )

        if bin_n == 0:
            bin_accuracy = np.nan
            bin_confidence = np.nan
            calibration_gap = np.nan
        else:
            bin_accuracy = float(
                correct[
                    in_bin
                ].mean()
            )

            bin_confidence = float(
                confidences[
                    in_bin
                ].mean()
            )

            calibration_gap = (
                bin_confidence
                -
                bin_accuracy
            )

            ece += (
                bin_n
                /
                total_n
            ) * abs(
                calibration_gap
            )

        reliability_records.append({
            "bin_index":
                bin_idx + 1,
            "lower_bound":
                lower,
            "upper_bound":
                upper,
            "n":
                bin_n,
            "accuracy":
                bin_accuracy,
            "mean_confidence":
                bin_confidence,
            "confidence_minus_accuracy":
                calibration_gap,
        })

    reliability_df = pd.DataFrame(
        reliability_records
    )

    return (
        float(
            ece
        ),
        reliability_df,
    )


def calculate_multiclass_brier_score(
    targets,
    probabilities,
    n_classes: int = 4,
) -> Tuple[float, np.ndarray]:
    """Calculate multiclass Brier score and per-sample Brier scores.

    Exact implementation from notebook.py lines 56434–56502.

    Args:
        targets: 1D array-like of ground-truth integer class indices.
        probabilities: Array-like of shape (N, n_classes).
        n_classes: Number of classes (default 4).

    Returns:
        Tuple of (mean_brier, per_image_brier):
            - mean_brier: float, mean Brier score over all N samples
            - per_image_brier: np.ndarray of shape (N,), individual sample Brier scores
    """
    targets = np.asarray(
        targets,
        dtype=np.int64,
    )

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64,
    )

    if probabilities.shape != (
        len(targets),
        n_classes,
    ):
        raise ValueError(
            "Probability shape does not match targets."
        )

    if not np.isfinite(
        probabilities
    ).all():
        raise ValueError(
            "Non-finite probabilities detected."
        )

    one_hot = np.eye(
        n_classes,
        dtype=np.float64,
    )[
        targets
    ]

    per_image_brier = np.sum(
        (
            probabilities
            -
            one_hot
        ) ** 2,
        axis=1,
    )

    return (
        float(
            per_image_brier.mean()
        ),
        per_image_brier,
    )
