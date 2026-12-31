"""
NEXERA Brain MRI Diagnostic Assistant (2D)
Phase 15: Statistical Analysis & Hypothesis Testing

Implements statistical testing and uncertainty quantification:
- exact_mcnemar_test: Exact two-sided binomial McNemar test on paired classifier outputs
- phase15_bootstrap_mean_ci: Percentile bootstrap confidence intervals for scalar metric distributions
- phase15_bootstrap_classification_ci: Joint stratified bootstrap confidence intervals for accuracy and macro-F1

Source of Truth: notebook.py Phase 15 (Lines 58244–58999)
"""

from typing import Dict, Any, Union
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import f1_score


def exact_mcnemar_test(
    correct_a,
    correct_b,
) -> Dict[str, Union[int, float]]:
    """Perform exact paired McNemar test on two classification outputs.

    Exact implementation from notebook.py lines 58244–58359.

    Args:
        correct_a: 1D boolean array-like of model A correctness.
        correct_b: 1D boolean array-like of model B correctness.

    Returns:
        Dict with keys:
            both_correct (int)
            a_correct_b_wrong (int)
            a_wrong_b_correct (int)
            both_wrong (int)
            discordant (int)
            p_value (float)
    """
    correct_a = np.asarray(
        correct_a,
        dtype=bool,
    )

    correct_b = np.asarray(
        correct_b,
        dtype=bool,
    )

    if correct_a.shape != correct_b.shape:
        raise ValueError(
            "Paired correctness arrays must have same shape."
        )

    both_correct = int(
        (
            correct_a
            &
            correct_b
        ).sum()
    )

    a_correct_b_wrong = int(
        (
            correct_a
            &
            (~correct_b)
        ).sum()
    )

    a_wrong_b_correct = int(
        (
            (~correct_a)
            &
            correct_b
        ).sum()
    )

    both_wrong = int(
        (
            (~correct_a)
            &
            (~correct_b)
        ).sum()
    )

    discordant = (
        a_correct_b_wrong
        +
        a_wrong_b_correct
    )

    if discordant == 0:
        p_value = 1.0
    else:
        p_value = float(
            binomtest(
                k=a_correct_b_wrong,
                n=discordant,
                p=0.5,
                alternative="two-sided",
            ).pvalue
        )

    return {
        "both_correct":
            both_correct,
        "a_correct_b_wrong":
            a_correct_b_wrong,
        "a_wrong_b_correct":
            a_wrong_b_correct,
        "both_wrong":
            both_wrong,
        "discordant":
            int(
                discordant
            ),
        "p_value":
            p_value,
    }


def phase15_bootstrap_mean_ci(
    values,
    n_bootstrap: int = 10000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compute percentile bootstrap confidence interval for a scalar mean.

    Exact implementation from notebook.py lines 58599–58721.

    Args:
        values: 1D array-like of numeric metrics.
        n_bootstrap: Number of bootstrap resamples (default 10,000).
        confidence_level: Confidence level (default 0.95).
        seed: Random seed for reproducibility (default 42).

    Returns:
        Dict with keys:
            estimate (float): Sample mean
            lower (float): Lower quantile bound
            upper (float): Upper quantile bound
            n (int): Sample count
            n_bootstrap (int): Resample count
    """
    values = np.asarray(
        values,
        dtype=np.float64,
    )

    values = values[
        np.isfinite(
            values
        )
    ]

    if len(
        values
    ) == 0:
        raise ValueError(
            "No finite values."
        )

    rng = np.random.default_rng(
        seed
    )

    n = len(
        values
    )

    bootstrap_estimates = np.empty(
        n_bootstrap,
        dtype=np.float64,
    )

    for bootstrap_index in range(
        n_bootstrap
    ):
        indices = rng.integers(
            0,
            n,
            size=n,
        )

        bootstrap_estimates[
            bootstrap_index
        ] = values[
            indices
        ].mean()

    alpha = (
        1.0
        -
        confidence_level
    )

    lower = float(
        np.quantile(
            bootstrap_estimates,
            alpha / 2.0,
        )
    )

    upper = float(
        np.quantile(
            bootstrap_estimates,
            1.0
            -
            alpha / 2.0,
        )
    )

    return {
        "estimate":
            float(
                values.mean()
            ),
        "lower":
            lower,
        "upper":
            upper,
        "n":
            int(
                n
            ),
        "n_bootstrap":
            int(
                n_bootstrap
            ),
    }


def phase15_bootstrap_classification_ci(
    targets,
    predictions,
    n_bootstrap: int = 10000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Compute bootstrap confidence intervals for classification accuracy and macro-F1.

    Exact implementation from notebook.py lines 58807–58999.

    Args:
        targets: 1D array-like of ground truth class indices (0..3).
        predictions: 1D array-like of predicted class indices (0..3).
        n_bootstrap: Number of bootstrap iterations (default 10,000).
        confidence_level: Confidence level (default 0.95).
        seed: Random seed (default 42).

    Returns:
        Dict with "accuracy" and "macro_f1" sub-dicts containing estimate, lower, upper.
    """
    targets = np.asarray(
        targets,
        dtype=np.int64,
    )

    predictions = np.asarray(
        predictions,
        dtype=np.int64,
    )

    if targets.shape != predictions.shape:
        raise ValueError(
            "targets and predictions must match."
        )

    n = len(
        targets
    )

    rng = np.random.default_rng(
        seed
    )

    bootstrap_accuracy = np.empty(
        n_bootstrap,
        dtype=np.float64,
    )

    bootstrap_macro_f1 = np.empty(
        n_bootstrap,
        dtype=np.float64,
    )

    for bootstrap_index in range(
        n_bootstrap
    ):
        indices = rng.integers(
            0,
            n,
            size=n,
        )

        sampled_targets = targets[
            indices
        ]

        sampled_predictions = predictions[
            indices
        ]

        bootstrap_accuracy[
            bootstrap_index
        ] = (
            sampled_targets
            ==
            sampled_predictions
        ).mean()

        bootstrap_macro_f1[
            bootstrap_index
        ] = f1_score(
            sampled_targets,
            sampled_predictions,
            labels=[
                0,
                1,
                2,
                3,
            ],
            average="macro",
            zero_division=0,
        )

    actual_accuracy = float(
        (
            targets
            ==
            predictions
        ).mean()
    )

    actual_macro_f1 = float(
        f1_score(
            targets,
            predictions,
            labels=[
                0,
                1,
                2,
                3,
            ],
            average="macro",
            zero_division=0,
        )
    )

    alpha = (
        1.0
        -
        confidence_level
    )

    return {
        "accuracy": {
            "estimate":
                actual_accuracy,
            "lower":
                float(
                    np.quantile(
                        bootstrap_accuracy,
                        alpha / 2,
                    )
                ),
            "upper":
                float(
                    np.quantile(
                        bootstrap_accuracy,
                        1.0
                        -
                        alpha / 2,
                    )
                ),
        },
        "macro_f1": {
            "estimate":
                actual_macro_f1,
            "lower":
                float(
                    np.quantile(
                        bootstrap_macro_f1,
                        alpha / 2,
                    )
                ),
            "upper":
                float(
                    np.quantile(
                        bootstrap_macro_f1,
                        1.0
                        -
                        alpha / 2,
                    )
                ),
        },
    }
