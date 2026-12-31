"""
NEXERA Brain MRI Diagnostic Assistant (2D)
Evaluation Metrics Module

Implements canonical evaluation metrics for classification and segmentation:
- calculate_segmentation_metrics: Batched Dice, IoU, precision, recall, specificity
- calculate_macro_ovr_auc: Multiclass One-vs-Rest ROC-AUC with proper unnormalized score ranking
- calculate_classification_metrics: Accuracy, macro precision/recall/F1, Matthews Correlation Coefficient, and ROC-AUC

Source of Truth: notebook.py
- calculate_segmentation_metrics: Lines 14778–14976
- calculate_macro_ovr_auc: Lines 45093–45181
- calculate_classification_metrics: Lines 45308–45430
"""

from typing import Dict, Tuple, List, Union
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    matthews_corrcoef,
    roc_auc_score,
)


@torch.no_grad()
def calculate_segmentation_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
    eps: float = 1e-7,
) -> Dict[str, float]:
    """Calculate batched binary segmentation metrics from logits.

    Exact implementation from notebook.py lines 14778–14976.

    Args:
        logits: Tensor of shape (B, 1, H, W) or (B, H, W).
        targets: Ground truth binary masks (B, 1, H, W) or (B, H, W).
        threshold: Decision threshold for sigmoid probabilities (default 0.5).
        eps: Small epsilon to prevent division by zero (default 1e-7).

    Returns:
        Dict with keys: "dice", "iou", "precision", "recall", "specificity" (all float).
    """
    probabilities = torch.sigmoid(
        logits
    )

    predictions = (
        probabilities
        >= threshold
    ).float()

    targets = (
        targets
        >= 0.5
    ).float()

    dimensions = (
        1,
        2,
        3,
    )

    tp = (
        predictions
        *
        targets
    ).sum(
        dim=dimensions
    )

    fp = (
        predictions
        *
        (
            1.0
            -
            targets
        )
    ).sum(
        dim=dimensions
    )

    fn = (
        (
            1.0
            -
            predictions
        )
        *
        targets
    ).sum(
        dim=dimensions
    )

    tn = (
        (
            1.0
            -
            predictions
        )
        *
        (
            1.0
            -
            targets
        )
    ).sum(
        dim=dimensions
    )

    dice = (
        2.0
        *
        tp
        +
        eps
    ) / (
        2.0
        *
        tp
        +
        fp
        +
        fn
        +
        eps
    )

    iou = (
        tp
        +
        eps
    ) / (
        tp
        +
        fp
        +
        fn
        +
        eps
    )

    precision = (
        tp
        +
        eps
    ) / (
        tp
        +
        fp
        +
        eps
    )

    recall = (
        tp
        +
        eps
    ) / (
        tp
        +
        fn
        +
        eps
    )

    specificity = (
        tn
        +
        eps
    ) / (
        tn
        +
        fp
        +
        eps
    )

    return {
        "dice":
            float(
                dice.mean().item()
            ),
        "iou":
            float(
                iou.mean().item()
            ),
        "precision":
            float(
                precision.mean().item()
            ),
        "recall":
            float(
                recall.mean().item()
            ),
        "specificity":
            float(
                specificity.mean().item()
            ),
    }


def calculate_macro_ovr_auc(
    targets,
    class_scores,
    class_labels=(0, 1, 2, 3),
) -> Tuple[float, List[float]]:
    """Calculate multiclass macro one-vs-rest ROC-AUC and per-class AUCs.

    Exact implementation from notebook.py lines 45093–45181.

    Args:
        targets: 1D array-like of ground truth class indices.
        class_scores: 2D array-like of shape (N, num_classes).
        class_labels: Tuple of class indices (default 0, 1, 2, 3).

    Returns:
        Tuple of (macro_auc, per_class_auc).
    """
    targets = np.asarray(
        targets,
        dtype=np.int64,
    )

    class_scores = np.asarray(
        class_scores,
        dtype=np.float64,
    )

    assert targets.ndim == 1

    assert class_scores.ndim == 2

    assert class_scores.shape == (
        len(targets),
        len(class_labels),
    )

    assert np.isfinite(
        class_scores
    ).all()

    per_class_auc = []

    for score_column, class_idx in enumerate(
        class_labels
    ):
        binary_target = (
            targets
            ==
            class_idx
        ).astype(
            np.uint8
        )

        # Each one-vs-rest problem must contain
        # positive and negative examples.
        assert np.unique(
            binary_target
        ).size == 2

        class_auc = roc_auc_score(
            binary_target,
            class_scores[
                :,
                score_column,
            ],
        )

        per_class_auc.append(
            float(
                class_auc
            )
        )

    macro_auc = float(
        np.mean(
            per_class_auc
        )
    )

    return (
        macro_auc,
        per_class_auc,
    )


def calculate_classification_metrics(
    targets,
    predictions,
    probabilities,
) -> Dict[str, float]:
    """Calculate complete classification metrics suite.

    Exact implementation from notebook.py lines 45308–45430.

    Args:
        targets: 1D array-like of ground truth class labels.
        predictions: 1D array-like of predicted class labels.
        probabilities: 2D array-like of predicted class probabilities (N, 4).

    Returns:
        Dict with keys:
            accuracy (float)
            macro_precision (float)
            macro_recall (float)
            macro_f1 (float)
            mcc (float)
            auc (float or np.nan)
    """
    targets = np.asarray(
        targets,
        dtype=np.int64,
    )

    predictions = np.asarray(
        predictions,
        dtype=np.int64,
    )

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64,
    )

    # Accuracy
    accuracy = accuracy_score(
        targets,
        predictions,
    )

    # Macro classification metrics
    (
        macro_precision,
        macro_recall,
        macro_f1,
        _,
    ) = precision_recall_fscore_support(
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

    # MCC
    mcc = matthews_corrcoef(
        targets,
        predictions,
    )

    # Macro one-vs-rest ROC-AUC
    try:
        auc, _ = calculate_macro_ovr_auc(
            targets,
            probabilities,
            class_labels=(
                0,
                1,
                2,
                3,
            ),
        )
    except (ValueError, AssertionError):
        auc = np.nan

    return {
        "accuracy":
            float(
                accuracy
            ),
        "macro_precision":
            float(
                macro_precision
            ),
        "macro_recall":
            float(
                macro_recall
            ),
        "macro_f1":
            float(
                macro_f1
            ),
        "mcc":
            float(
                mcc
            ),
        "auc":
            float(
                auc
            )
            if np.isfinite(
                auc
            )
            else np.nan,
    }
