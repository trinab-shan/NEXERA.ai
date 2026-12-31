"""
NEXERA Brain MRI Diagnostic Assistant (2D)
Analysis Package
"""

from nexera_2d.analysis.causal import (
    apply_normalized_occlusion,
    bootstrap_mean_confidence_interval,
    build_matched_background_mask,
    calculate_causal_faithfulness_metrics,
    evaluate_causal_sample,
    load_expert_mask,
    load_phase11_expert_mask,
    summarize_causal_group,
)

from nexera_2d.analysis.no_tumor_safety import summarize_no_tumor_safety
from nexera_2d.analysis.calibration import (
    calculate_expected_calibration_error,
    calculate_multiclass_brier_score,
)
from nexera_2d.analysis.statistics import (
    exact_mcnemar_test,
    phase15_bootstrap_mean_ci,
    phase15_bootstrap_classification_ci,
)
from nexera_2d.analysis.metrics import (
    calculate_segmentation_metrics,
    calculate_macro_ovr_auc,
    calculate_classification_metrics,
)

__all__ = [
    "build_matched_background_mask",
    "apply_normalized_occlusion",
    "evaluate_causal_sample",
    "calculate_causal_faithfulness_metrics",
    "bootstrap_mean_confidence_interval",
    "summarize_causal_group",
    "load_expert_mask",
    "load_phase11_expert_mask",
    "summarize_no_tumor_safety",
    "calculate_expected_calibration_error",
    "calculate_multiclass_brier_score",
    "exact_mcnemar_test",
    "phase15_bootstrap_mean_ci",
    "phase15_bootstrap_classification_ci",
    "calculate_segmentation_metrics",
    "calculate_macro_ovr_auc",
    "calculate_classification_metrics",
]
