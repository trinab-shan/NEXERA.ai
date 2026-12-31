import pandas as pd
import pytest

from nexera_2d.analysis.no_tumor_safety import summarize_no_tumor_safety


def test_summarize_no_tumor_safety_metrics():
    """Verify exact calculation of all metrics using synthetic data."""
    # Synthetic dataframe with deterministic, known values
    synthetic_df = pd.DataFrame({
        "correct": [True, True, False, True],
        "no_tumor_probability": [0.95, 0.90, 0.30, 0.85],
        "tumor_probability": [0.05, 0.10, 0.70, 0.15],
        "false_tumor_area_ratio": [0.0, 0.02, 0.10, 0.0],
        "empty_prediction": [True, False, False, True],
        "false_tumor_detection": [False, True, True, False],
        "max_segmentation_probability": [0.12, 0.78, 0.92, 0.34],
    })

    summary = summarize_no_tumor_safety(synthetic_df)

    # 1. n
    assert summary["n"] == 4

    # 2. classification_accuracy: 3 / 4 = 0.75
    assert abs(summary["classification_accuracy"] - 0.75) < 1e-12

    # 3. mean_no_tumor_probability: (0.95 + 0.90 + 0.30 + 0.85) / 4 = 0.75
    assert abs(summary["mean_no_tumor_probability"] - 0.75) < 1e-12

    # 4. mean_tumor_probability: (0.05 + 0.10 + 0.70 + 0.15) / 4 = 0.25
    assert abs(summary["mean_tumor_probability"] - 0.25) < 1e-12

    # 5. false_tumor_area_ratio statistics:
    # values: [0.0, 0.0, 0.02, 0.10]
    # mean: 0.12 / 4 = 0.03
    # median: (0.0 + 0.02) / 2 = 0.01
    # max: 0.10
    assert abs(summary["mean_false_tumor_area_ratio"] - 0.03) < 1e-12
    assert abs(summary["median_false_tumor_area_ratio"] - 0.01) < 1e-12
    assert abs(summary["max_false_tumor_area_ratio"] - 0.10) < 1e-12

    # 6. empty_prediction_rate: 2 / 4 = 0.50
    assert abs(summary["empty_prediction_rate"] - 0.50) < 1e-12

    # 7. false_tumor_detection_rate: 2 / 4 = 0.50
    assert abs(summary["false_tumor_detection_rate"] - 0.50) < 1e-12

    # 8. mean_max_segmentation_probability: (0.12 + 0.78 + 0.92 + 0.34) / 4 = 2.16 / 4 = 0.54
    assert abs(summary["mean_max_segmentation_probability"] - 0.54) < 1e-12


def test_summarize_no_tumor_safety_notebook_toy_example():
    """Verify notebook Phase 13.6 toy test exactly."""
    toy_no_tumor = pd.DataFrame({
        "correct": [True, True],
        "no_tumor_probability": [0.99, 0.98],
        "tumor_probability": [0.01, 0.02],
        "false_tumor_area_ratio": [0.0, 0.01],
        "empty_prediction": [True, False],
        "false_tumor_detection": [False, True],
        "max_segmentation_probability": [0.1, 0.8],
    })

    toy_summary = summarize_no_tumor_safety(toy_no_tumor)

    assert toy_summary["n"] == 2
    assert abs(toy_summary["classification_accuracy"] - 1.0) < 1e-12
    assert abs(toy_summary["false_tumor_detection_rate"] - 0.5) < 1e-12


def test_summarize_no_tumor_safety_validations():
    """Verify empty DataFrame and missing required column errors."""
    empty_df = pd.DataFrame()
    with pytest.raises(ValueError, match="No no-tumor records supplied."):
        summarize_no_tumor_safety(empty_df)

    required_columns = [
        "correct",
        "no_tumor_probability",
        "tumor_probability",
        "false_tumor_area_ratio",
        "empty_prediction",
        "false_tumor_detection",
        "max_segmentation_probability",
    ]

    base_dict = {col: [True if col in ("correct", "empty_prediction", "false_tumor_detection") else 0.5]
                 for col in required_columns}

    # Verify omission of each required column raises ValueError
    for col in required_columns:
        incomplete_dict = {k: v for k, v in base_dict.items() if k != col}
        incomplete_df = pd.DataFrame(incomplete_dict)
        with pytest.raises(ValueError, match=f"Missing required column: {col}"):
            summarize_no_tumor_safety(incomplete_df)
