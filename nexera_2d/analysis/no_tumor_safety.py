import pandas as pd


def summarize_no_tumor_safety(results_df: pd.DataFrame) -> dict:
    """Summarize no‑tumor safety metrics.

    Implements the exact logic from ``notebook.py`` (lines 53956‑54066).
    The function validates required columns, raises ``ValueError`` on missing data,
    and returns a dictionary of aggregated statistics.
    """
    if len(results_df) == 0:
        raise ValueError("No no-tumor records supplied.")

    required_columns = [
        "correct",
        "no_tumor_probability",
        "tumor_probability",
        "false_tumor_area_ratio",
        "empty_prediction",
        "false_tumor_detection",
        "max_segmentation_probability",
    ]

    for column in required_columns:
        if column not in results_df.columns:
            raise ValueError(f"Missing required column: {column}")

    return {
        "n": int(len(results_df)),
        "classification_accuracy": float(results_df["correct"].mean()),
        "mean_no_tumor_probability": float(results_df["no_tumor_probability"].mean()),
        "mean_tumor_probability": float(results_df["tumor_probability"].mean()),
        "mean_false_tumor_area_ratio": float(results_df["false_tumor_area_ratio"].mean()),
        "median_false_tumor_area_ratio": float(results_df["false_tumor_area_ratio"].median()),
        "max_false_tumor_area_ratio": float(results_df["false_tumor_area_ratio"].max()),
        "empty_prediction_rate": float(results_df["empty_prediction"].mean()),
        "false_tumor_detection_rate": float(results_df["false_tumor_detection"].mean()),
        "mean_max_segmentation_probability": float(results_df["max_segmentation_probability"].mean()),
    }
