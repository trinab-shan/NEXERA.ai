"""
NEXERA Brain MRI Diagnostic Assistant (2D)
Deterministic Stratified Dataset Splitting
Source of Truth: notebook.py (Phase 3.4-3.7, Lines 11809-11906, 11996-12130)
"""

from typing import Dict, Optional, Tuple, Union

import pandas as pd
from sklearn.model_selection import train_test_split

from nexera_2d.config.settings import SEED


def create_development_split(
    dataframe: pd.DataFrame,
    validation_size: int = 744,
    seed: int = SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split the cleaned development dataset into deterministic training and validation sets
    using joint stratification by tumor diagnostic class and MRI anatomical plane.

    Canonical implementation from Phase 3.5 (notebook.py lines 11809-11906).

    Parameters:
        dataframe: The cleaned development pool (canonical size = 4,955).
        validation_size: Number of validation samples (canonical size = 744).
        seed: Random seed for reproducible stratification (default SEED = 42).

    Returns:
        train_df: Deterministically sorted training set (canonical size = 4,211).
        val_df: Deterministically sorted validation set (canonical size = 744).
    """
    df = dataframe.copy().reset_index(drop=True)

    # --------------------------------------------------------
    # Joint stratification: diagnostic class + anatomical plane
    # --------------------------------------------------------
    df["stratify_key"] = (
        df["class_name"].astype(str)
        + "__"
        + df["plane"].astype(str)
    )

    train_df, val_df = train_test_split(
        df,
        test_size=validation_size,
        random_state=seed,
        shuffle=True,
        stratify=df["stratify_key"],
    )

    train_df = (
        train_df.copy()
        .sort_values("path")
        .reset_index(drop=True)
    )

    val_df = (
        val_df.copy()
        .sort_values("path")
        .reset_index(drop=True)
    )

    train_df["development_split"] = "train"
    val_df["development_split"] = "val"

    return (train_df, val_df)


def verify_split_leakage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: Optional[pd.DataFrame] = None,
    hash_col: str = "sha256",
    path_col: str = "path",
) -> Dict[str, int]:
    """
    Audit path and cryptographic hash overlap across train, validation, and test splits.
    Matches Phase 3.7 (notebook.py lines 11996-12130).

    Returns:
        Dictionary of overlap counts (all must be 0 for leakage-free splits).
    """
    train_paths = set(train_df[path_col])
    val_paths = set(val_df[path_col])
    train_hashes = set(train_df[hash_col])
    val_hashes = set(val_df[hash_col])

    report = {
        "train_val_path_overlap": len(train_paths & val_paths),
        "train_val_hash_overlap": len(train_hashes & val_hashes),
    }

    if test_df is not None:
        test_paths = set(test_df[path_col])
        test_hashes = set(test_df[hash_col])
        report["train_test_path_overlap"] = len(train_paths & test_paths)
        report["train_test_hash_overlap"] = len(train_hashes & test_hashes)
        report["val_test_path_overlap"] = len(val_paths & test_paths)
        report["val_test_hash_overlap"] = len(val_hashes & test_hashes)

    return report
