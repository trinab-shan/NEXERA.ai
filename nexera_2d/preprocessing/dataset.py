"""
NEXERA Brain MRI Diagnostic Assistant (2D)
Unified Dataset and DataLoader Utilities
Source of Truth: notebook.py (Phase 3.14, Phase 3.19, Lines 12648-12930, 13340-13530)
"""

from pathlib import Path
from typing import Any, Dict, Optional, Union

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from nexera_2d.config.settings import (
    BATCH_SIZE,
    CLASS_TO_IDX,
    DEVICE,
    IMAGE_SIZE,
    SEED,
)
from nexera_2d.preprocessing.transforms import JointMRITransform


# ============================================================
# BrainTumorDataset (notebook.py Lines 12648-12930)
# ============================================================

class BrainTumorDataset(Dataset):
    """
    Unified PyTorch Dataset for brain MRI classification and multi-task learning.

    Canonical implementation from Phase 3.14.

    Supervision policies in "multitask" mode:
    1. Real expert mask present: Loads expert mask, seg_valid=True, mask_source preserved.
    2. No-tumor MRI without mask: Generates all-zero mask, seg_valid=True, mask_source="derived_zero".
    3. Tumor MRI without expert mask: Generates all-zero placeholder mask, seg_valid=False, mask_source="missing".

    In "classification" mode:
    Returns image, label, class_name, plane, and path without mask processing.
    """

    def __init__(
        self,
        dataframe: pd.DataFrame,
        image_size: int = IMAGE_SIZE,
        training: bool = False,
        mode: str = "multitask",
        transform: Optional[JointMRITransform] = None,
    ):
        self.df = dataframe.copy().reset_index(drop=True)
        self.mode = mode.lower()
        if self.mode not in {"multitask", "classification"}:
            raise ValueError(f"Unsupported dataset mode '{mode}'. Choose 'multitask' or 'classification'.")

        self.transform = (
            transform
            if transform is not None
            else JointMRITransform(image_size=image_size, training=training)
        )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        row = self.df.iloc[index]
        image_path = Path(str(row["path"]))
        class_name = str(row["class_name"])
        label = CLASS_TO_IDX[class_name]
        plane = str(row.get("plane", "unknown"))

        # ----------------------------------------------------
        # 1. Load MRI image
        # ----------------------------------------------------
        with Image.open(image_path) as img:
            image = img.convert("RGB").copy()

        # ----------------------------------------------------
        # 2. Classification-only mode
        # ----------------------------------------------------
        if self.mode == "classification":
            image, _ = self.transform(image, None)
            return {
                "image": image,
                "label": torch.tensor(label, dtype=torch.long),
                "class_name": class_name,
                "plane": plane,
                "path": str(image_path),
            }

        # ----------------------------------------------------
        # 3. Multitask mode: apply 3-tier supervision policy
        # ----------------------------------------------------
        has_expert_mask = bool(row.get("has_expert_mask", False))
        mask_source = str(row.get("mask_source", "missing"))
        mask = None
        seg_valid = False

        # Real expert mask
        if has_expert_mask:
            mask_path = Path(str(row["expert_mask_path"]))
            with Image.open(mask_path) as mask_img:
                mask = mask_img.convert("L").copy()
            seg_valid = True

        # No-tumor MRI -> dynamically generated zero mask
        elif class_name == "no_tumor":
            mask = Image.new("L", image.size, color=0)
            mask_source = "derived_zero"
            seg_valid = True

        # Tumor without expert mask -> zero placeholder with loss disabled
        else:
            mask = Image.new("L", image.size, color=0)
            mask_source = "missing"
            seg_valid = False

        image, mask = self.transform(image, mask)

        return {
            "image": image,
            "mask": mask,
            "label": torch.tensor(label, dtype=torch.long),
            "seg_valid": torch.tensor(seg_valid, dtype=torch.bool),
            "mask_source": mask_source,
            "class_name": class_name,
            "plane": plane,
            "path": str(image_path),
        }


# ============================================================
# DataLoader Factory (notebook.py Lines 13340-13530)
# ============================================================

def create_dataloader(
    dataset: Dataset,
    batch_size: int = BATCH_SIZE,
    shuffle: bool = False,
    num_workers: int = 0,
    pin_memory: Optional[bool] = None,
    seed: Optional[int] = SEED,
) -> DataLoader:
    """
    Construct a PyTorch DataLoader with deterministic generator seeding.
    Matches Phase 3.19.
    """
    if pin_memory is None:
        pin_memory = (DEVICE.type == "cuda")

    generator = None
    if shuffle and seed is not None:
        generator = torch.Generator()
        generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=generator,
    )
