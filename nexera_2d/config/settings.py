"""
NEXERA Brain MRI Diagnostic Assistant (2D)
Configuration and Global Runtime Settings
Source of Truth: notebook.py (Phase 3.3, Phase 4.1)
"""

import os
import random
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

# ============================================================
# Reproducibility & Dimensions
# ============================================================

SEED: int = 42
IMAGE_SIZE: int = 256
BATCH_SIZE: int = 16
NUM_CLASSES: int = 4

# ============================================================
# Canonical Class Mappings (notebook.py Line 12636)
# ============================================================

CLASS_TO_IDX: Dict[str, int] = {
    "glioma": 0,
    "meningioma": 1,
    "pituitary": 2,
    "no_tumor": 3,
}

IDX_TO_CLASS: Dict[int, str] = {
    idx: name for name, idx in CLASS_TO_IDX.items()
}

CLASS_NAMES: List[str] = [
    IDX_TO_CLASS[i] for i in range(NUM_CLASSES)
]

# ============================================================
# Hardware & Acceleration (notebook.py Lines 11706-11713, 14999)
# ============================================================

DEVICE: torch.device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

AMP_ENABLED: bool = (DEVICE.type == "cuda")


# ============================================================
# Path Management
# ============================================================

def get_project_root() -> Path:
    """
    Dynamically resolve the NEXERA BrainTumor_2D project root.
    """
    return Path(__file__).resolve().parents[2]


def get_data_root() -> Path:
    """
    Resolve the root directory for datasets.
    Precedence:
      1. Environment variable NEXERA_DATA_ROOT (if defined)
      2. <project_root>/data (if directory exists)
      3. Project root default
    """
    env_root = os.getenv("NEXERA_DATA_ROOT")
    if env_root:
        return Path(env_root).resolve()

    project_root = get_project_root()
    data_dir = project_root / "data"
    if data_dir.exists():
        return data_dir

    return project_root


# ============================================================
# Deterministic Initialization (notebook.py Lines 11662-11697)
# ============================================================

def seed_everything(seed: int = SEED) -> None:
    """
    Set seeds across Python random, NumPy, and PyTorch for exact reproducibility.
    Matches canonical implementation from Phase 3.3.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # Reproducibility-first configuration
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
