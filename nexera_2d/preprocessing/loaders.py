"""
NEXERA Brain MRI Diagnostic Assistant (2D)
File Discovery, Path Utilities, and Dataset Loaders
Source of Truth: notebook.py (Phase 1.3-1.8, Phase 2.3, Phase 2.8, Phase 2.32B, Phase 10.3)
"""

import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple, Union

import pandas as pd

from nexera_2d.config.settings import get_data_root, get_project_root

# ============================================================
# Supported Image Extensions (notebook.py Lines 795-802)
# ============================================================

SUPPORTED_IMAGE_EXTENSIONS: Set[str] = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
}

# ============================================================
# Path Normalization & Resolution (notebook.py Lines 41215-41263)
# ============================================================

def normalize_windows_path(value: Union[str, Path]) -> str:
    """
    Normalize path casing and separators for consistent Windows and POSIX keys.
    Canonical implementation from Phase 10.3.
    """
    return os.path.normcase(os.path.normpath(str(value)))


def resolve_existing_path(value: Union[str, Path]) -> Path:
    """
    Resolve a path to an existing absolute Path object.
    Checks direct path, project root, and data root.
    Canonical implementation from Phase 10.3 with dynamic NEXERA root resolution.
    """
    p = Path(str(value))
    candidates = [p]

    if not p.is_absolute():
        candidates.append(get_project_root() / p)
        candidates.append(get_data_root() / p)

    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()

    raise FileNotFoundError(f"Cannot resolve path: {value}")


# ============================================================
# Image File Discovery (notebook.py Lines 805-838, 2621-2647)
# ============================================================

def list_image_files(
    root: Union[str, Path],
    supported_extensions: Optional[Set[str]] = None,
) -> List[Path]:
    """
    Recursively discover all supported image files under a directory.
    Returns deterministic alphabetically sorted list of Paths.
    Canonical implementation from Phase 2.3 with defensive directory check.
    """
    root_path = Path(root)
    if not root_path.exists():
        return []

    if supported_extensions is None:
        supported_extensions = SUPPORTED_IMAGE_EXTENSIONS
    else:
        supported_extensions = {ext.lower() for ext in supported_extensions}

    files = [
        path
        for path in root_path.rglob("*")
        if path.is_file() and path.suffix.lower() in supported_extensions
    ]

    return sorted(files, key=lambda p: str(p).lower())


def count_images(
    root: Union[str, Path],
    supported_extensions: Optional[Set[str]] = None,
) -> int:
    """
    Count total supported image files under root.
    """
    return len(list_image_files(root, supported_extensions=supported_extensions))


# ============================================================
# Split & Class Folder Discovery (notebook.py Lines 853-912, 1021-1049, 1399-1450)
# ============================================================

def find_split_directory(
    root: Union[str, Path],
    candidate_names: Iterable[str],
) -> Optional[Path]:
    """
    Locate train/test/val split directory under root.
    Prefers direct children first, falls back to shallowest recursive match.
    Matches Phase 1.4.
    """
    root_path = Path(root)
    if not root_path.exists():
        return None

    candidate_set = {name.lower() for name in candidate_names}

    # Direct children first
    for child in root_path.iterdir():
        if child.is_dir() and child.name.lower() in candidate_set:
            return child.resolve()

    # Recursive search fallback
    matches = [
        p.resolve()
        for p in root_path.rglob("*")
        if p.is_dir() and p.name.lower() in candidate_set
    ]

    if not matches:
        return None

    matches.sort(key=lambda p: (len(p.parts), str(p).lower()))
    return matches[0]


def find_class_folders(split_dir: Union[str, Path]) -> Dict[str, Path]:
    """
    Discover class subdirectories containing images inside a split directory.
    Returns mapping: class_folder_name -> resolved_folder_path.
    Matches Phase 1.5.
    """
    split_path = Path(split_dir)
    if not split_path.exists():
        return {}

    output: Dict[str, Path] = {}
    for child in sorted(split_path.iterdir(), key=lambda p: p.name.lower()):
        if not child.is_dir():
            continue
        if count_images(child) > 0:
            output[child.name] = child.resolve()

    return output


def find_named_image_folder(
    root: Union[str, Path],
    candidates: Iterable[str],
) -> Optional[Path]:
    """
    Detect segmentation image or mask folder under root matching candidate names.
    Prefers direct children, falls back to shallowest recursive folder with images.
    Matches Phase 1.8.
    """
    root_path = Path(root)
    if not root_path.exists():
        return None

    candidate_set = {name.lower() for name in candidates}

    # Direct children first
    for child in root_path.iterdir():
        if child.is_dir() and child.name.lower() in candidate_set and count_images(child) > 0:
            return child.resolve()

    # Recursive fallback
    matches = [
        p.resolve()
        for p in root_path.rglob("*")
        if p.is_dir() and p.name.lower() in candidate_set and count_images(p) > 0
    ]

    if not matches:
        return None

    matches.sort(key=lambda p: (len(p.parts), str(p).lower()))
    return matches[0]


# ============================================================
# Class Normalization (notebook.py Lines 2651-2703)
# ============================================================

def normalize_class_name(name: str) -> str:
    """
    Normalize dataset class folder names to canonical diagnostic categories:
    glioma, meningioma, pituitary, no_tumor.
    Canonical implementation from Phase 2.3.
    """
    text = str(name).strip().lower()
    text = re.sub(r"[\s\-]+", "_", text)

    if "glioma" in text:
        return "glioma"

    if "meningioma" in text:
        return "meningioma"

    if "pituitary" in text:
        return "pituitary"

    no_tumor_aliases = [
        "no_tumor",
        "notumor",
        "no_tumour",
        "notumour",
        "normal",
        "healthy",
    ]

    if any(alias in text for alias in no_tumor_aliases):
        return "no_tumor"

    return text


# ============================================================
# Anatomical MRI Plane Parser (notebook.py Lines 8987-9082)
# ============================================================

def infer_plane_from_text(value: Union[str, Path]) -> str:
    """
    Infer MRI anatomical plane from BRISC2025 filename or path.
    Supports BRISC abbreviations (ax -> axial, co/cor -> coronal, sa/sag/sagi -> sagittal)
    as well as full anatomical names.
    Canonical implementation from Phase 2.32B with word-boundary normalization.
    """
    text = str(value).strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = "_" + text.strip("_") + "_"

    # Axial
    axial_tokens = ["_ax_", "_axial_"]
    if any(token in text for token in axial_tokens):
        return "axial"

    # Coronal
    coronal_tokens = ["_co_", "_cor_", "_coronal_"]
    if any(token in text for token in coronal_tokens):
        return "coronal"

    # Sagittal
    sagittal_tokens = ["_sa_", "_sag_", "_sagi_", "_sagittal_"]
    if any(token in text for token in sagittal_tokens):
        return "sagittal"

    return "unknown"


# ============================================================
# Segmentation Image-Mask Pairing (notebook.py Lines 2707-2764, 3988-4129)
# ============================================================

def make_pair_key(filename: Union[str, Path]) -> str:
    """
    Create a comparable key for segmentation image and mask filenames
    by stripping extraneous tokens (mask, image, seg, annotation, etc.).
    Matches Phase 2.3.
    """
    stem = Path(str(filename)).stem.lower()
    stem = re.sub(r"[^a-z0-9]+", "_", stem)

    removable_tokens = {
        "image",
        "images",
        "img",
        "mask",
        "masks",
        "seg",
        "segmentation",
        "label",
        "labels",
        "annotation",
        "annotations",
        "mri",
    }

    tokens = [
        token
        for token in stem.split("_")
        if token and token not in removable_tokens
    ]

    return "".join(tokens)


def pair_segmentation_files(
    image_directory: Union[str, Path],
    mask_directory: Union[str, Path],
    split_name: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Pair segmentation images with their corresponding mask files based on make_pair_key.
    Returns:
        pairs_df: DataFrame of successfully 1-to-1 paired files.
        problems_df: DataFrame of missing or ambiguous pairings.
    Matches Phase 2.8.
    """
    image_files = list_image_files(image_directory)
    mask_files = list_image_files(mask_directory)

    image_key_map = defaultdict(list)
    mask_key_map = defaultdict(list)

    for img_p in image_files:
        image_key_map[make_pair_key(img_p.name)].append(img_p)

    for msk_p in mask_files:
        mask_key_map[make_pair_key(msk_p.name)].append(msk_p)

    all_keys = sorted(set(image_key_map.keys()) | set(mask_key_map.keys()))

    pairs = []
    problems = []

    for key in all_keys:
        images = image_key_map.get(key, [])
        masks = mask_key_map.get(key, [])

        if len(images) == 1 and len(masks) == 1:
            pairs.append({
                "split": split_name,
                "pair_key": key,
                "image_path": str(images[0].resolve()),
                "mask_path": str(masks[0].resolve()),
            })
        else:
            problems.append({
                "split": split_name,
                "pair_key": key,
                "image_count": len(images),
                "mask_count": len(masks),
                "images": " | ".join(str(p) for p in images),
                "masks": " | ".join(str(p) for p in masks),
            })

    return pd.DataFrame(pairs), pd.DataFrame(problems)
