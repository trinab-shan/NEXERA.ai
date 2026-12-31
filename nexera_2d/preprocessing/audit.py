"""
NEXERA Brain MRI Diagnostic Assistant (2D)
Dataset Integrity, Hashing, and Split Auditing
Source of Truth: notebook.py (Phase 2.4-2.13, Phase 2.22, Phase 10.3)
"""

import hashlib
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple, Union

import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from tqdm.auto import tqdm

from nexera_2d.config.settings import CLASS_TO_IDX, get_project_root
from nexera_2d.preprocessing.loaders import (
    infer_plane_from_text,
    list_image_files,
    make_pair_key,
    normalize_class_name,
    resolve_existing_path,
)

# ============================================================
# Cryptographic File Hashing (notebook.py Lines 41266-41302)
# ============================================================

def sha256_file(
    path: Union[str, Path],
    chunk_size: int = 1024 * 1024,
) -> str:
    """
    Calculate SHA-256 digest of a file for exact duplicate and leakage detection.
    Canonical implementation from Phase 10.3 (replaces earlier definitions at lines 2838, 3271).
    Dynamically resolves relative paths and processes file in configurable binary chunks.
    """
    resolved_path = resolve_existing_path(path)
    digest = hashlib.sha256()

    with open(resolved_path, "rb") as file:
        while True:
            chunk = file.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)

    return digest.hexdigest()


# ============================================================
# Perceptual Hashing (notebook.py Lines 3305-3327, 3457-3474)
# ============================================================

def calculate_phash(
    path: Union[str, Path],
    hash_size: int = 8,
) -> str:
    """
    Calculate 64-bit perceptual hash (pHash) on grayscale representation of an image.
    Canonical implementation from Phase 2.7 (lines 3305-3327).
    """
    resolved_path = resolve_existing_path(path)
    with Image.open(resolved_path) as image:
        image = image.convert("L")
        return str(imagehash.phash(image, hash_size=hash_size))


def phash_to_int(hash_string: str) -> int:
    """
    Convert hexadecimal pHash string to integer for bitwise operations.
    Canonical implementation from Phase 2.7 (lines 3457-3465).
    """
    return int(hash_string, 16)


def phash_distance(hash_a: str, hash_b: str) -> int:
    """
    Compute Hamming distance between two perceptual hashes via bitwise XOR.
    Canonical implementation from Phase 2.7 (lines 3466-3474).
    """
    return (phash_to_int(hash_a) ^ phash_to_int(hash_b)).bit_count()


# ============================================================
# Image Integrity & Metadata Inspection (notebook.py Lines 3328-3456)
# ============================================================

def inspect_image(path: Union[str, Path]) -> Dict[str, Any]:
    """
    Validate image file integrity and extract dimensions, channels, mode,
    format, file size, SHA256 digest, and pHash.
    Canonical implementation from Phase 2.7 (lines 3328-3456).
    """
    path = Path(path)
    output: Dict[str, Any] = {
        "valid": False,
        "error": "",
        "width": np.nan,
        "height": np.nan,
        "channels": np.nan,
        "mode": "",
        "format": "",
        "file_size_bytes": np.nan,
        "sha256": "",
        "phash": "",
    }

    try:
        # Integrity verification
        with Image.open(path) as image:
            image.verify()

        # Reopen after verify() to load metadata and image bands
        with Image.open(path) as image:
            image.load()
            width, height = image.size
            channels = len(image.getbands())
            mode = image.mode
            image_format = image.format if image.format else path.suffix

        output.update({
            "valid": True,
            "width": int(width),
            "height": int(height),
            "channels": int(channels),
            "mode": str(mode),
            "format": str(image_format),
            "file_size_bytes": int(path.stat().st_size),
            "sha256": sha256_file(path),
            "phash": calculate_phash(path),
        })

    except Exception as error:
        output["error"] = repr(error)

    return output


# ============================================================
# Classification Split Audit (notebook.py Lines 3487-3605)
# ============================================================

def audit_classification_split(
    split_directory: Union[str, Path],
    split_name: str,
    show_progress: bool = False,
) -> pd.DataFrame:
    """
    Audit all class subdirectories in a classification split directory.
    Extracts image properties, hashes, pair keys, and anatomical planes.
    Canonical implementation from Phase 2.7 (lines 3487-3605).
    """
    split_dir = Path(split_directory)
    records: List[Dict[str, Any]] = []

    class_directories = [path for path in split_dir.iterdir() if path.is_dir()]
    class_directories = sorted(class_directories, key=lambda p: p.name.lower())

    audit_items: List[Tuple[str, Path]] = []
    for class_directory in class_directories:
        class_name = normalize_class_name(class_directory.name)
        assert class_name in CLASS_TO_IDX, (
            f"Unexpected class folder: {class_directory.name}"
        )
        for image_path in list_image_files(class_directory):
            audit_items.append((class_name, image_path))

    project_root = get_project_root()
    iterator = tqdm(audit_items, desc=f"Auditing classification {split_name}") if show_progress else audit_items

    for class_name, image_path in iterator:
        image_info = inspect_image(image_path)
        resolved_path = image_path.resolve()

        try:
            relative_path = str(resolved_path.relative_to(project_root))
        except ValueError:
            relative_path = str(resolved_path)

        record: Dict[str, Any] = {
            "task": "classification",
            "split": split_name,
            "class_name": class_name,
            "class_idx": CLASS_TO_IDX[class_name],
            "filename": image_path.name,
            "stem": image_path.stem,
            "pair_key": make_pair_key(image_path.name),
            "extension": image_path.suffix.lower(),
            "path": str(resolved_path),
            "relative_path": relative_path,
            "plane": infer_plane_from_text(image_path),
        }
        record.update(image_info)
        records.append(record)

    return pd.DataFrame(records)


# ============================================================
# Expert Mask Inspection & Audit (notebook.py Lines 4280-4490)
# ============================================================

def inspect_expert_mask(
    image_path: Union[str, Path],
    mask_path: Union[str, Path],
) -> Dict[str, Any]:
    """
    Audit paired MRI image and expert segmentation mask.
    Verifies dimensional matching, binary mask distribution, and SHA256 digests.
    Modularized from Phase 2.9 (lines 4280-4490).
    """
    img_p = Path(image_path)
    msk_p = Path(mask_path)

    record: Dict[str, Any] = {
        "image_path": str(img_p),
        "mask_path": str(msk_p),
        "image_valid": False,
        "mask_valid": False,
        "image_width": np.nan,
        "image_height": np.nan,
        "mask_width": np.nan,
        "mask_height": np.nan,
        "size_match": False,
        "mask_empty": True,
        "tumor_pixels": np.nan,
        "total_pixels": np.nan,
        "tumor_area_ratio": np.nan,
        "mask_min": np.nan,
        "mask_max": np.nan,
        "mask_unique_values": np.nan,
        "image_sha256": "",
        "mask_sha256": "",
        "error": "",
    }

    try:
        # MRI load
        with Image.open(img_p) as image:
            image.load()
            image_width, image_height = image.size

        # Expert mask load
        with Image.open(msk_p) as mask:
            mask = mask.convert("L")
            mask_array = np.asarray(mask)
            mask_width, mask_height = mask.size

        binary_mask = (mask_array > 0)
        tumor_pixels = int(binary_mask.sum())
        total_pixels = int(binary_mask.size)
        tumor_area_ratio = float(tumor_pixels / total_pixels) if total_pixels > 0 else 0.0

        record.update({
            "image_valid": True,
            "mask_valid": True,
            "image_width": int(image_width),
            "image_height": int(image_height),
            "mask_width": int(mask_width),
            "mask_height": int(mask_height),
            "size_match": (image_width == mask_width and image_height == mask_height),
            "mask_empty": (tumor_pixels == 0),
            "tumor_pixels": tumor_pixels,
            "total_pixels": total_pixels,
            "tumor_area_ratio": tumor_area_ratio,
            "mask_min": int(mask_array.min()),
            "mask_max": int(mask_array.max()),
            "mask_unique_values": int(len(np.unique(mask_array))),
            "image_sha256": sha256_file(img_p),
            "mask_sha256": sha256_file(msk_p),
        })

    except Exception as error:
        record["error"] = repr(error)

    return record


def audit_segmentation_pairs(
    pairs_df: pd.DataFrame,
    show_progress: bool = False,
) -> pd.DataFrame:
    """
    Audit all pairs in a segmentation pairs DataFrame produced by pair_segmentation_files.
    Matches Phase 2.9.
    """
    records: List[Dict[str, Any]] = []
    rows = pairs_df.itertuples(index=False)
    iterator = tqdm(rows, total=len(pairs_df), desc="Auditing expert masks") if show_progress else rows

    for row in iterator:
        info = inspect_expert_mask(row.image_path, row.mask_path)
        base_record = {
            "split": getattr(row, "split", ""),
            "pair_key": getattr(row, "pair_key", ""),
        }
        base_record.update(info)
        records.append(base_record)

    return pd.DataFrame(records)


# ============================================================
# Mask-to-Classification Alignment (notebook.py Lines 4620-4810)
# ============================================================

def map_expert_masks_to_classification(
    classification_df: pd.DataFrame,
    segmentation_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Align expert segmentation records with classification MRI images.
    Uses (split, image_sha256) matching with pair_key disambiguation and fallback.
    Matches Phase 2.10.
    """
    classification_sha_lookup = defaultdict(list)
    classification_key_lookup = defaultdict(list)

    for idx, row in classification_df.iterrows():
        classification_sha_lookup[(row["split"], row["sha256"])].append(idx)
        classification_key_lookup[(row["split"], row["pair_key"])].append(idx)

    mapping_records = []
    for segmentation_index, row in segmentation_df.iterrows():
        split_name = row["split"]
        image_hash = row["image_sha256"]
        pair_key = row["pair_key"]

        candidates = classification_sha_lookup.get((split_name, image_hash), [])
        mapping_method = "sha256"

        # Disambiguate multiple exact duplicate images using pair_key
        if len(candidates) > 1:
            candidates_by_key = [
                idx for idx in candidates
                if classification_df.loc[idx, "pair_key"] == pair_key
            ]
            if len(candidates_by_key) == 1:
                candidates = candidates_by_key

        # Fallback if image bytes differ but filename identity matches
        if len(candidates) == 0:
            candidates = classification_key_lookup.get((split_name, pair_key), [])
            mapping_method = "pair_key"

        if len(candidates) == 1:
            classification_index = candidates[0]
            status = "matched"
        elif len(candidates) == 0:
            classification_index = None
            status = "unmatched"
        else:
            classification_index = None
            status = "ambiguous"

        mapping_records.append({
            "segmentation_index": segmentation_index,
            "classification_index": classification_index,
            "split": split_name,
            "pair_key": pair_key,
            "mapping_method": mapping_method,
            "status": status,
        })

    return pd.DataFrame(mapping_records)


# ============================================================
# Master Metadata Construction (notebook.py Lines 4930-5100)
# ============================================================

def build_master_metadata(
    classification_df: pd.DataFrame,
    expert_mapping_df: pd.DataFrame,
    segmentation_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Merge classification metadata with expert mask mappings to produce
    the unified master metadata with exact supervision policies.
    Matches Phase 2.11.
    """
    master_df = classification_df.copy()
    master_df["has_expert_mask"] = False
    master_df["expert_mask_path"] = ""
    master_df["mask_source"] = "missing"

    for mapping in expert_mapping_df.itertuples(index=False):
        if mapping.status != "matched":
            continue
        classification_index = int(mapping.classification_index)
        segmentation_index = int(mapping.segmentation_index)
        mask_path = segmentation_df.loc[segmentation_index, "mask_path"]

        master_df.loc[classification_index, "has_expert_mask"] = True
        master_df.loc[classification_index, "expert_mask_path"] = mask_path
        master_df.loc[classification_index, "mask_source"] = "expert"

    # No-Tumor images dynamically receive zero-mask supervision
    no_tumor_without_expert = (
        (master_df["class_name"] == "no_tumor") & (~master_df["has_expert_mask"])
    )
    master_df.loc[no_tumor_without_expert, "mask_source"] = "derived_zero"

    # Valid segmentation supervision indicator
    master_df["seg_target_valid"] = (
        master_df["has_expert_mask"] | (master_df["class_name"] == "no_tumor")
    )

    return master_df


# ============================================================
# Exact Leakage & Deduplication (notebook.py Lines 5320-5680)
# ============================================================

def find_exact_leakage(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    hash_col: str = "sha256",
) -> Set[str]:
    """
    Identify shared exact cryptographic hashes between train and test splits.
    Matches Phase 2.13A.
    """
    train_hashes = set(train_df[hash_col].dropna())
    test_hashes = set(test_df[hash_col].dropna())
    return train_hashes & test_hashes


def build_clean_development_pool(
    official_train_df: pd.DataFrame,
    leaking_hashes: Optional[Iterable[str]] = None,
) -> pd.DataFrame:
    """
    Exclude leaking test hashes and retain exactly one representative per unique
    hash inside the training pool to produce the leakage-safe development cohort.
    Canonical implementation from Phase 2.13D (lines 5620-5680).
    """
    df = official_train_df.copy()
    if leaking_hashes:
        leak_set = set(leaking_hashes)
        df = df[~df["sha256"].isin(leak_set)].copy()

    # Sort deterministically and deduplicate
    clean_df = (
        df.sort_values(["class_name", "path"])
        .drop_duplicates(subset=["sha256"], keep="first")
        .reset_index(drop=True)
    )
    return clean_df


# ============================================================
# Perceptual Hash Candidate Finder (notebook.py Lines 6561-6649)
# ============================================================

def find_phash_candidates(
    records_a: List[Tuple[Any, int, str, str]],
    records_b: List[Tuple[Any, int, str, str]],
    max_distance: int,
    show_progress: bool = False,
) -> pd.DataFrame:
    """
    Compare two pHash record collections to identify potential near-duplicates.
    Each record format: (index, phash_integer, class_name, path)
    Canonical implementation from Phase 2.22 (lines 6561-6649).
    """
    candidates = []
    iterator = tqdm(records_a, desc="pHash comparison") if show_progress else records_a

    for index_a, hash_a, class_a, path_a in iterator:
        for index_b, hash_b, class_b, path_b in records_b:
            distance = (hash_a ^ hash_b).bit_count()
            if distance <= max_distance:
                candidates.append({
                    "index_a": index_a,
                    "index_b": index_b,
                    "distance": distance,
                    "class_a": class_a,
                    "class_b": class_b,
                    "same_class": (class_a == class_b),
                    "path_a": path_a,
                    "path_b": path_b,
                })

    return pd.DataFrame(candidates)
