"""
NEXERA Brain MRI Diagnostic Assistant (2D)
Phase 12: Causal Tumor-Occlusion Faithfulness
Source of Truth: notebook.py (Phase 12.4, 12.8, 12.12, 12.14, 12.16, 12.17; Lines 50365-52460, 47020-47091)
"""

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from scipy.stats import wilcoxon

# Ensure project root and package directories are in sys.path
_current_file = Path(__file__).resolve()
_nexera_2d_root = _current_file.parent.parent
_project_root = _nexera_2d_root.parent

for _p in [str(_project_root), str(_nexera_2d_root)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from nexera_2d.config.settings import (
        AMP_ENABLED,
        CLASS_NAMES,
        CLASS_TO_IDX,
        DEVICE,
        IDX_TO_CLASS,
        IMAGE_SIZE,
        NUM_CLASSES,
    )
except ImportError:
    from config.settings import (
        AMP_ENABLED,
        CLASS_NAMES,
        CLASS_TO_IDX,
        DEVICE,
        IDX_TO_CLASS,
        IMAGE_SIZE,
        NUM_CLASSES,
    )


# ============================================================
# PHASE 11.5 / 12.6 — Expert-mask loader
# ============================================================
def load_phase11_expert_mask(
    mask_path: Union[str, Path],
    height: int = IMAGE_SIZE,
    width: int = IMAGE_SIZE,
) -> np.ndarray:
    """
    Load and binarize an expert ground-truth mask with nearest-neighbor resampling.
    Source of Truth: notebook.py Phase 11.5 (Lines 47020-47091) and Phase 12.6.

    Args:
        mask_path: Path to mask image file.
        height: Target height (default: 256).
        width: Target width (default: 256).

    Returns:
        Binary numpy array of shape (height, width), uint8 (0 or 1).
    """
    mask_path = Path(str(mask_path))
    if not mask_path.exists():
        raise FileNotFoundError(f"Missing mask: {mask_path}")

    with Image.open(mask_path) as mask_image:
        mask_image = mask_image.convert("L")
        resampling = getattr(Image, "Resampling", Image)
        mask_image = mask_image.resize(
            (width, height),
            resample=resampling.NEAREST,
        )
        mask_array = np.asarray(mask_image, dtype=np.uint8)

    mask_array = (mask_array > 0).astype(np.uint8)
    return mask_array


# Alias for general use
load_expert_mask = load_phase11_expert_mask


# ============================================================
# PHASE 12.4 — Matched background-mask generator
# ============================================================
def build_matched_background_mask(
    tumor_mask: Union[np.ndarray, torch.Tensor],
) -> Tuple[np.ndarray, str]:
    """
    Construct an area-matched background control mask for causal tumor-occlusion.
    Source of Truth: notebook.py Phase 12.4 (Lines 50368-50683).

    Tries to place an exact translated copy of the tumor-mask shape in a non-overlapping
    background location, searching candidate locations ordered by distance from the
    tumor centroid (farthest first).

    If no non-overlapping translation fits, it deterministically falls back to selecting
    the exact equal number of background pixels farthest from the tumor centroid.

    Args:
        tumor_mask: 2D array or tensor containing the binary tumor mask.

    Returns:
        Tuple of (matched_background_mask, method_name) where:
          - matched_background_mask: uint8 2D numpy array (0 or 1)
          - method_name: "translated_exact_shape" or "equal_area_farthest_background"
    """
    if torch.is_tensor(tumor_mask):
        tumor_mask = tumor_mask.detach().cpu().numpy()

    tumor_mask = np.asarray(tumor_mask) > 0

    if tumor_mask.ndim != 2:
        raise ValueError("tumor_mask must be a 2D array.")

    height, width = tumor_mask.shape
    tumor_pixels = int(tumor_mask.sum())

    if tumor_pixels <= 0:
        raise ValueError("Tumor mask must be non-empty.")

    # Extract tumor-mask bounding-box shape
    ys, xs = np.where(tumor_mask)
    y_min = int(ys.min())
    y_max = int(ys.max())
    x_min = int(xs.min())
    x_max = int(xs.max())

    shape_mask = tumor_mask[y_min : y_max + 1, x_min : x_max + 1]
    shape_h, shape_w = shape_mask.shape

    tumor_centroid_y = float(ys.mean())
    tumor_centroid_x = float(xs.mean())

    # Candidate translations: prefer locations far from tumor centroid
    candidates = []
    for top in range(0, height - shape_h + 1):
        center_y = top + (shape_h - 1) / 2.0
        for left in range(0, width - shape_w + 1):
            center_x = left + (shape_w - 1) / 2.0
            distance_squared = (
                (center_y - tumor_centroid_y) ** 2
                + (center_x - tumor_centroid_x) ** 2
            )
            candidates.append((-distance_squared, top, left))

    candidates.sort()

    # Exact translated-shape placement
    for _, top, left in candidates:
        proposed = np.zeros_like(tumor_mask, dtype=bool)
        proposed_region = proposed[top : top + shape_h, left : left + shape_w]
        proposed_region[shape_mask] = True

        overlap = np.logical_and(proposed, tumor_mask).any()

        if not overlap:
            assert int(proposed.sum()) == tumor_pixels
            return (
                proposed.astype(np.uint8),
                "translated_exact_shape",
            )

    # Fallback: exact equal-area background pixels farthest from tumor
    background_coords = np.argwhere(~tumor_mask)

    if len(background_coords) < tumor_pixels:
        raise RuntimeError("Not enough background pixels for matched control.")

    distances = (
        (background_coords[:, 0] - tumor_centroid_y) ** 2
        + (background_coords[:, 1] - tumor_centroid_x) ** 2
    )

    order = np.argsort(distances)[::-1]
    selected_coords = background_coords[order[:tumor_pixels]]

    fallback = np.zeros_like(tumor_mask, dtype=np.uint8)
    fallback[selected_coords[:, 0], selected_coords[:, 1]] = 1

    assert int(fallback.sum()) == tumor_pixels
    assert not np.logical_and(fallback > 0, tumor_mask).any()

    return (
        fallback,
        "equal_area_farthest_background",
    )


# ============================================================
# PHASE 12.8 — Neutral normalized-image occlusion
# ============================================================
def apply_normalized_occlusion(
    image: torch.Tensor,
    binary_mask: Union[np.ndarray, torch.Tensor],
    fill_value: float = 0.0,
) -> torch.Tensor:
    """
    Replace pixels inside binary_mask with neutral fill_value in normalized image space.
    Source of Truth: notebook.py Phase 12.8 (Lines 50892-50979).

    Because ImageNet normalization is used, 0.0 corresponds approximately to
    the ImageNet channel means.

    Args:
        image: 4D tensor (1, C, H, W).
        binary_mask: 2D array or tensor of shape (H, W).
        fill_value: Neutral fill constant (default: 0.0).

    Returns:
        Occluded 4D tensor of shape (1, C, H, W).
    """
    if image.ndim != 4:
        raise ValueError("image must have shape N,C,H,W.")

    if image.shape[0] != 1:
        raise ValueError("Phase 12 expects one MRI at a time.")

    mask = torch.as_tensor(
        binary_mask,
        dtype=torch.bool,
        device=image.device,
    )

    if mask.ndim != 2:
        raise ValueError("binary_mask must be H×W.")

    if tuple(mask.shape) != tuple(image.shape[-2:]):
        raise ValueError("Mask and MRI spatial sizes must match.")

    mask = mask.unsqueeze(0).unsqueeze(0)
    occluded = image.clone()

    occluded = torch.where(
        mask.expand_as(occluded),
        torch.full_like(occluded, float(fill_value)),
        occluded,
    )

    return occluded


# ============================================================
# PHASE 12.16 — Bootstrap mean confidence interval
# ============================================================
def bootstrap_mean_confidence_interval(
    values: Union[List[float], np.ndarray],
    n_bootstrap: int = 10000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Compute non-parametric bootstrap confidence interval for the mean.
    Source of Truth: notebook.py Phase 12.16 (Lines 52183-52304).

    Args:
        values: 1D array-like of numeric values.
        n_bootstrap: Number of bootstrap resamples (default: 10000).
        confidence_level: Nominal confidence level (default: 0.95).
        seed: Random seed for RNG (default: 42).

    Returns:
        Dict containing:
          - "mean": Sample mean
          - "lower": Lower quantile bound
          - "upper": Upper quantile bound
          - "n_bootstrap": Number of iterations
          - "confidence_level": Level used
    """
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        raise ValueError("No valid values for bootstrap.")

    rng = np.random.default_rng(seed)
    n = len(values)

    bootstrap_means = np.empty(n_bootstrap, dtype=np.float64)
    for index in range(n_bootstrap):
        sample = rng.choice(values, size=n, replace=True)
        bootstrap_means[index] = sample.mean()

    alpha = 1.0 - confidence_level
    lower = float(np.quantile(bootstrap_means, alpha / 2.0))
    upper = float(np.quantile(bootstrap_means, 1.0 - alpha / 2.0))

    return {
        "mean": float(values.mean()),
        "lower": lower,
        "upper": upper,
        "n_bootstrap": int(n_bootstrap),
        "confidence_level": float(confidence_level),
    }


# ============================================================
# PHASE 12.12 — Evaluate single causal sample
# ============================================================
def evaluate_causal_sample(
    model: nn.Module,
    image: torch.Tensor,
    tumor_mask: Union[np.ndarray, torch.Tensor],
    target_class: int,
    background_mask: Optional[Union[np.ndarray, torch.Tensor]] = None,
    fill_value: float = 0.0,
    device: Optional[torch.device] = None,
    amp_enabled: bool = AMP_ENABLED,
) -> Dict[str, Any]:
    """
    Evaluate causal tumor-occlusion vs matched background-occlusion for a single MRI.
    Source of Truth: notebook.py Phase 12.12 (Lines 51502-51888).

    Evaluates the 3 input conditions together in a single forward pass:
      1. Original MRI
      2. Tumor-occluded MRI
      3. Matched-background-occluded MRI

    Computes:
      - delta_p_tumor = P_original - P_tumor_occluded
      - delta_p_background = P_original - P_background_occluded
      - faithfulness_margin = delta_p_tumor - delta_p_background
      - decision flips and directionality

    Args:
        model: Trained or initialized model (TrustSegXAI or classifier).
        image: MRI tensor of shape (1, C, H, W) or (C, H, W).
        tumor_mask: Binary tumor mask of shape (H, W).
        target_class: Integer index of target class to measure probability shift for.
        background_mask: Optional matched background mask. If None, generated automatically.
        fill_value: Neutral normalized fill value (default: 0.0).
        device: Device to run evaluation on. Defaults to model parameter device.
        amp_enabled: Whether AMP is active.

    Returns:
        Dict of causal results for this sample.
    """
    target_device = device if device is not None else next(model.parameters()).device
    model.eval()

    if image.ndim == 3:
        image = image.unsqueeze(0)
    if image.ndim != 4 or image.shape[0] != 1:
        raise ValueError("image must have shape (1, C, H, W) or (C, H, W).")

    image = image.to(target_device)

    # Convert masks to numpy for control generation if needed
    if torch.is_tensor(tumor_mask):
        tumor_mask_np = tumor_mask.detach().cpu().numpy().astype(np.uint8)
    else:
        tumor_mask_np = np.asarray(tumor_mask, dtype=np.uint8)

    tumor_mask_np = (tumor_mask_np > 0).astype(np.uint8)

    if background_mask is None:
        background_mask_np, control_method = build_matched_background_mask(tumor_mask_np)
    else:
        if torch.is_tensor(background_mask):
            background_mask_np = background_mask.detach().cpu().numpy().astype(np.uint8)
        else:
            background_mask_np = np.asarray(background_mask, dtype=np.uint8)
        background_mask_np = (background_mask_np > 0).astype(np.uint8)
        control_method = "custom"

    tumor_image = apply_normalized_occlusion(image, tumor_mask_np, fill_value=fill_value)
    background_image = apply_normalized_occlusion(image, background_mask_np, fill_value=fill_value)

    image_stack = torch.cat([image, tumor_image, background_image], dim=0)

    with torch.no_grad():
        with torch.amp.autocast(device_type=target_device.type, enabled=amp_enabled):
            outputs = model(image_stack)

        if isinstance(outputs, dict) and "cls_logits" in outputs:
            logits = outputs["cls_logits"]
        elif torch.is_tensor(outputs):
            logits = outputs
        else:
            raise TypeError(f"Unexpected model outputs format: {type(outputs)}")

        logits_fp32 = logits.float()
        probabilities = torch.softmax(logits_fp32, dim=1)
        predictions = torch.argmax(probabilities, dim=1)

    original_probability = float(probabilities[0, target_class].item())
    tumor_probability = float(probabilities[1, target_class].item())
    background_probability = float(probabilities[2, target_class].item())

    delta_tumor = original_probability - tumor_probability
    delta_background = original_probability - background_probability
    faithfulness_margin = delta_tumor - delta_background

    original_pred = int(predictions[0].item())
    tumor_pred = int(predictions[1].item())
    background_pred = int(predictions[2].item())

    return {
        "target_class_idx": int(target_class),
        "target_class_name": IDX_TO_CLASS.get(int(target_class), str(target_class)),
        "original_pred_idx": original_pred,
        "tumor_occluded_pred_idx": tumor_pred,
        "background_occluded_pred_idx": background_pred,
        "original_target_probability": original_probability,
        "tumor_occluded_target_probability": tumor_probability,
        "background_occluded_target_probability": background_probability,
        "delta_p_tumor": float(delta_tumor),
        "delta_p_background": float(delta_background),
        "faithfulness_margin": float(faithfulness_margin),
        "tumor_greater_than_background": bool(delta_tumor > delta_background),
        "tumor_flip": bool(tumor_pred != target_class),
        "background_flip": bool(background_pred != target_class),
        "tumor_pixels": int(tumor_mask_np.sum()),
        "background_pixels": int(background_mask_np.sum()),
        "control_method": control_method,
        "tumor_mask": tumor_mask_np,
        "background_mask": background_mask_np,
    }


# ============================================================
# PHASE 12.14 / 12.17 — Aggregate causal faithfulness metrics
# ============================================================
def calculate_causal_faithfulness_metrics(
    records: List[Dict[str, Any]],
    n_bootstrap: int = 10000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Compute overall causal faithfulness summary metrics and statistical tests across a cohort.
    Source of Truth: notebook.py Phase 12.14 and 12.17 (Lines 52009-52460).

    Args:
        records: List of per-sample evaluation dictionaries from evaluate_causal_sample.
        n_bootstrap: Bootstrap iterations (default: 10000).
        confidence_level: Bootstrap confidence level (default: 0.95).
        seed: RNG seed for bootstrap (default: 42).

    Returns:
        Dict containing summary statistics, Wilcoxon test results, and bootstrap CI.
    """
    if len(records) == 0:
        raise ValueError("Cannot calculate metrics on an empty records list.")

    n = len(records)
    delta_tumor = np.asarray([r["delta_p_tumor"] for r in records], dtype=np.float64)
    delta_background = np.asarray([r["delta_p_background"] for r in records], dtype=np.float64)
    margins = np.asarray([r["faithfulness_margin"] for r in records], dtype=np.float64)

    tumor_flips = [bool(r["tumor_flip"]) for r in records]
    background_flips = [bool(r["background_flip"]) for r in records]
    tumor_greater = [bool(r["tumor_greater_than_background"]) for r in records]

    # One-sided Wilcoxon signed-rank test (delta_tumor > delta_background)
    if np.allclose(margins, 0.0, atol=1e-12):
        wilcoxon_stat = 0.0
        wilcoxon_p = 1.0
    else:
        wilcox_res = wilcoxon(
            delta_tumor,
            delta_background,
            alternative="greater",
            zero_method="wilcox",
        )
        wilcoxon_stat = float(wilcox_res.statistic)
        wilcoxon_p = float(wilcox_res.pvalue)

    # Bootstrap 95% CI for mean faithfulness margin
    margin_ci = bootstrap_mean_confidence_interval(
        margins,
        n_bootstrap=n_bootstrap,
        confidence_level=confidence_level,
        seed=seed,
    )

    summary = {
        "n": n,
        "mean_delta_p_tumor": float(delta_tumor.mean()),
        "median_delta_p_tumor": float(np.median(delta_tumor)),
        "mean_delta_p_background": float(delta_background.mean()),
        "median_delta_p_background": float(np.median(delta_background)),
        "mean_faithfulness_margin": float(margins.mean()),
        "median_faithfulness_margin": float(np.median(margins)),
        "tumor_greater_than_background": float(np.mean(tumor_greater)),
        "tumor_flip_rate": float(np.mean(tumor_flips)),
        "background_flip_rate": float(np.mean(background_flips)),
        "wilcoxon_statistic": wilcoxon_stat,
        "wilcoxon_p_value": wilcoxon_p,
        "bootstrap_margin_ci": margin_ci,
    }

    return summary


# ============================================================
# PHASE 12.18 — Group summary helper (class-wise / plane-wise)
# ============================================================
def summarize_causal_group(
    records: List[Dict[str, Any]],
    group_key: str,
    group_val: Any,
) -> Dict[str, Any]:
    """
    Summarize causal results for a specific subset (e.g., class or plane).
    Source of Truth: notebook.py Phase 12.18 (Lines 52512-52572).
    """
    matching = [r for r in records if r.get(group_key) == group_val]
    if len(matching) == 0:
        return {group_key: group_val, "n": 0}

    dt = np.asarray([r["delta_p_tumor"] for r in matching], dtype=np.float64)
    db = np.asarray([r["delta_p_background"] for r in matching], dtype=np.float64)
    fm = np.asarray([r["faithfulness_margin"] for r in matching], dtype=np.float64)

    return {
        group_key: group_val,
        "n": len(matching),
        "mean_delta_p_tumor": float(dt.mean()),
        "mean_delta_p_background": float(db.mean()),
        "mean_faithfulness_margin": float(fm.mean()),
        "tumor_greater_than_background": float(np.mean([r["tumor_greater_than_background"] for r in matching])),
        "tumor_flip_rate": float(np.mean([r["tumor_flip"] for r in matching])),
        "background_flip_rate": float(np.mean([r["background_flip"] for r in matching])),
    }
