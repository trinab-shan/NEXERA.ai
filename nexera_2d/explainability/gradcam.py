"""
NEXERA Brain MRI Diagnostic Assistant (2D)
Grad-CAM++ Anatomical Localization
Source of Truth: notebook.py (Phase 11.7, Phase 11.10; Lines 47580-48010, 48240-48440)
"""

import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure project root and package directories are in sys.path for both module and script runs
_current_file = Path(__file__).resolve()
_nexera_2d_root = _current_file.parent.parent
_project_root = _nexera_2d_root.parent

for _p in [str(_project_root), str(_nexera_2d_root)]:
    if _p not in sys.path:
        sys.path.insert(0, _p)


# ============================================================
# PHASE 11.7 — TrustSeg Grad-CAM++ implementation
# ============================================================
class TrustSegGradCAMPlusPlus:
    """
    Grad-CAM++ post-hoc visual explanation engine for TrustSeg-XAI.
    Matches notebook.py Phase 11.7.

    Captures the deepest feature map from the shared ConvNeXt encoder (f4),
    computes 1st, 2nd, and 3rd order gradients for weighted activation summation,
    applies ReLU rectification, bilinear interpolation, and per-image min-max normalization.
    """

    def __init__(
        self,
        model: nn.Module,
        eps: float = 1e-8,
    ):
        self.model = model
        self.eps = eps
        self.activations: Optional[torch.Tensor] = None
        self.hook_handle: Optional[torch.utils.hooks.RemovableHandle] = None

        if not hasattr(self.model, "encoder"):
            raise AttributeError("Model must have an 'encoder' module attribute.")

        # Capture the deepest feature returned by the shared ConvNeXt encoder
        self.hook_handle = self.model.encoder.register_forward_hook(self._encoder_hook)

    def _encoder_hook(
        self,
        module: nn.Module,
        inputs: Tuple[Any, ...],
        output: Union[list, tuple, torch.Tensor],
    ) -> None:
        if not isinstance(output, (list, tuple)):
            raise RuntimeError("Encoder output must be a feature list.")

        if len(output) < 1:
            raise RuntimeError("Encoder returned no feature maps.")

        activation = output[-1]

        if activation.ndim != 4:
            raise RuntimeError("Deepest encoder feature must be NCHW.")

        activation.retain_grad()
        self.activations = activation

    def generate(
        self,
        image: torch.Tensor,
        target_class: int,
    ) -> Dict[str, Any]:
        """
        Generate a normalized Grad-CAM++ heatmap for the specified target class.
        Image must have shape (1, C, H, W).
        """
        if image.ndim != 4:
            raise ValueError("Image must have shape N,C,H,W.")

        if image.shape[0] != 1:
            raise ValueError("Grad-CAM++ evaluation uses batch size 1.")

        target_class = int(target_class)
        if target_class not in (0, 1, 2, 3):
            raise ValueError(f"Invalid class: {target_class}")

        self.model.zero_grad(set_to_none=True)
        self.activations = None

        # Grad-CAM++ deliberately uses full float32 rather than autocast
        outputs = self.model(image)
        logits = outputs["cls_logits"]

        probabilities = torch.softmax(logits.detach().float(), dim=1)
        forward_prediction = int(torch.argmax(probabilities, dim=1).item())

        target_score = logits[0, target_class]
        target_score.backward()

        if self.activations is None:
            raise RuntimeError("Encoder activation hook did not fire.")

        if self.activations.grad is None:
            raise RuntimeError("No gradient captured for encoder feature.")

        activations = self.activations.detach().float()
        gradients = self.activations.grad.detach().float()

        # ----------------------------------------------------
        # Grad-CAM++ weighting (1st, 2nd, and 3rd order gradients)
        # ----------------------------------------------------
        gradients_squared = gradients.pow(2)
        gradients_cubed = gradients_squared * gradients
        activation_sum = activations.sum(dim=(2, 3), keepdim=True)

        denominator = 2.0 * gradients_squared + activation_sum * gradients_cubed

        alphas = torch.where(
            torch.abs(denominator) > self.eps,
            gradients_squared / denominator,
            torch.zeros_like(gradients_squared),
        )

        alphas = torch.nan_to_num(alphas, nan=0.0, posinf=0.0, neginf=0.0)

        positive_gradients = F.relu(gradients)

        weights = (alphas * positive_gradients).sum(dim=(2, 3), keepdim=True)

        cam = F.relu((weights * activations).sum(dim=1, keepdim=True))

        cam = F.interpolate(
            cam,
            size=image.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        # ----------------------------------------------------
        # Per-image min-max normalization
        # ----------------------------------------------------
        cam_min = cam.amin(dim=(2, 3), keepdim=True)
        cam_max = cam.amax(dim=(2, 3), keepdim=True)
        cam_range = cam_max - cam_min

        cam = torch.where(
            cam_range > self.eps,
            (cam - cam_min) / cam_range,
            torch.zeros_like(cam),
        )

        cam = torch.nan_to_num(cam, nan=0.0, posinf=1.0, neginf=0.0)

        return {
            "cam": cam[0, 0].detach().cpu().numpy().astype(np.float32),
            "probabilities": probabilities[0].cpu().numpy().astype(np.float64),
            "forward_prediction": forward_prediction,
            "target_score": float(target_score.detach().item()),
        }

    def close(self) -> None:
        """Remove the forward hook."""
        if self.hook_handle is not None:
            self.hook_handle.remove()
            self.hook_handle = None

    def __enter__(self) -> "TrustSegGradCAMPlusPlus":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


# ============================================================
# PHASE 11.10 — Grad-CAM++ localization metrics
# ============================================================
def calculate_gradcam_localization_metrics(
    cam: Union[np.ndarray, torch.Tensor],
    expert_mask: Union[np.ndarray, torch.Tensor],
    threshold: float = 0.5,
    eps: float = 1e-12,
) -> Dict[str, Any]:
    """
    Compute quantitative anatomical localization metrics between a continuous CAM
    and an expert ground truth binary mask.
    Matches notebook.py Phase 11.10.

    Metrics:
    - xai_dice: Dice overlap between binarized CAM and expert mask.
    - xai_iou: IoU overlap between binarized CAM and expert mask.
    - pointing_game: 1.0 if the peak CAM pixel falls inside the expert mask, 0.0 otherwise.
    - tumor_saliency_fraction: Fraction of total CAM energy inside the tumor mask.
    - cam_area_ratio: Proportion of image covered by binarized CAM.
    - degenerate_cam: True if CAM has no variation / peak <= eps.
    """
    if isinstance(cam, torch.Tensor):
        cam = cam.detach().cpu().numpy()
    if isinstance(expert_mask, torch.Tensor):
        expert_mask = expert_mask.detach().cpu().numpy()

    cam = np.asarray(cam, dtype=np.float64)
    expert_mask = np.asarray(expert_mask) > 0

    assert cam.shape == expert_mask.shape, (
        f"Shape mismatch: CAM {cam.shape} vs expert_mask {expert_mask.shape}"
    )
    assert np.isfinite(cam).all(), "CAM contains non-finite values."

    cam_binary = cam >= threshold

    intersection = np.logical_and(cam_binary, expert_mask).sum()
    cam_pixels = cam_binary.sum()
    tumor_pixels = expert_mask.sum()
    dice_denominator = cam_pixels + tumor_pixels
    union = np.logical_or(cam_binary, expert_mask).sum()

    dice = (2.0 * intersection) / dice_denominator if dice_denominator > 0 else 1.0
    iou = intersection / union if union > 0 else 1.0

    total_saliency = float(cam.sum())
    tumor_saliency = float(cam[expert_mask].sum())

    tumor_saliency_fraction = (
        tumor_saliency / total_saliency if total_saliency > eps else 0.0
    )

    degenerate_cam = bool(float(cam.max()) <= eps)

    if degenerate_cam:
        pointing_game = 0.0
    else:
        peak_flat_index = int(np.argmax(cam))
        peak_position = np.unravel_index(peak_flat_index, cam.shape)
        pointing_game = float(expert_mask[peak_position])

    cam_area_ratio = float(cam_binary.mean())

    return {
        "xai_dice": float(dice),
        "xai_iou": float(iou),
        "pointing_game": float(pointing_game),
        "tumor_saliency_fraction": float(tumor_saliency_fraction),
        "cam_area_ratio": cam_area_ratio,
        "degenerate_cam": degenerate_cam,
    }
