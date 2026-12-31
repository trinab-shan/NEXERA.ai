"""
NEXERA Brain MRI Diagnostic Assistant (2D)
Inference Engine and Unified Predictor
Source of Truth: notebook.py (Phases 4B, 5, 6, 7, 8, 9; Lines 16354-16470, 37556-37900, 38150-38400)
"""

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

# Ensure project root and package directories are in sys.path for both module and script runs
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
    from nexera_2d.models.classification import (
        build_convnext_tiny,
        build_efficientnet_b0,
    )
    from nexera_2d.models.segmentation import (
        build_unet_resnet34,
        build_unetplusplus_resnet34,
    )
    from nexera_2d.models.trustseg import (
        TrustSegXAI,
        build_trustseg_xai,
    )
    from nexera_2d.preprocessing.transforms import JointMRITransform
except (ImportError, ModuleNotFoundError):
    from config.settings import (
        AMP_ENABLED,
        CLASS_NAMES,
        CLASS_TO_IDX,
        DEVICE,
        IDX_TO_CLASS,
        IMAGE_SIZE,
        NUM_CLASSES,
    )
    from models.classification import (
        build_convnext_tiny,
        build_efficientnet_b0,
    )
    from models.segmentation import (
        build_unet_resnet34,
        build_unetplusplus_resnet34,
    )
    from models.trustseg import (
        TrustSegXAI,
        build_trustseg_xai,
    )
    from preprocessing.transforms import JointMRITransform

# ============================================================
# Canonical Constants from notebook.py (Phase 4.17, Phase 9.1)
# ============================================================
SEGMENTATION_THRESHOLD: float = 0.50

SUPPORTED_MODELS = {
    "trustseg_xai": build_trustseg_xai,
    "efficientnet_b0": build_efficientnet_b0,
    "convnext_tiny": build_convnext_tiny,
    "unet_resnet34": build_unet_resnet34,
    "unetplusplus_resnet34": build_unetplusplus_resnet34,
}

MODEL_TASKS = {
    "trustseg_xai": "multitask",
    "efficientnet_b0": "classification",
    "convnext_tiny": "classification",
    "unet_resnet34": "segmentation",
    "unetplusplus_resnet34": "segmentation",
}


# ============================================================
# Model Loading & Builder
# ============================================================
def build_model(
    model_name: str,
    checkpoint_path: Optional[Union[str, Path]] = None,
    device: Optional[torch.device] = None,
) -> nn.Module:
    """
    Instantiate one of the 5 canonical architectures and optionally load weights
    from an explicitly provided checkpoint file.

    Does NOT invent or substitute missing checkpoints.
    """
    model_name_clean = model_name.strip().lower()
    if model_name_clean not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unsupported model '{model_name}'. Choose from: {list(SUPPORTED_MODELS.keys())}"
        )

    target_device = device if device is not None else DEVICE
    model = SUPPORTED_MODELS[model_name_clean]()
    model = model.to(target_device)

    if checkpoint_path is not None:
        path = Path(checkpoint_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(
                f"Checkpoint file not found: {path}. "
                "Per migration rules, missing checkpoints will not be substituted."
            )
        checkpoint = torch.load(path, map_location=target_device, weights_only=False)
        state_dict = (
            checkpoint["model_state_dict"]
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
            else checkpoint
        )
        model.load_state_dict(state_dict)

    model.eval()
    return model


# ============================================================
# Preprocessing for Inference
# ============================================================
def preprocess_image(
    image_input: Union[str, Path, Image.Image, torch.Tensor],
    image_size: int = IMAGE_SIZE,
) -> torch.Tensor:
    """
    Preprocess an input MRI scan into a standardized batch tensor (1, 3, H, W)
    using the notebook's JointMRITransform.
    """
    if isinstance(image_input, (str, Path)):
        img_path = Path(image_input)
        if not img_path.exists():
            raise FileNotFoundError(f"Image not found at {img_path}")
        with Image.open(img_path) as img:
            pil_img = img.convert("RGB").copy()
        transform = JointMRITransform(image_size=image_size, training=False)
        tensor_img, _ = transform(pil_img, None)
        return tensor_img.unsqueeze(0)

    elif isinstance(image_input, Image.Image):
        pil_img = image_input.convert("RGB").copy()
        transform = JointMRITransform(image_size=image_size, training=False)
        tensor_img, _ = transform(pil_img, None)
        return tensor_img.unsqueeze(0)

    elif isinstance(image_input, torch.Tensor):
        tensor = image_input.float()
        if tensor.ndim == 3:
            # (C, H, W) -> (1, C, H, W)
            tensor = tensor.unsqueeze(0)
        elif tensor.ndim == 2:
            # (H, W) -> (1, 3, H, W)
            tensor = tensor.unsqueeze(0).repeat(1, 3, 1, 1)

        if tensor.shape[1] == 1:
            tensor = tensor.repeat(1, 3, 1, 1)

        if tensor.shape[-2:] != (image_size, image_size):
            tensor = F.interpolate(
                tensor,
                size=(image_size, image_size),
                mode="bilinear",
                align_corners=False,
            )
        return tensor

    else:
        raise TypeError(
            f"Unsupported image input type: {type(image_input)}. "
            "Expected str, Path, PIL.Image.Image, or torch.Tensor."
        )


# ============================================================
# Model-Specific Prediction Functions
# ============================================================
def predict_classification(
    model: nn.Module,
    image_tensor: torch.Tensor,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Run 4-class classification forward pass.
    Matches notebook.py Phase 6, 7, 9 (FP32 logits, Softmax, Argmax, Probability mapping).
    """
    target_device = device if device is not None else next(model.parameters()).device
    image_tensor = image_tensor.to(target_device)
    model.eval()

    with torch.no_grad():
        with torch.amp.autocast(device_type=target_device.type, enabled=AMP_ENABLED):
            logits = model(image_tensor)
            if isinstance(logits, dict):
                logits = logits.get("cls_logits", logits)

        logits_fp32 = logits.float()
        probabilities = torch.softmax(logits_fp32, dim=1)
        pred_idx = torch.argmax(probabilities, dim=1)
        confidence = probabilities.max(dim=1).values

    batch_size = image_tensor.size(0)
    batch_results = []

    for b in range(batch_size):
        idx = int(pred_idx[b].item())
        conf = float(confidence[b].item())
        class_name = IDX_TO_CLASS[idx]
        probs_dict = {
            IDX_TO_CLASS[i]: float(probabilities[b, i].item())
            for i in range(NUM_CLASSES)
        }
        batch_results.append({
            "task": "classification",
            "pred_idx": idx,
            "pred_class": class_name,
            "confidence": conf,
            "probabilities": probs_dict,
            "cls_logits": logits_fp32[b].cpu(),
            "cls_probabilities": probabilities[b].cpu(),
        })

    return batch_results[0] if batch_size == 1 else {"batch": batch_results}


def predict_segmentation(
    model: nn.Module,
    image_tensor: torch.Tensor,
    threshold: float = SEGMENTATION_THRESHOLD,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Run binary segmentation forward pass.
    Matches notebook.py Phase 4, 5, 9 (Sigmoid, Threshold=0.50, Area in pixels).
    """
    target_device = device if device is not None else next(model.parameters()).device
    image_tensor = image_tensor.to(target_device)
    model.eval()

    with torch.no_grad():
        with torch.amp.autocast(device_type=target_device.type, enabled=AMP_ENABLED):
            seg_logits = model(image_tensor)
            if isinstance(seg_logits, dict):
                seg_logits = seg_logits.get("seg_logits", seg_logits)

        seg_probs = torch.sigmoid(seg_logits.float())
        pred_masks = (seg_probs >= threshold).to(torch.uint8)

    batch_size = image_tensor.size(0)
    batch_results = []

    for b in range(batch_size):
        mask_tensor = pred_masks[b, 0].cpu()  # (H, W)
        prob_tensor = seg_probs[b, 0].cpu()   # (H, W)
        tumor_area = int(mask_tensor.sum().item())
        has_tumor = tumor_area > 0

        batch_results.append({
            "task": "segmentation",
            "seg_logits": seg_logits[b].float().cpu(),
            "seg_prob": prob_tensor,
            "pred_mask": mask_tensor,
            "mask_numpy": mask_tensor.numpy(),
            "tumor_area_pixels": tumor_area,
            "has_detected_lesion": has_tumor,
            "threshold": threshold,
        })

    return batch_results[0] if batch_size == 1 else {"batch": batch_results}


def predict_trustseg(
    model: nn.Module,
    image_tensor: torch.Tensor,
    threshold: float = SEGMENTATION_THRESHOLD,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Run multi-task TrustSeg-XAI forward pass.
    Matches notebook.py Phase 8, 9 (Joint Segmentation and Classification).
    """
    target_device = device if device is not None else next(model.parameters()).device
    image_tensor = image_tensor.to(target_device)
    model.eval()

    with torch.no_grad():
        with torch.amp.autocast(device_type=target_device.type, enabled=AMP_ENABLED):
            outputs = model(image_tensor)

        seg_logits = outputs["seg_logits"]
        cls_logits = outputs["cls_logits"]
        guidance = outputs.get("guidance", None)

        seg_probs = torch.sigmoid(seg_logits.float())
        pred_masks = (seg_probs >= threshold).to(torch.uint8)

        logits_fp32 = cls_logits.float()
        cls_probs = torch.softmax(logits_fp32, dim=1)
        pred_idx = torch.argmax(cls_probs, dim=1)
        confidence = cls_probs.max(dim=1).values

    batch_size = image_tensor.size(0)
    batch_results = []

    for b in range(batch_size):
        idx = int(pred_idx[b].item())
        conf = float(confidence[b].item())
        class_name = IDX_TO_CLASS[idx]
        probs_dict = {
            IDX_TO_CLASS[i]: float(cls_probs[b, i].item())
            for i in range(NUM_CLASSES)
        }

        mask_tensor = pred_masks[b, 0].cpu()
        prob_tensor = seg_probs[b, 0].cpu()
        tumor_area = int(mask_tensor.sum().item())

        batch_results.append({
            "task": "multitask",
            # Classification
            "pred_idx": idx,
            "pred_class": class_name,
            "confidence": conf,
            "probabilities": probs_dict,
            "cls_logits": logits_fp32[b].cpu(),
            "cls_probabilities": cls_probs[b].cpu(),
            # Segmentation
            "seg_logits": seg_logits[b].float().cpu(),
            "seg_prob": prob_tensor,
            "pred_mask": mask_tensor,
            "mask_numpy": mask_tensor.numpy(),
            "tumor_area_pixels": tumor_area,
            "has_detected_lesion": tumor_area > 0,
            "threshold": threshold,
            # XAI Guidance
            "guidance": guidance[b].cpu() if guidance is not None else None,
        })

    return batch_results[0] if batch_size == 1 else {"batch": batch_results}


# ============================================================
# Unified High-Level Inference Engine
# ============================================================
class BrainMRIInferenceEngine:
    """
    Unified Production Inference Engine for NEXERA 2D Brain MRI Analysis.

    Supports:
    - TrustSeg-XAI (Multi-task: segmentation + classification)
    - EfficientNet-B0 (Classification)
    - ConvNeXt-Tiny (Classification)
    - U-Net ResNet34 (Segmentation)
    - U-Net++ ResNet34 (Segmentation)

    Can be initialized with:
    1. A model instance directly: BrainMRIInferenceEngine(model=my_model)
    2. A model name: BrainMRIInferenceEngine(model="trustseg_xai")
    3. An optional explicit checkpoint path: BrainMRIInferenceEngine(model="trustseg_xai", checkpoint_path="...")
    """

    def __init__(
        self,
        model: Union[str, nn.Module] = "trustseg_xai",
        checkpoint_path: Optional[Union[str, Path]] = None,
        device: Optional[torch.device] = None,
        threshold: float = SEGMENTATION_THRESHOLD,
    ):
        self.device = device if device is not None else DEVICE
        self.threshold = threshold

        if isinstance(model, nn.Module):
            self.model = model.to(self.device)
            self.model.eval()
            self.model_name = model.__class__.__name__.lower()
            if isinstance(model, TrustSegXAI):
                self.task = "multitask"
            elif hasattr(model, "classifier") or hasattr(model, "head") or hasattr(model, "fc"):
                self.task = "classification"
            else:
                self.task = "segmentation"
        elif isinstance(model, str):
            clean_name = model.strip().lower()
            self.model_name = clean_name
            self.task = MODEL_TASKS.get(clean_name, "multitask")
            self.model = build_model(
                model_name=clean_name,
                checkpoint_path=checkpoint_path,
                device=self.device,
            )
        else:
            raise TypeError(
                f"Expected model to be a string name or nn.Module instance, got {type(model)}"
            )

    def predict(
        self,
        image_input: Union[str, Path, Image.Image, torch.Tensor],
    ) -> Dict[str, Any]:
        """
        Run end-to-end inference on a single MRI scan or preprocessed tensor.
        """
        tensor = preprocess_image(image_input)

        if self.task == "multitask":
            return predict_trustseg(
                model=self.model,
                image_tensor=tensor,
                threshold=self.threshold,
                device=self.device,
            )
        elif self.task == "classification":
            return predict_classification(
                model=self.model,
                image_tensor=tensor,
                device=self.device,
            )
        elif self.task == "segmentation":
            return predict_segmentation(
                model=self.model,
                image_tensor=tensor,
                threshold=self.threshold,
                device=self.device,
            )
        else:
            raise ValueError(f"Unknown task '{self.task}'")

    def predict_batch(
        self,
        batch_tensor: torch.Tensor,
    ) -> Dict[str, Any]:
        """
        Run inference directly on a preprocessed batch tensor (B, 3, H, W).
        """
        if self.task == "multitask":
            return predict_trustseg(
                model=self.model,
                image_tensor=batch_tensor,
                threshold=self.threshold,
                device=self.device,
            )
        elif self.task == "classification":
            return predict_classification(
                model=self.model,
                image_tensor=batch_tensor,
                device=self.device,
            )
        elif self.task == "segmentation":
            return predict_segmentation(
                model=self.model,
                image_tensor=batch_tensor,
                threshold=self.threshold,
                device=self.device,
            )
        else:
            raise ValueError(f"Unknown task '{self.task}'")
