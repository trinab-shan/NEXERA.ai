"""
NEXERA Brain MRI Diagnostic Assistant (2D)
Joint Image and Mask Preprocessing & Augmentations
Source of Truth: notebook.py (Phase 3.12, Lines 12401-12595)
"""

import random
from typing import Optional, Tuple, Union

import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torchvision.transforms import InterpolationMode

from nexera_2d.config.settings import IMAGE_SIZE

# ============================================================
# ImageNet Normalization Constants (notebook.py Lines 12401-12423)
# ============================================================

IMAGENET_MEAN: torch.Tensor = torch.tensor(
    [0.485, 0.456, 0.406],
    dtype=torch.float32,
).view(3, 1, 1)

IMAGENET_STD: torch.Tensor = torch.tensor(
    [0.229, 0.224, 0.225],
    dtype=torch.float32,
).view(3, 1, 1)


# ============================================================
# Joint MRI & Mask Transform (notebook.py Lines 12428-12595)
# ============================================================

class JointMRITransform:
    """
    Simultaneous spatial transformations and photometric standardization for 2D MRI
    and paired segmentation masks.

    Canonical implementation from Phase 3.12:
    - Resize: Bilinear (antialias=True) for MRI, Nearest for segmentation mask.
    - Training Augmentation: Random horizontal flip (p=0.5), random rotation in [-10°, +10°].
    - Normalization: ImageNet mean/std standardization.
    - Binarization: Mask binarized to single-channel float tensor in {0.0, 1.0}.
    """

    def __init__(
        self,
        image_size: int = IMAGE_SIZE,
        training: bool = False,
        rotation_range: float = 10.0,
        mean: Optional[torch.Tensor] = None,
        std: Optional[torch.Tensor] = None,
    ):
        self.image_size = image_size
        self.training = training
        self.rotation_range = rotation_range
        self.mean = mean if mean is not None else IMAGENET_MEAN
        self.std = std if std is not None else IMAGENET_STD

    def __call__(
        self,
        image: Union[Image.Image, torch.Tensor],
        mask: Optional[Union[Image.Image, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        # ----------------------------------------------------
        # 1. Resize
        # ----------------------------------------------------
        image = TF.resize(
            image,
            [self.image_size, self.image_size],
            interpolation=InterpolationMode.BILINEAR,
            antialias=True,
        )

        if mask is not None:
            mask = TF.resize(
                mask,
                [self.image_size, self.image_size],
                interpolation=InterpolationMode.NEAREST,
            )

        # ----------------------------------------------------
        # 2. Training augmentations
        # ----------------------------------------------------
        if self.training:
            # Horizontal flip
            if random.random() < 0.5:
                image = TF.hflip(image)
                if mask is not None:
                    mask = TF.hflip(mask)

            # Small random rotation
            angle = random.uniform(-self.rotation_range, self.rotation_range)
            image = TF.rotate(
                image,
                angle,
                interpolation=InterpolationMode.BILINEAR,
                fill=0,
            )
            if mask is not None:
                mask = TF.rotate(
                    mask,
                    angle,
                    interpolation=InterpolationMode.NEAREST,
                    fill=0,
                )

        # ----------------------------------------------------
        # 3. Image -> Tensor & Normalize
        # ----------------------------------------------------
        image = TF.to_tensor(image)
        image = (image - self.mean) / self.std

        # ----------------------------------------------------
        # 4. Mask -> Binary Tensor (1, H, W)
        # ----------------------------------------------------
        if mask is not None:
            mask = TF.pil_to_tensor(mask).float()
            if mask.max() > 1:
                mask = mask / 255.0
            mask = (mask > 0).float()

        return (image, mask)


def get_mri_transform(
    image_size: int = IMAGE_SIZE,
    training: bool = False,
) -> JointMRITransform:
    """
    Factory helper to instantiate a canonical JointMRITransform.
    """
    return JointMRITransform(image_size=image_size, training=training)
