import torch
import torch.nn as nn


class TrustSegMultiTaskLoss(nn.Module):
    def __init__(
        self,
        seg_weight=0.5,
        cls_weight=0.5
    ):
        super().__init__()

        self.seg_weight = seg_weight
        self.cls_weight = cls_weight

        self.bce = nn.BCEWithLogitsLoss()
        self.cross_entropy = nn.CrossEntropyLoss()

    def segmentation_loss(
        self,
        logits,
        targets
    ):
        bce_loss = self.bce(
            logits,
            targets
        )

        probabilities = torch.sigmoid(logits)

        dims = (
            1,
            2,
            3
        )

        intersection = (
            probabilities * targets
        ).sum(dim=dims)

        denominator = (
            probabilities.sum(dim=dims)
            + targets.sum(dim=dims)
        )

        dice = (
            (2.0 * intersection) + 1.0
        ) / (
            denominator + 1.0
        )

        dice_loss = 1.0 - dice.mean()

        return (
            0.5 * bce_loss
            + 0.5 * dice_loss
        )

    def forward(
        self,
        seg_logits,
        cls_logits,
        masks,
        labels,
        seg_valid
    ):
        cls_loss = self.cross_entropy(
            cls_logits,
            labels
        )

        seg_valid = seg_valid.bool()

        if seg_valid.any():
            seg_loss = self.segmentation_loss(
                seg_logits[seg_valid],
                masks[seg_valid]
            )
        else:
            seg_loss = seg_logits.sum() * 0.0

        total_loss = (
            self.seg_weight * seg_loss
            + self.cls_weight * cls_loss
        )

        return {
            "total": total_loss,
            "seg": seg_loss,
            "cls": cls_loss
        }