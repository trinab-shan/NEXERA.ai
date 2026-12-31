import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

    def forward(self, x):
        return self.block(x)


class UpFuseBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()

        self.project = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=1,
            bias=False,
        )

        self.conv = DoubleConv(
            out_channels + skip_channels,
            out_channels,
        )

    def forward(self, x, skip):
        x = self.project(x)

        x = F.interpolate(
            x,
            size=skip.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        x = torch.cat([x, skip], dim=1)

        return self.conv(x)


class UpsampleConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.conv = DoubleConv(
            in_channels,
            out_channels,
        )

    def forward(self, x):
        x = F.interpolate(
            x,
            scale_factor=2,
            mode="bilinear",
            align_corners=False,
        )

        return self.conv(x)


class TrustSegXAI(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()

        self.encoder = timm.create_model(
            "convnext_tiny",
            pretrained=True,
            features_only=True,
            out_indices=(0, 1, 2, 3),
        )

        encoder_channels = self.encoder.feature_info.channels()

        assert len(encoder_channels) == 4

        c1, c2, c3, c4 = encoder_channels

        self.encoder_channels = (c1, c2, c3, c4)

        self.decoder3 = UpFuseBlock(c4, c3, 384)
        self.decoder2 = UpFuseBlock(384, c2, 192)
        self.decoder1 = UpFuseBlock(192, c1, 96)

        self.decoder0 = UpsampleConvBlock(96, 64)
        self.decoder_final = UpsampleConvBlock(64, 32)

        self.segmentation_head = nn.Conv2d(
            32,
            1,
            kernel_size=1,
        )

        classifier_input_dim = c4 * 2

        self.classifier = nn.Sequential(
            nn.LayerNorm(classifier_input_dim),
            nn.Linear(classifier_input_dim, 512),
            nn.GELU(),
            nn.Dropout(p=0.3),
            nn.Linear(512, num_classes),
        )

    def forward(self, x, guidance_mask=None):
        features = self.encoder(x)

        f1, f2, f3, f4 = features

        d3 = self.decoder3(f4, f3)
        d2 = self.decoder2(d3, f2)
        d1 = self.decoder1(d2, f1)
        d0 = self.decoder0(d1)
        d_final = self.decoder_final(d0)

        seg_logits = self.segmentation_head(d_final)

        if seg_logits.shape[-2:] != x.shape[-2:]:
            seg_logits = F.interpolate(
                seg_logits,
                size=x.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        if guidance_mask is None:
            guidance = torch.sigmoid(seg_logits)
        else:
            guidance = guidance_mask.float()

            if guidance.ndim == 3:
                guidance = guidance.unsqueeze(1)

            guidance = guidance.clamp(0.0, 1.0)

        guidance_small = F.interpolate(
            guidance,
            size=f4.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        global_features = F.adaptive_avg_pool2d(
            f4,
            output_size=1,
        ).flatten(1)

        roi_feature_map = f4 * guidance_small

        roi_features = F.adaptive_avg_pool2d(
            roi_feature_map,
            output_size=1,
        ).flatten(1)

        combined_features = torch.cat(
            [global_features, roi_features],
            dim=1,
        )

        cls_logits = self.classifier(combined_features)

        return {
            "seg_logits": seg_logits,
            "cls_logits": cls_logits,
            "guidance": guidance,
        }


def build_trustseg_xai():
    return TrustSegXAI(num_classes=4)