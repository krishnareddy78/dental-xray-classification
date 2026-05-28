"""
U-Net architecture for dental X-ray tooth segmentation and pathology classification.
Dual-head: segmentation (per-pixel tooth mask) + classification (pathology labels).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout) if dropout > 0 else nn.Identity(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Down(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
        super().__init__()
        self.pool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_ch, out_ch, dropout=dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool_conv(x)


class Up(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, bilinear: bool = True, dropout: float = 0.0):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = DoubleConv(in_ch, out_ch, dropout=dropout)
        else:
            self.up = nn.ConvTranspose2d(in_ch // 2, in_ch // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_ch, out_ch, dropout=dropout)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = self.up(x1)
        # Pad to match encoder skip connection size
        diff_h = x2.size(2) - x1.size(2)
        diff_w = x2.size(3) - x1.size(3)
        x1 = F.pad(x1, [diff_w // 2, diff_w - diff_w // 2, diff_h // 2, diff_h - diff_h // 2])
        return self.conv(torch.cat([x2, x1], dim=1))


class DentalUNet(nn.Module):
    """
    Dual-head U-Net for dental X-ray analysis.

    Segmentation head: per-pixel tooth instance mask (n_seg_classes channels)
    Classification head: multi-label pathology prediction (n_cls_classes)

    Pathology classes (example): cavity, periapical_lesion, bone_loss,
                                  crown_fracture, impacted_tooth
    """

    def __init__(
        self,
        in_channels: int = 1,          # grayscale X-rays
        n_seg_classes: int = 33,        # 32 tooth classes + background
        n_cls_classes: int = 5,         # pathology labels
        features: list[int] | None = None,
        bilinear: bool = True,
        dropout: float = 0.1,
    ):
        super().__init__()
        features = features or [64, 128, 256, 512]

        # Encoder
        self.inc = DoubleConv(in_channels, features[0])
        self.down1 = Down(features[0], features[1], dropout=dropout)
        self.down2 = Down(features[1], features[2], dropout=dropout)
        self.down3 = Down(features[2], features[3], dropout=dropout)
        factor = 2 if bilinear else 1
        self.down4 = Down(features[3], features[3] * 2 // factor, dropout=dropout)

        # Decoder (segmentation path)
        self.up1 = Up(features[3] * 2, features[3] // factor, bilinear, dropout=dropout)
        self.up2 = Up(features[3], features[2] // factor, bilinear, dropout=dropout)
        self.up3 = Up(features[2], features[1] // factor, bilinear, dropout=dropout)
        self.up4 = Up(features[1], features[0], bilinear, dropout=dropout)
        self.seg_head = nn.Conv2d(features[0], n_seg_classes, kernel_size=1)

        # Classification head (from bottleneck)
        bottleneck_ch = features[3] * 2 // factor
        self.cls_pool = nn.AdaptiveAvgPool2d((4, 4))
        self.cls_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(bottleneck_ch * 16, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, n_cls_classes),
        )

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            seg_logits: (B, n_seg_classes, H, W)
            cls_logits: (B, n_cls_classes)
        """
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # Classification branch from bottleneck
        cls_logits = self.cls_head(self.cls_pool(x5))

        # Segmentation decoder
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        seg_logits = self.seg_head(x)

        return seg_logits, cls_logits

    def predict_masks(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Inference convenience: returns (seg_probs, cls_probs)."""
        with torch.no_grad():
            seg_logits, cls_logits = self.forward(x)
            seg_probs = torch.softmax(seg_logits, dim=1)
            cls_probs = torch.sigmoid(cls_logits)
        return seg_probs, cls_probs


class DualHeadLoss(nn.Module):
    """
    Combined loss for dual-head training.
    Segmentation: Dice + CrossEntropy
    Classification: Binary CrossEntropy
    """

    def __init__(
        self,
        seg_weight: float = 0.6,
        cls_weight: float = 0.4,
        dice_smooth: float = 1.0,
    ):
        super().__init__()
        self.seg_weight = seg_weight
        self.cls_weight = cls_weight
        self.dice_smooth = dice_smooth
        self.ce = nn.CrossEntropyLoss()
        self.bce = nn.BCEWithLogitsLoss()

    def dice_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_soft = torch.softmax(pred, dim=1)
        target_oh = F.one_hot(target.long(), num_classes=pred.size(1)).permute(0, 3, 1, 2).float()
        intersection = (pred_soft * target_oh).sum(dim=(2, 3))
        union = pred_soft.sum(dim=(2, 3)) + target_oh.sum(dim=(2, 3))
        dice = (2 * intersection + self.dice_smooth) / (union + self.dice_smooth)
        return 1 - dice.mean()

    def forward(
        self,
        seg_logits: torch.Tensor,
        seg_targets: torch.Tensor,
        cls_logits: torch.Tensor,
        cls_targets: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        seg_loss = 0.5 * self.ce(seg_logits, seg_targets.long()) + 0.5 * self.dice_loss(seg_logits, seg_targets)
        cls_loss = self.bce(cls_logits, cls_targets.float())
        total = self.seg_weight * seg_loss + self.cls_weight * cls_loss
        return total, {
            "loss": total.item(),
            "seg_loss": seg_loss.item(),
            "cls_loss": cls_loss.item(),
        }
