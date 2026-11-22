from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class ResBlock(nn.Module):
    """Остаточный свёрточный блок для изображений 32x32."""

    def __init__(self, channels: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.drop = nn.Dropout2d(dropout)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.gelu(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        return F.gelu(x + out)


class CompactResNet(nn.Module):
    """Компактная CNN с остаточными связями (~112 тыс. параметров, вес ~450 КБ)."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
        )
        self.stage1 = nn.Sequential(
            ResBlock(32, dropout=0.1),
            nn.MaxPool2d(2),  # 16x16
        )
        self.trans1 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
        )
        self.stage2 = nn.Sequential(
            ResBlock(64, dropout=0.15),
            nn.MaxPool2d(2),  # 8x8
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.trans1(x)
        x = self.stage2(x)
        return self.head(x)


class SymmetricCrossEntropyLoss(nn.Module):
    """Устойчивая к шуму меток функция потерь: alpha * CE + beta * RCE."""

    def __init__(
        self,
        num_classes: int = 10,
        alpha: float = 0.5,
        beta: float = 0.5,
        label_smoothing: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.alpha = alpha
        self.beta = beta
        self.ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = self.ce(logits, targets)
        probs = F.softmax(logits, dim=1).clamp(min=1e-7, max=1.0)
        one_hot = F.one_hot(targets, num_classes=self.num_classes).float()
        one_hot_clamped = one_hot.clamp(min=1e-4, max=1.0)
        rce_loss = -torch.sum(probs * torch.log(one_hot_clamped), dim=1).mean()
        return self.alpha * ce_loss + self.beta * rce_loss
