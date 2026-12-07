"""32x32-adapted ResNet-18 backbone shared across CIFAR-10-LT experiments."""

from __future__ import annotations

from torch import nn
from torchvision.models import resnet18


def build_cifar_resnet18(num_classes: int = 10, dropout_p: float = 0.0) -> nn.Module:
    """Build a ResNet-18 adapted for 32x32 CIFAR-10 images with optional classifier dropout."""
    model = resnet18(weights=None, num_classes=num_classes)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()

    if dropout_p > 0.0:
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout_p),
            nn.Linear(in_features, num_classes),
        )
    return model