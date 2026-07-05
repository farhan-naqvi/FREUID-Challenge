from __future__ import annotations

import torch
from torch import nn


class SmallCNN(nn.Module):
    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self.features(inputs)
        return self.classifier(features.flatten(1))


def create_image_baseline(
    num_classes: int,
    model_name: str = "resnet18",
    pretrained: bool = True,
    freeze_backbone: bool = True,
) -> tuple[nn.Module, str]:
    try:
        import torchvision.models as models

        if model_name == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            model = models.resnet18(weights=weights)
            if freeze_backbone:
                for parameter in model.parameters():
                    parameter.requires_grad = False
            in_features = model.fc.in_features
            model.fc = nn.Linear(in_features, num_classes)
            return model, "resnet18"

        if model_name in {"mobilenet_v3_small", "mobilenetv3"}:
            weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
            model = models.mobilenet_v3_small(weights=weights)
            if freeze_backbone:
                for parameter in model.parameters():
                    parameter.requires_grad = False
            in_features = model.classifier[-1].in_features
            model.classifier[-1] = nn.Linear(in_features, num_classes)
            return model, "mobilenet_v3_small"
    except Exception as exc:
        print(f"Warning: torchvision model unavailable, using SmallCNN fallback: {exc}")

    return SmallCNN(num_classes=num_classes), "small_cnn"
