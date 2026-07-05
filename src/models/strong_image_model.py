from __future__ import annotations

import torch
from torch import nn

SUPPORTED_TIMM_MODELS = {
    "convnext_tiny",
    "efficientnet_b3",
    "tf_efficientnet_b4_ns",
    "swin_tiny_patch4_window7_224",
}


class SmallBinaryCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
        )
        self.head = nn.Linear(128, 1)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.features(images).flatten(1)
        return self.head(features).squeeze(1)


def create_strong_image_model(
    model_name: str = "convnext_tiny",
    pretrained: bool = True,
    freeze_backbone: bool = False,
) -> tuple[nn.Module, str]:
    requested_name = model_name.strip()
    try:
        import timm

        if requested_name in SUPPORTED_TIMM_MODELS:
            try:
                model = timm.create_model(requested_name, pretrained=pretrained, num_classes=1)
            except Exception as exc:
                if not pretrained:
                    raise
                print(f"Warning: pretrained weights unavailable for {requested_name}; using random initialization: {exc}")
                model = timm.create_model(requested_name, pretrained=False, num_classes=1)
            if freeze_backbone:
                freeze_all_but_head(model)
            return BinaryLogitWrapper(model), requested_name
    except Exception as exc:
        print(f"Warning: timm model unavailable, falling back to torchvision resnet18: {exc}")

    try:
        import torchvision.models as models

        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        if freeze_backbone:
            for parameter in model.parameters():
                parameter.requires_grad = False
        model.fc = nn.Linear(model.fc.in_features, 1)
        return BinaryLogitWrapper(model), "resnet18"
    except Exception as exc:
        print(f"Warning: torchvision resnet18 unavailable, using SmallBinaryCNN fallback: {exc}")
        return SmallBinaryCNN(), "small_binary_cnn"


def freeze_all_but_head(model: nn.Module) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = False

    for module_name in ("head", "classifier", "fc"):
        module = getattr(model, module_name, None)
        if module is not None:
            for parameter in module.parameters():
                parameter.requires_grad = True


class BinaryLogitWrapper(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        logits = self.model(images)
        if logits.ndim == 2 and logits.shape[1] == 1:
            return logits[:, 0]
        if logits.ndim == 1:
            return logits
        raise RuntimeError(f"Expected one binary logit per image, got tensor shape {tuple(logits.shape)}")
