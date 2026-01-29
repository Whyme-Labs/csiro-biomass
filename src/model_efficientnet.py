"""EfficientNet-based model for CSIRO Biomass competition.

Simpler architecture (~5M params) better suited for small datasets (357 images).
"""

from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


class EfficientNetBiomassModel(nn.Module):
    """
    EfficientNet-based model for biomass prediction.

    Much smaller than DINOv2 (5M vs 86M params), less prone to overfitting
    on small datasets.
    """

    def __init__(
        self,
        backbone_name: str = "efficientnet_b0",
        pretrained: bool = True,
        hidden_dims: List[int] = [256, 64],
        dropout: float = 0.3,
        freeze_stages: int = 0,
    ):
        super().__init__()

        # Load EfficientNet backbone
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,  # Remove classifier
            global_pool="avg",
        )

        # Get feature dimension
        self.feat_dim = self.backbone.num_features

        # Regression head
        layers = []
        prev_dim = self.feat_dim

        for dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, dim),
                nn.BatchNorm1d(dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            ])
            prev_dim = dim

        # Output 3 primitives (Green, Dead, Clover)
        layers.append(nn.Linear(prev_dim, 3))

        self.head = nn.Sequential(*layers)

        # Freeze early stages if specified
        if freeze_stages > 0:
            self._freeze_stages(freeze_stages)

    def _freeze_stages(self, num_stages: int):
        """Freeze early stages of EfficientNet."""
        # Freeze stem
        if num_stages >= 1:
            for param in self.backbone.conv_stem.parameters():
                param.requires_grad = False
            for param in self.backbone.bn1.parameters():
                param.requires_grad = False

        # Freeze blocks
        for i, block in enumerate(self.backbone.blocks):
            if i < num_stages - 1:
                for param in block.parameters():
                    param.requires_grad = False

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass with physics constraints."""
        # Extract features
        features = self.backbone(x)  # (B, feat_dim)

        # Raw predictions
        z = self.head(features)  # (B, 3)

        # Apply softplus for non-negativity
        primitives = F.softplus(z)

        green, dead, clover = primitives[:, 0], primitives[:, 1], primitives[:, 2]

        # Derive GDM and Total
        gdm = green + clover
        total = green + dead + clover

        # Stack all 5 targets
        all_targets = torch.stack([green, dead, clover, gdm, total], dim=1)

        return {"primitives": primitives, "all": all_targets}

    def get_trainable_params(self, lr: float, backbone_lr_mult: float = 0.1):
        """Get parameter groups with different learning rates."""
        backbone_params = []
        head_params = []

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue

            if "backbone" in name:
                backbone_params.append(param)
            else:
                head_params.append(param)

        return [
            {"params": backbone_params, "lr": lr * backbone_lr_mult},
            {"params": head_params, "lr": lr},
        ]


class ResNetBiomassModel(nn.Module):
    """
    ResNet-based model for biomass prediction.

    Another simple option with proven performance on small datasets.
    """

    def __init__(
        self,
        backbone_name: str = "resnet50",
        pretrained: bool = True,
        hidden_dims: List[int] = [256, 64],
        dropout: float = 0.3,
    ):
        super().__init__()

        # Load ResNet backbone
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,
            global_pool="avg",
        )

        self.feat_dim = self.backbone.num_features

        # Regression head
        layers = []
        prev_dim = self.feat_dim

        for dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, dim),
                nn.BatchNorm1d(dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            ])
            prev_dim = dim

        layers.append(nn.Linear(prev_dim, 3))
        self.head = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        features = self.backbone(x)
        z = self.head(features)
        primitives = F.softplus(z)

        green, dead, clover = primitives[:, 0], primitives[:, 1], primitives[:, 2]
        gdm = green + clover
        total = green + dead + clover
        all_targets = torch.stack([green, dead, clover, gdm, total], dim=1)

        return {"primitives": primitives, "all": all_targets}

    def get_trainable_params(self, lr: float, backbone_lr_mult: float = 0.1):
        backbone_params = []
        head_params = []

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if "backbone" in name:
                backbone_params.append(param)
            else:
                head_params.append(param)

        return [
            {"params": backbone_params, "lr": lr * backbone_lr_mult},
            {"params": head_params, "lr": lr},
        ]


def create_efficientnet_model(
    backbone_name: str = "efficientnet_b0",
    pretrained: bool = True,
    hidden_dims: List[int] = [256, 64],
    dropout: float = 0.3,
    freeze_stages: int = 0,
) -> EfficientNetBiomassModel:
    """Create EfficientNet-based model."""
    return EfficientNetBiomassModel(
        backbone_name=backbone_name,
        pretrained=pretrained,
        hidden_dims=hidden_dims,
        dropout=dropout,
        freeze_stages=freeze_stages,
    )


def create_resnet_model(
    backbone_name: str = "resnet50",
    pretrained: bool = True,
    hidden_dims: List[int] = [256, 64],
    dropout: float = 0.3,
) -> ResNetBiomassModel:
    """Create ResNet-based model."""
    return ResNetBiomassModel(
        backbone_name=backbone_name,
        pretrained=pretrained,
        hidden_dims=hidden_dims,
        dropout=dropout,
    )
