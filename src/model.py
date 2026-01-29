"""Model architecture for CSIRO Biomass competition.

DINOv2 backbone with multi-scale feature extraction and physics-constrained head.
"""

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiScaleFeatureExtractor(nn.Module):
    """Extract features from multiple layers of a ViT backbone."""

    def __init__(
        self,
        backbone: nn.Module,
        extract_layers: List[int] = [2, 5, 8, 11],
    ):
        super().__init__()
        self.backbone = backbone
        self.extract_layers = extract_layers

        # Get feature dimension from backbone
        self.feat_dim = backbone.embed_dim

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        Extract features from specified layers.

        Args:
            x: Input images (B, C, H, W)

        Returns:
            List of feature tensors, one per extract_layer
        """
        # Patch embed
        x = self.backbone.patch_embed(x)

        # Add CLS token
        cls_token = self.backbone.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls_token, x], dim=1)

        # Add position embedding
        x = x + self.backbone.pos_embed

        # Extract features at specified layers
        features = []
        for i, block in enumerate(self.backbone.blocks):
            x = block(x)
            if i in self.extract_layers:
                # Take patch tokens only (exclude CLS)
                feat = x[:, 1:, :]  # (B, num_patches, dim)
                features.append(feat)

        return features


class WeightedFeatureFusion(nn.Module):
    """Fuse multi-scale features with learned weights."""

    def __init__(
        self,
        num_scales: int,
        feat_dim: int,
        fusion_type: str = "weighted",
    ):
        super().__init__()
        self.fusion_type = fusion_type
        self.num_scales = num_scales

        if fusion_type == "weighted":
            # Learned scale weights
            self.scale_weights = nn.Parameter(torch.ones(num_scales))
        elif fusion_type == "attention":
            # Attention-based fusion
            self.query = nn.Parameter(torch.randn(1, 1, feat_dim))
            self.attn = nn.MultiheadAttention(feat_dim, num_heads=8, batch_first=True)
        elif fusion_type == "concat":
            # Projection after concatenation
            self.proj = nn.Linear(feat_dim * num_scales, feat_dim)

        self.feat_dim = feat_dim

    def forward(self, features: List[torch.Tensor]) -> torch.Tensor:
        """
        Fuse multi-scale features into single representation.

        Args:
            features: List of (B, num_patches, dim) tensors

        Returns:
            Fused features (B, dim)
        """
        # Global average pool each scale
        pooled = [f.mean(dim=1) for f in features]  # List of (B, dim)

        if self.fusion_type == "weighted":
            weights = F.softmax(self.scale_weights, dim=0)
            fused = sum(w * p for w, p in zip(weights, pooled))

        elif self.fusion_type == "attention":
            # Stack pooled features
            stacked = torch.stack(pooled, dim=1)  # (B, num_scales, dim)
            query = self.query.expand(stacked.shape[0], -1, -1)
            fused, _ = self.attn(query, stacked, stacked)
            fused = fused.squeeze(1)

        elif self.fusion_type == "concat":
            concat = torch.cat(pooled, dim=1)  # (B, num_scales * dim)
            fused = self.proj(concat)

        return fused


class ConstrainedRegressionHead(nn.Module):
    """
    Physics-constrained regression head.

    Predicts 3 primitive components (Green, Dead, Clover) with non-negativity,
    then derives GDM and Total deterministically.
    """

    def __init__(
        self,
        in_features: int,
        hidden_dims: List[int] = [256, 64],
        dropout: float = 0.1,
    ):
        super().__init__()

        layers = []
        prev_dim = in_features

        for dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, dim),
                nn.LayerNorm(dim),
                nn.GELU(),
                nn.Dropout(dropout),
            ])
            prev_dim = dim

        # Final projection to 3 primitive targets
        layers.append(nn.Linear(prev_dim, 3))

        self.mlp = nn.Sequential(*layers)

    def forward(
        self,
        x: torch.Tensor,
        return_primitives_only: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass with physics constraints.

        Args:
            x: Input features (B, dim)
            return_primitives_only: If True, only return 3 primitives

        Returns:
            Dict with keys: 'primitives' (B, 3), 'all' (B, 5)
            primitives: [Dry_Green_g, Dry_Dead_g, Dry_Clover_g]
            all: [Dry_Green_g, Dry_Dead_g, Dry_Clover_g, GDM_g, Dry_Total_g]
        """
        # Raw predictions
        z = self.mlp(x)  # (B, 3)

        # Apply softplus for non-negativity
        # softplus(x) = log(1 + exp(x)), smooth approximation of ReLU
        primitives = F.softplus(z)

        green, dead, clover = primitives[:, 0], primitives[:, 1], primitives[:, 2]

        result = {"primitives": primitives}

        if not return_primitives_only:
            # Derive GDM and Total
            gdm = green + clover  # Green Dry Matter = Green + Clover
            total = green + dead + clover  # Total = Green + Dead + Clover

            # Stack all 5 targets
            all_targets = torch.stack([green, dead, clover, gdm, total], dim=1)
            result["all"] = all_targets

        return result


class BiomassModel(nn.Module):
    """
    Full model for CSIRO Biomass prediction.

    Architecture:
        DINOv2 backbone -> Multi-scale extraction -> Weighted fusion -> Constrained head
    """

    def __init__(
        self,
        backbone: nn.Module,
        extract_layers: List[int] = [2, 5, 8, 11],
        fusion_type: str = "weighted",
        head_hidden_dims: List[int] = [256, 64],
        dropout: float = 0.1,
        freeze_blocks: int = 8,
    ):
        super().__init__()

        # Feature extractor
        self.feature_extractor = MultiScaleFeatureExtractor(
            backbone=backbone,
            extract_layers=extract_layers,
        )

        feat_dim = self.feature_extractor.feat_dim

        # Feature fusion
        self.fusion = WeightedFeatureFusion(
            num_scales=len(extract_layers),
            feat_dim=feat_dim,
            fusion_type=fusion_type,
        )

        # Regression head
        self.head = ConstrainedRegressionHead(
            in_features=feat_dim,
            hidden_dims=head_hidden_dims,
            dropout=dropout,
        )

        # Freeze early blocks
        self._freeze_blocks(freeze_blocks)

    def _freeze_blocks(self, num_blocks: int):
        """Freeze the first num_blocks transformer blocks."""
        # Freeze patch embed
        for param in self.feature_extractor.backbone.patch_embed.parameters():
            param.requires_grad = False

        # Freeze early blocks
        for i, block in enumerate(self.feature_extractor.backbone.blocks):
            if i < num_blocks:
                for param in block.parameters():
                    param.requires_grad = False

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass.

        Args:
            x: Input images (B, C, H, W)

        Returns:
            Dict with 'primitives' (B, 3) and 'all' (B, 5)
        """
        # Extract multi-scale features
        features = self.feature_extractor(x)

        # Fuse features
        fused = self.fusion(features)

        # Predict with constraints
        output = self.head(fused)

        return output

    def get_trainable_params(self, lr: float, backbone_lr_mult: float = 0.1):
        """Get parameter groups with different learning rates."""
        backbone_params = []
        other_params = []

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue

            if "feature_extractor.backbone" in name:
                backbone_params.append(param)
            else:
                other_params.append(param)

        return [
            {"params": backbone_params, "lr": lr * backbone_lr_mult},
            {"params": other_params, "lr": lr},
        ]


def create_model(
    backbone_name: str = "dinov2_vitb14",
    pretrained: bool = True,
    extract_layers: List[int] = [2, 5, 8, 11],
    fusion_type: str = "weighted",
    head_hidden_dims: List[int] = [256, 64],
    dropout: float = 0.1,
    freeze_blocks: int = 8,
    weights_path: Optional[str] = None,
) -> BiomassModel:
    """
    Create BiomassModel with specified backbone.

    Args:
        backbone_name: Name of the backbone (e.g., 'dinov2_vitb14', 'dinov2_vitl14')
        pretrained: Whether to load pretrained weights
        extract_layers: Which transformer blocks to extract features from
        fusion_type: How to fuse multi-scale features
        head_hidden_dims: Hidden dimensions for regression head
        dropout: Dropout rate
        freeze_blocks: Number of blocks to freeze
        weights_path: Optional path to local weights file

    Returns:
        BiomassModel instance
    """
    # Load backbone
    if weights_path:
        # Load from local path (for Modal/Kaggle)
        import timm
        if "vitb14" in backbone_name:
            backbone = timm.create_model(
                "vit_base_patch14_dinov2",
                pretrained=False,
                num_classes=0,
            )
            state_dict = torch.load(weights_path, map_location="cpu")
            backbone.load_state_dict(state_dict, strict=False)
        elif "vitl14" in backbone_name:
            backbone = timm.create_model(
                "vit_large_patch14_dinov2",
                pretrained=False,
                num_classes=0,
            )
            state_dict = torch.load(weights_path, map_location="cpu")
            backbone.load_state_dict(state_dict, strict=False)
    else:
        # Load from torch hub (requires internet)
        backbone = torch.hub.load(
            "facebookresearch/dinov2",
            backbone_name,
            pretrained=pretrained,
        )

    # Create full model
    model = BiomassModel(
        backbone=backbone,
        extract_layers=extract_layers,
        fusion_type=fusion_type,
        head_hidden_dims=head_hidden_dims,
        dropout=dropout,
        freeze_blocks=freeze_blocks,
    )

    return model
