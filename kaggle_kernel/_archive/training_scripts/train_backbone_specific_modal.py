"""
Backbone-Specific Architectures for Biomass Prediction
=======================================================
Each backbone gets techniques suited to its architecture:

1. EVA-02 (MIM ViT): Multi-layer feature aggregation, weighted layer combination
2. ConvNeXt: FPN-style multi-scale fusion, stage-wise features
3. RADIO: Multi-teacher feature handling

Test 1 fold each. Only train all folds if CV > 0.83 (beats DINOv3).
"""

import modal
import os

# Modal setup
vol = modal.Volume.from_name("biomass-data", create_if_missing=True)
DATA_DIR = "/data"

image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install(
        "torch>=2.0.0",
        "torchvision",
        "timm>=1.0.0",
        "transformers>=4.40.0",
        "pandas",
        "numpy",
        "opencv-python-headless",
        "scikit-learn",
        "tqdm",
        "albumentations",
    )
)

app = modal.App("backbone-specific-training", image=image)


# ============================================================================
# EVA-02 Architecture: Multi-Layer Feature Aggregation
# ============================================================================
# EVA-02 is pretrained with Masked Image Modeling (MIM)
# Key insight: MIM pretraining creates rich intermediate features
# Technique: Aggregate features from multiple transformer layers with learned weights

EVA02_CODE = '''
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

class EVA02MultiLayerHead(nn.Module):
    """
    EVA-02 with multi-layer feature aggregation.

    MIM pretraining (like MAE/BEiT) creates rich intermediate representations.
    Instead of just using the last layer, we:
    1. Extract features from multiple layers (e.g., layers 12, 16, 20, 24)
    2. Learn weights to combine them
    3. Use both CLS token and spatial average
    """

    def __init__(self, n_targets=3, hidden_dim=512, dropout=0.1,
                 layer_indices=[-4, -3, -2, -1]):  # Last 4 layers
        super().__init__()

        # Load EVA-02 Large
        self.backbone = timm.create_model(
            "eva02_large_patch14_448.mim_m38m_ft_in22k_in1k",
            pretrained=True,
            num_classes=0,
        )
        self.embed_dim = self.backbone.embed_dim  # 1024 for Large
        self.layer_indices = layer_indices
        self.num_layers = len(layer_indices)

        # Learned layer weights (which layers matter most)
        self.layer_weights = nn.Parameter(torch.ones(self.num_layers) / self.num_layers)

        # Project each layer's features
        self.layer_projs = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(self.embed_dim),
                nn.Linear(self.embed_dim, hidden_dim),
                nn.GELU(),
            ) for _ in range(self.num_layers)
        ])

        # Spatial attention for patch tokens
        self.spatial_attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.GELU(),
            nn.Linear(hidden_dim // 4, 1),
        )

        # Final aggregation: CLS + weighted spatial = 2 * hidden_dim
        pooled_dim = hidden_dim * 2

        # Regression head
        self.head = nn.Sequential(
            nn.LayerNorm(pooled_dim),
            nn.Linear(pooled_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_targets),
        )

        # Freeze early layers, unfreeze last 6
        self._setup_freezing()

    def _setup_freezing(self):
        # Freeze patch embed and early blocks
        for param in self.backbone.patch_embed.parameters():
            param.requires_grad = False

        num_blocks = len(self.backbone.blocks)
        for i, block in enumerate(self.backbone.blocks):
            if i < num_blocks - 6:  # Freeze all but last 6 blocks
                for param in block.parameters():
                    param.requires_grad = False

    def forward(self, x):
        # Get intermediate features
        x = self.backbone.patch_embed(x)
        x = self.backbone._pos_embed(x)
        x = self.backbone.patch_drop(x)
        x = self.backbone.norm_pre(x)

        # Collect features from specified layers
        layer_features = []
        num_blocks = len(self.backbone.blocks)

        for i, block in enumerate(self.backbone.blocks):
            x = block(x)
            # Check if this layer index matches
            layer_idx = i - num_blocks  # Convert to negative index
            if layer_idx in self.layer_indices:
                layer_features.append(x)

        x = self.backbone.norm(x)

        # If we didn't collect all layers (edge case), use final
        while len(layer_features) < self.num_layers:
            layer_features.append(x)

        # Normalize layer weights
        weights = F.softmax(self.layer_weights, dim=0)

        # Process each layer
        cls_features = []
        spatial_features = []

        for i, (feat, proj) in enumerate(zip(layer_features, self.layer_projs)):
            proj_feat = proj(feat)
            cls_features.append(proj_feat[:, 0] * weights[i])
            spatial_features.append(proj_feat[:, 1:] * weights[i])

        # Combine across layers
        cls_combined = sum(cls_features)  # [B, hidden_dim]
        spatial_combined = sum(spatial_features)  # [B, N, hidden_dim]

        # Spatial attention pooling
        attn_logits = self.spatial_attn(spatial_combined)  # [B, N, 1]
        attn_weights = F.softmax(attn_logits, dim=1)
        spatial_pooled = (attn_weights * spatial_combined).sum(dim=1)  # [B, hidden_dim]

        # Concatenate CLS and spatial
        pooled = torch.cat([cls_combined, spatial_pooled], dim=1)

        return self.head(pooled)
'''


# ============================================================================
# ConvNeXt Architecture: FPN-Style Multi-Scale Fusion
# ============================================================================
# ConvNeXt has hierarchical features at 4 stages
# Technique: Feature Pyramid Network style fusion + multi-scale pooling

CONVNEXT_CODE = '''
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

class ConvNeXtFPNHead(nn.Module):
    """
    ConvNeXt with FPN-style multi-scale fusion.

    ConvNeXt produces hierarchical features at 4 stages:
    - Stage 1: H/4 x W/4, 192 channels (Base) / 256 (Large)
    - Stage 2: H/8 x W/8, 384 / 512 channels
    - Stage 3: H/16 x W/16, 768 / 1024 channels
    - Stage 4: H/32 x W/32, 1536 / 2048 channels

    We use FPN to combine multi-scale features for better spatial understanding.
    """

    def __init__(self, model_name="convnext_large.fb_in22k_ft_in1k",
                 n_targets=3, fpn_dim=256, hidden_dim=512, dropout=0.1):
        super().__init__()

        # Load ConvNeXt with feature extraction
        self.backbone = timm.create_model(
            model_name,
            pretrained=True,
            features_only=True,  # Return intermediate features
            out_indices=(0, 1, 2, 3),  # All 4 stages
        )

        # Get channel dimensions for each stage
        # For ConvNeXt-Large: [192, 384, 768, 1536] or [256, 512, 1024, 2048]
        dummy = torch.randn(1, 3, 384, 384)
        with torch.no_grad():
            feats = self.backbone(dummy)
        self.stage_dims = [f.shape[1] for f in feats]
        print(f"ConvNeXt stage dims: {self.stage_dims}")

        # FPN lateral connections (1x1 conv to fpn_dim)
        self.lateral_convs = nn.ModuleList([
            nn.Conv2d(dim, fpn_dim, 1) for dim in self.stage_dims
        ])

        # FPN output convs (3x3 conv after fusion)
        self.fpn_convs = nn.ModuleList([
            nn.Conv2d(fpn_dim, fpn_dim, 3, padding=1) for _ in self.stage_dims
        ])

        # Multi-scale pooling
        self.pools = nn.ModuleList([
            nn.AdaptiveAvgPool2d(1) for _ in range(4)
        ])

        # Attention over scales
        self.scale_attn = nn.Sequential(
            nn.Linear(fpn_dim * 4, fpn_dim),
            nn.GELU(),
            nn.Linear(fpn_dim, 4),
        )

        # Final head
        self.head = nn.Sequential(
            nn.LayerNorm(fpn_dim),
            nn.Linear(fpn_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_targets),
        )

        # Freeze early stages
        self._setup_freezing()

    def _setup_freezing(self):
        # Freeze stem and first 2 stages
        for name, param in self.backbone.named_parameters():
            if 'stages.0' in name or 'stages.1' in name or 'stem' in name:
                param.requires_grad = False

    def forward(self, x):
        # Get multi-scale features
        features = self.backbone(x)  # List of 4 feature maps

        # Apply lateral convs
        laterals = [conv(f) for conv, f in zip(self.lateral_convs, features)]

        # Top-down pathway (FPN)
        for i in range(len(laterals) - 2, -1, -1):
            # Upsample higher level and add
            upsampled = F.interpolate(
                laterals[i + 1],
                size=laterals[i].shape[2:],
                mode='bilinear',
                align_corners=False
            )
            laterals[i] = laterals[i] + upsampled

        # Apply FPN output convs
        fpn_outs = [conv(lat) for conv, lat in zip(self.fpn_convs, laterals)]

        # Pool each scale
        pooled = [pool(f).flatten(1) for pool, f in zip(self.pools, fpn_outs)]

        # Concatenate for attention
        concat_pooled = torch.cat(pooled, dim=1)  # [B, fpn_dim * 4]

        # Learn scale importance
        scale_weights = F.softmax(self.scale_attn(concat_pooled), dim=1)  # [B, 4]

        # Weighted combination
        stacked = torch.stack(pooled, dim=1)  # [B, 4, fpn_dim]
        weighted = (scale_weights.unsqueeze(-1) * stacked).sum(dim=1)  # [B, fpn_dim]

        return self.head(weighted)
'''


# ============================================================================
# RADIO Architecture: Multi-Teacher Feature Handling
# ============================================================================
# RADIO is distilled from CLIP + DINOv2 + SAM
# Technique: The model already combines these, we use robust aggregation

RADIO_CODE = '''
import torch
import torch.nn as nn
import torch.nn.functional as F

class RADIOHead(nn.Module):
    """
    RADIO with robust feature aggregation.

    RADIO is distilled from multiple teachers (CLIP, DINOv2, SAM).
    The features are already rich and multi-perspective.

    We use:
    1. CLS token (global semantics from CLIP/DINOv2)
    2. Spatial features with attention (spatial understanding from SAM)
    3. Register tokens if available
    """

    def __init__(self, n_targets=3, hidden_dim=512, proj_dim=256, dropout=0.1):
        super().__init__()

        # Load RADIO
        self.backbone = torch.hub.load(
            "NVlabs/RADIO",
            "radio_model",
            version="radio_v2.5-l",
            progress=True
        )
        self.embed_dim = 1280  # RADIO-L

        # Check if backbone has input_conditioner
        self.has_conditioner = hasattr(self.backbone, 'input_conditioner')

        # Feature projection
        self.proj = nn.Sequential(
            nn.LayerNorm(self.embed_dim),
            nn.Linear(self.embed_dim, proj_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )

        # Spatial attention
        self.spatial_attn = nn.Sequential(
            nn.Linear(proj_dim, proj_dim // 4),
            nn.GELU(),
            nn.Linear(proj_dim // 4, 1),
        )

        # GeM pooling parameter
        self.gem_p = nn.Parameter(torch.ones(1) * 3.0)

        # Combine CLS + spatial_attn + GeM = 3 * proj_dim
        pooled_dim = proj_dim * 3

        # Regression head
        self.head = nn.Sequential(
            nn.LayerNorm(pooled_dim),
            nn.Linear(pooled_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_targets),
        )

        # Freeze most of backbone
        self._setup_freezing()

    def _setup_freezing(self):
        # Freeze everything except last 4 blocks
        for name, param in self.backbone.named_parameters():
            param.requires_grad = False

        # Unfreeze last blocks if accessible
        if hasattr(self.backbone, 'model') and hasattr(self.backbone.model, 'blocks'):
            blocks = self.backbone.model.blocks
            for block in blocks[-4:]:
                for param in block.parameters():
                    param.requires_grad = True

    def gem_pool(self, x, p=3.0, eps=1e-6):
        """Generalized Mean Pooling"""
        return (x.clamp(min=eps).pow(p).mean(dim=1)).pow(1.0 / p)

    def forward(self, x):
        # RADIO preprocessing if needed
        if self.has_conditioner:
            x = self.backbone.input_conditioner(x)

        # Get features
        summary, features = self.backbone(x)
        # summary: [B, embed_dim] - CLS-like summary
        # features: [B, N, embed_dim] - spatial features

        # Project
        summary_proj = self.proj(summary)  # [B, proj_dim]
        features_proj = self.proj(features)  # [B, N, proj_dim]

        # Spatial attention pooling
        attn_logits = self.spatial_attn(features_proj)
        attn_weights = F.softmax(attn_logits, dim=1)
        spatial_attn = (attn_weights * features_proj).sum(dim=1)  # [B, proj_dim]

        # GeM pooling
        gem_pooled = self.gem_pool(features_proj.transpose(1, 2), self.gem_p)  # [B, proj_dim]

        # Concatenate all
        pooled = torch.cat([summary_proj, spatial_attn, gem_pooled], dim=1)

        return self.head(pooled)
'''


# ============================================================================
# 3-Stream Wrapper (for all backbones)
# ============================================================================

WRAPPER_CODE = '''
import torch
import torch.nn as nn
import torch.nn.functional as F

class ThreeStreamWrapper(nn.Module):
    """
    Wraps any single-image backbone into a 3-stream model.
    Uses variance-weighted fusion like DINOv3.
    """

    def __init__(self, backbone_class, n_targets=3, **kwargs):
        super().__init__()

        # Single backbone (shared weights)
        self.backbone = backbone_class(n_targets=n_targets, **kwargs)

        # Uncertainty heads for variance-weighted fusion
        hidden_dim = kwargs.get('hidden_dim', 512)
        self.logvar_head = nn.Sequential(
            nn.Linear(n_targets, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, n_targets),
        )

    def forward(self, left, center, right):
        # Get predictions from each stream
        pred_left = self.backbone(left)
        pred_center = self.backbone(center)
        pred_right = self.backbone(right)

        # Get uncertainty estimates
        logvar_left = torch.clamp(self.logvar_head(pred_left), -6, 3)
        logvar_center = torch.clamp(self.logvar_head(pred_center), -6, 3)
        logvar_right = torch.clamp(self.logvar_head(pred_right), -6, 3)

        # Variance-weighted fusion
        w_left = torch.exp(-logvar_left)
        w_center = torch.exp(-logvar_center)
        w_right = torch.exp(-logvar_right)
        w_sum = w_left + w_center + w_right + 1e-6

        pred_fused = (w_left * pred_left + w_center * pred_center + w_right * pred_right) / w_sum

        return pred_fused
'''


# ============================================================================
# Training Code
# ============================================================================

TRAINING_CODE = '''
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import cv2
from pathlib import Path
from sklearn.model_selection import KFold
from tqdm import tqdm
import json
import hashlib

class BiomassDataset3Stream(Dataset):
    """Dataset that returns left, center, right crops."""

    def __init__(self, df, data_dir, img_size=448, augment=False):
        self.df = df.reset_index(drop=True)
        self.data_dir = Path(data_dir)
        self.img_size = img_size
        self.augment = augment
        self.mean = np.array([0.485, 0.456, 0.406])
        self.std = np.array([0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = self.data_dir / row["image_path"]

        img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
        H, W = img.shape[:2]

        # Extract 3 crops
        if W >= 2 * H:
            crop_size = H
            left = img[:, :crop_size, :]
            center_start = (W - crop_size) // 2
            center = img[:, center_start:center_start + crop_size, :]
            right = img[:, W - crop_size:, :]
        else:
            left = center = right = img

        # Process crops
        def process(crop):
            crop = cv2.resize(crop, (self.img_size, self.img_size))

            if self.augment and np.random.random() > 0.5:
                crop = np.fliplr(crop).copy()

            crop = crop.astype(np.float32) / 255.0
            crop = (crop - self.mean) / self.std
            return torch.from_numpy(crop.transpose(2, 0, 1)).float()

        targets = torch.tensor([
            row["Dry_Clover_g"],
            row["Dry_Dead_g"],
            row["Dry_Green_g"],
        ], dtype=torch.float32)

        return {
            "left": process(left),
            "center": process(center),
            "right": process(right),
            "targets": targets,
        }


def train_epoch(model, loader, optimizer, device, scaler):
    model.train()
    total_loss = 0

    for batch in tqdm(loader, desc="Training"):
        left = batch["left"].to(device)
        center = batch["center"].to(device)
        right = batch["right"].to(device)
        targets = batch["targets"].to(device)

        optimizer.zero_grad()

        with torch.cuda.amp.autocast():
            preds = model(left, center, right)
            loss = F.mse_loss(preds, targets)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()

    return total_loss / len(loader)


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    all_preds = []
    all_targets = []

    for batch in tqdm(loader, desc="Validating"):
        left = batch["left"].to(device)
        center = batch["center"].to(device)
        right = batch["right"].to(device)
        targets = batch["targets"]

        with torch.cuda.amp.autocast():
            preds = model(left, center, right)

        all_preds.append(preds.cpu())
        all_targets.append(targets)

    preds = torch.cat(all_preds, dim=0).numpy()
    targets = torch.cat(all_targets, dim=0).numpy()

    # Clip predictions
    preds = np.clip(preds, 0, None)

    # Compute R2
    ss_res = ((targets - preds) ** 2).sum()
    ss_tot = ((targets - targets.mean(axis=0)) ** 2).sum()
    r2 = 1 - ss_res / ss_tot

    return r2


def train_backbone(backbone_name, backbone_class, config, data_dir, device):
    """Train a specific backbone configuration."""

    print(f"\\n{'='*60}")
    print(f"Training: {backbone_name}")
    print(f"{'='*60}")

    # Load data - pivot from long format to wide format
    raw_df = pd.read_csv(Path(data_dir) / "train.csv")

    # Pivot: each row is one target_name, need to convert to columns
    data_list = []
    for img_path in raw_df["image_path"].unique():
        img_rows = raw_df[raw_df["image_path"] == img_path]
        row_data = {"image_path": img_path}
        for _, row in img_rows.iterrows():
            row_data[row["target_name"]] = row["target"]
        # Only include if all 3 targets present
        if all(t in row_data for t in ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]):
            data_list.append(row_data)

    img_df = pd.DataFrame(data_list)
    target_cols = ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]

    print(f"Training images: {len(img_df)}")

    # Single fold for testing
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, val_idx = next(iter(kf.split(img_df)))

    train_data = img_df.iloc[train_idx]
    val_data = img_df.iloc[val_idx]

    print(f"Train: {len(train_data)}, Val: {len(val_data)}")

    # Datasets
    train_dataset = BiomassDataset3Stream(
        train_data, data_dir,
        img_size=config["img_size"],
        augment=True
    )
    val_dataset = BiomassDataset3Stream(
        val_data, data_dir,
        img_size=config["img_size"],
        augment=False
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    # Create model
    model = ThreeStreamWrapper(
        backbone_class,
        n_targets=config["n_targets"],
        hidden_dim=config["hidden_dim"],
        dropout=config["dropout"],
        **config.get("backbone_kwargs", {})
    ).to(device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {total_params:,} total, {trainable_params:,} trainable")

    # Optimizer with different LRs
    backbone_params = []
    head_params = []
    for name, param in model.named_parameters():
        if param.requires_grad:
            if "backbone" in name:
                backbone_params.append(param)
            else:
                head_params.append(param)

    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": config["backbone_lr"]},
        {"params": head_params, "lr": config["head_lr"]},
    ], weight_decay=config["weight_decay"])

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config["epochs"], eta_min=1e-7
    )

    scaler = torch.cuda.amp.GradScaler()

    # Training loop
    best_r2 = -float("inf")
    patience_counter = 0

    for epoch in range(config["epochs"]):
        print(f"\\nEpoch {epoch + 1}/{config['epochs']}")

        train_loss = train_epoch(model, train_loader, optimizer, device, scaler)
        val_r2 = validate(model, val_loader, device)

        scheduler.step()

        print(f"  Train Loss: {train_loss:.4f}")
        print(f"  Val R2: {val_r2:.4f}")

        if val_r2 > best_r2:
            best_r2 = val_r2
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            print(f"  New best! R2 = {best_r2:.4f}")
        else:
            patience_counter += 1
            if patience_counter >= config["patience"]:
                print(f"  Early stopping at epoch {epoch + 1}")
                break

    return best_r2, best_state
'''


@app.function(
    gpu="A100",
    timeout=7200,
    volumes={DATA_DIR: vol},
)
def train_all_backbones():
    """Train all backbone-specific architectures."""

    import torch
    import json
    from pathlib import Path

    device = torch.device("cuda")
    data_dir = Path(DATA_DIR)

    # Execute code definitions
    exec(EVA02_CODE, globals())
    exec(CONVNEXT_CODE, globals())
    exec(RADIO_CODE, globals())
    exec(WRAPPER_CODE, globals())
    exec(TRAINING_CODE, globals())

    # Baseline to beat
    BASELINE_R2 = 0.8310  # DINOv3 Joint GrassClover

    results = {}

    # ========================================================================
    # 1. EVA-02 Multi-Layer
    # ========================================================================
    eva02_config = {
        "img_size": 448,
        "batch_size": 4,
        "epochs": 20,
        "patience": 7,
        "backbone_lr": 1e-5,
        "head_lr": 1e-3,
        "weight_decay": 1e-5,
        "n_targets": 3,
        "hidden_dim": 512,
        "dropout": 0.1,
        "backbone_kwargs": {
            "layer_indices": [-4, -3, -2, -1],
        }
    }

    try:
        eva02_r2, eva02_state = train_backbone(
            "EVA02-MultiLayer",
            EVA02MultiLayerHead,
            eva02_config,
            data_dir,
            device
        )
        results["eva02_multilayer"] = {
            "r2": float(eva02_r2),
            "config": eva02_config,
            "beats_baseline": eva02_r2 > BASELINE_R2
        }

        if eva02_r2 > BASELINE_R2:
            save_path = data_dir / "eva02_multilayer_fold0.pth"
            torch.save(eva02_state, save_path)
            print(f"\\n*** EVA02 BEATS BASELINE! R2={eva02_r2:.4f} > {BASELINE_R2:.4f} ***")
        else:
            print(f"\\nEVA02 R2={eva02_r2:.4f} < baseline {BASELINE_R2:.4f}")

    except Exception as e:
        print(f"EVA02 failed: {e}")
        results["eva02_multilayer"] = {"error": str(e)}

    # Clear memory
    torch.cuda.empty_cache()

    # ========================================================================
    # 2. ConvNeXt FPN
    # ========================================================================
    convnext_config = {
        "img_size": 384,
        "batch_size": 4,
        "epochs": 20,
        "patience": 7,
        "backbone_lr": 1e-5,
        "head_lr": 1e-3,
        "weight_decay": 1e-5,
        "n_targets": 3,
        "hidden_dim": 512,
        "dropout": 0.1,
        "backbone_kwargs": {
            "model_name": "convnext_large.fb_in22k_ft_in1k",
            "fpn_dim": 256,
        }
    }

    try:
        convnext_r2, convnext_state = train_backbone(
            "ConvNeXt-FPN",
            ConvNeXtFPNHead,
            convnext_config,
            data_dir,
            device
        )
        results["convnext_fpn"] = {
            "r2": float(convnext_r2),
            "config": convnext_config,
            "beats_baseline": convnext_r2 > BASELINE_R2
        }

        if convnext_r2 > BASELINE_R2:
            save_path = data_dir / "convnext_fpn_fold0.pth"
            torch.save(convnext_state, save_path)
            print(f"\\n*** ConvNeXt BEATS BASELINE! R2={convnext_r2:.4f} > {BASELINE_R2:.4f} ***")
        else:
            print(f"\\nConvNeXt R2={convnext_r2:.4f} < baseline {BASELINE_R2:.4f}")

    except Exception as e:
        print(f"ConvNeXt failed: {e}")
        results["convnext_fpn"] = {"error": str(e)}

    # Clear memory
    torch.cuda.empty_cache()

    # ========================================================================
    # 3. RADIO
    # ========================================================================
    radio_config = {
        "img_size": 512,
        "batch_size": 4,
        "epochs": 20,
        "patience": 7,
        "backbone_lr": 1e-5,
        "head_lr": 1e-3,
        "weight_decay": 1e-5,
        "n_targets": 3,
        "hidden_dim": 512,
        "dropout": 0.1,
        "backbone_kwargs": {
            "proj_dim": 256,
        }
    }

    try:
        radio_r2, radio_state = train_backbone(
            "RADIO",
            RADIOHead,
            radio_config,
            data_dir,
            device
        )
        results["radio"] = {
            "r2": float(radio_r2),
            "config": radio_config,
            "beats_baseline": radio_r2 > BASELINE_R2
        }

        if radio_r2 > BASELINE_R2:
            save_path = data_dir / "radio_fold0.pth"
            torch.save(radio_state, save_path)
            print(f"\\n*** RADIO BEATS BASELINE! R2={radio_r2:.4f} > {BASELINE_R2:.4f} ***")
        else:
            print(f"\\nRADIO R2={radio_r2:.4f} < baseline {BASELINE_R2:.4f}")

    except Exception as e:
        print(f"RADIO failed: {e}")
        results["radio"] = {"error": str(e)}

    # ========================================================================
    # Summary
    # ========================================================================
    print("\\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)
    print(f"Baseline (DINOv3 Joint): {BASELINE_R2:.4f}")
    print()

    for name, res in results.items():
        if "error" in res:
            print(f"  {name}: ERROR - {res['error']}")
        else:
            status = "✓ BEATS BASELINE" if res["beats_baseline"] else "✗ Below baseline"
            print(f"  {name}: R2 = {res['r2']:.4f} {status}")

    # Save results
    results_path = data_dir / "backbone_specific_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    vol.commit()

    return results


@app.local_entrypoint()
def main():
    results = train_all_backbones.remote()
    print("\nResults:", results)
