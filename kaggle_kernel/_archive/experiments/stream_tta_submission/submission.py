"""
Stream-TTA Submission - V17 3-Stream with Multiple Slice Offsets
================================================================
Cheap robustness without retraining!

Strategy:
- Instead of fixed crops (left, center, right), use multiple offset positions
- Shift each base position by ±offset pixels (e.g., ±125, ±250)
- Average predictions across all shifted positions

Base positions (for 2000px wide, 1000px crop):
- Left: 0
- Center: 500
- Right: 1000

With ±125 offset TTA:
- Left: [-125, 0, 125] → clipped to valid range
- Center: [375, 500, 625]
- Right: [875, 1000, 1125] → clipped

This gives 3x more predictions per image for averaging.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import pandas as pd
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import gc

print("=" * 60)
print("Stream-TTA: V17 3-Stream with Multiple Slice Offsets")
print("=" * 60)

# Paths
DATA_DIR = Path("/kaggle/input/csiro-biomass")
WEIGHTS_DIR = Path("/kaggle/input/dinov2-v17-3stream-weights")
BACKBONE_DIR = Path("/kaggle/input/dinov2-large-pretrained")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# TTA Configuration
TTA_OFFSETS = [-125, 0, 125]  # Pixel shifts for each base position
# TTA_OFFSETS = [-250, -125, 0, 125, 250]  # More aggressive TTA (slower)

# Model Config
CONFIG = {
    "img_size": 518,
    "n_targets": 3,
    "hidden_dim": 512,
    "proj_dim": 256,
    "patch_hidden": 128,
    "dropout": 0.1,
    "token_dropout": 0.3,
    "model_name": "vit_large_patch14_dinov2.lvd142m",
}


class DINOv2ThreeStream(nn.Module):
    """V17 3-Stream model - matches training exactly."""

    def __init__(self, model_name, n_targets=3, hidden_dim=512, proj_dim=256,
                 patch_hidden=128, dropout=0.1, token_dropout=0.3):
        super().__init__()

        self.backbone = timm.create_model(model_name, pretrained=False, num_classes=0)
        self.embed_dim = self.backbone.embed_dim
        self.n_targets = n_targets
        self.token_dropout = token_dropout

        self.proj_layer = nn.Sequential(
            nn.LayerNorm(self.embed_dim),
            nn.Linear(self.embed_dim, proj_dim)
        )
        self.density_head = nn.Sequential(
            nn.Linear(proj_dim, patch_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(patch_hidden, n_targets),
            nn.Softplus()
        )

        pooled_dim = proj_dim * 3
        self.mean_head = nn.Sequential(
            nn.Linear(pooled_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_targets)
        )
        self.logvar_head = nn.Sequential(
            nn.Linear(pooled_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_targets)
        )

    def _extract_features(self, x):
        features = self.backbone.forward_features(x)
        if hasattr(self.backbone, 'num_prefix_tokens'):
            cls_token = features[:, 0]
            patch_tokens = features[:, self.backbone.num_prefix_tokens:]
        else:
            cls_token = features[:, 0]
            patch_tokens = features[:, 1:]

        patch_norms = patch_tokens.norm(dim=-1).clamp_min(1e-9)
        saliency_weights = patch_norms / patch_norms.sum(dim=-1, keepdim=True)

        patch_proj = self.proj_layer(patch_tokens)
        cls_proj = self.proj_layer(cls_token)
        avg_pool = patch_proj.mean(dim=1)
        saliency_pool = torch.einsum('bn,bnd->bd', saliency_weights, patch_proj)
        pooled = torch.cat([cls_proj, avg_pool, saliency_pool], dim=1)

        return pooled, patch_proj, saliency_weights

    def forward(self, left_img, center_img, right_img):
        pooled_left, patches_left, saliency_left = self._extract_features(left_img)
        pooled_center, patches_center, saliency_center = self._extract_features(center_img)
        pooled_right, patches_right, saliency_right = self._extract_features(right_img)

        density_left = self.density_head(patches_left)
        density_center = self.density_head(patches_center)
        density_right = self.density_head(patches_right)

        patch_pred_left = torch.einsum('bn,bnt->bt', saliency_left, density_left)
        patch_pred_center = torch.einsum('bn,bnt->bt', saliency_center, density_center)
        patch_pred_right = torch.einsum('bn,bnt->bt', saliency_right, density_right)

        mu_left = self.mean_head(pooled_left)
        mu_center = self.mean_head(pooled_center)
        mu_right = self.mean_head(pooled_right)

        logvar_left = torch.clamp(self.logvar_head(pooled_left), -6, 3)
        logvar_center = torch.clamp(self.logvar_head(pooled_center), -6, 3)
        logvar_right = torch.clamp(self.logvar_head(pooled_right), -6, 3)

        w_left = torch.exp(-logvar_left)
        w_center = torch.exp(-logvar_center)
        w_right = torch.exp(-logvar_right)

        w_sum = w_left + w_center + w_right + 1e-6
        mu_fused = (w_left * mu_left + w_center * mu_center + w_right * mu_right) / w_sum
        patch_fused = (w_left * patch_pred_left + w_center * patch_pred_center + w_right * patch_pred_right) / w_sum

        pred = (mu_fused + patch_fused) / 2
        return pred


def preprocess_with_tta(img_path, img_size=518, offsets=None):
    """
    Generate multiple crop sets with different offsets for TTA.

    Returns: List of (left, center, right) tensor tuples
    """
    if offsets is None:
        offsets = [0]  # No TTA

    img = np.array(Image.open(img_path).convert("RGB"))
    h, w = img.shape[:2]
    crop_w = h  # Square crop

    # Base positions
    base_left = 0
    base_center = (w - crop_w) // 2
    base_right = w - crop_w

    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    all_crops = []

    for offset in offsets:
        # Apply offset to each position, clip to valid range
        left_start = max(0, min(base_left + offset, w - crop_w))
        center_start = max(0, min(base_center + offset, w - crop_w))
        right_start = max(0, min(base_right + offset, w - crop_w))

        # Extract crops
        left_crop = img[:, left_start:left_start + crop_w]
        center_crop = img[:, center_start:center_start + crop_w]
        right_crop = img[:, right_start:right_start + crop_w]

        # Resize and normalize
        crops = []
        for crop in [left_crop, center_crop, right_crop]:
            resized = np.array(Image.fromarray(crop).resize((img_size, img_size), Image.LANCZOS))
            norm = (resized.astype(np.float32) / 255.0 - mean) / std
            tensor = torch.from_numpy(norm.transpose(2, 0, 1)).float()
            crops.append(tensor)

        all_crops.append(tuple(crops))

    return all_crops


# Load test data
test_df = pd.read_csv(DATA_DIR / "test.csv")
test_images = test_df["image_path"].unique().tolist()
print(f"Test images: {len(test_images)}")
print(f"TTA offsets: {TTA_OFFSETS} ({len(TTA_OFFSETS)} positions per crop)")
print(f"Total forward passes per image per fold: {len(TTA_OFFSETS)}")

# Inference with 5-fold ensemble + TTA
all_fold_preds = []

for fold in range(5):
    print(f"\n--- Fold {fold} ---")

    model = DINOv2ThreeStream(
        CONFIG["model_name"],
        n_targets=CONFIG["n_targets"],
        hidden_dim=CONFIG["hidden_dim"],
        proj_dim=CONFIG["proj_dim"],
        patch_hidden=CONFIG["patch_hidden"],
        dropout=CONFIG["dropout"],
        token_dropout=CONFIG["token_dropout"]
    ).to(device)

    # Load backbone
    backbone_path = BACKBONE_DIR / "dinov2_vitl14_pretrain.pth"
    if backbone_path.exists():
        state_dict = torch.load(backbone_path, map_location="cpu")
        model.backbone.load_state_dict(state_dict, strict=False)

    # Load trained weights
    weight_path = WEIGHTS_DIR / f"dinov2_v17_3stream_fold{fold}.pth"
    if weight_path.exists():
        state_dict = torch.load(weight_path, map_location=device)
        model.load_state_dict(state_dict, strict=True)
        print(f"  Loaded fold {fold}")
    else:
        print(f"  WARNING: Fold {fold} not found!")
        del model
        gc.collect()
        torch.cuda.empty_cache()
        continue

    model.eval()
    fold_preds = []

    with torch.no_grad():
        for img_path in tqdm(test_images, desc=f"Fold {fold} (TTA x{len(TTA_OFFSETS)})"):
            full_path = DATA_DIR / img_path

            # Get all TTA crop sets
            tta_crops = preprocess_with_tta(full_path, CONFIG["img_size"], TTA_OFFSETS)

            # Accumulate predictions from all TTA positions
            tta_preds = []
            for left_t, center_t, right_t in tta_crops:
                left_t = left_t.unsqueeze(0).to(device)
                center_t = center_t.unsqueeze(0).to(device)
                right_t = right_t.unsqueeze(0).to(device)

                with torch.amp.autocast('cuda'):
                    pred = model(left_t, center_t, right_t)

                pred_np = torch.clamp(pred, 0, None).cpu().numpy()[0]
                tta_preds.append(pred_np)

            # Average across TTA positions
            avg_pred = np.mean(tta_preds, axis=0)
            fold_preds.append(avg_pred)

    all_fold_preds.append(np.array(fold_preds))

    del model
    gc.collect()
    torch.cuda.empty_cache()

# Average predictions across folds
print("\nAveraging predictions across folds...")
if len(all_fold_preds) > 0:
    final_preds = np.mean(all_fold_preds, axis=0)
else:
    print("ERROR: No fold predictions available!")
    final_preds = np.zeros((len(test_images), 3))

print(f"Final predictions shape: {final_preds.shape}")

# Build predictions dict
image_predictions = {}
for i, img_path in enumerate(test_images):
    clover, dead, green = final_preds[i]
    total = clover + dead + green
    gdm = clover + green

    image_predictions[img_path] = {
        "Dry_Clover_g": float(clover),
        "Dry_Dead_g": float(dead),
        "Dry_Green_g": float(green),
        "Dry_Total_g": float(total),
        "GDM_g": float(gdm)
    }

# Create submission
print("\nCreating submission...")
submission = []
for _, row in test_df.iterrows():
    sample_id = row["sample_id"]
    img_path = row["image_path"]
    target_name = row["target_name"]
    pred_value = image_predictions[img_path][target_name]
    submission.append({"sample_id": sample_id, "target": pred_value})

submission_df = pd.DataFrame(submission)
submission_df.to_csv("submission.csv", index=False)

print(f"\nSubmission saved: {len(submission_df)} rows")
print(submission_df.head())

print("\n--- Prediction Statistics ---")
for target in ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g", "Dry_Total_g", "GDM_g"]:
    vals = [p[target] for p in image_predictions.values()]
    print(f"{target}: mean={np.mean(vals):.2f}, std={np.std(vals):.2f}")

print("\n" + "=" * 60)
print(f"DONE - Stream-TTA with {len(TTA_OFFSETS)} offsets")
print("=" * 60)
