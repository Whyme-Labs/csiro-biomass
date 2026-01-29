"""
DINOv2 V15d Inference - Stable Corrected Implementation
=======================================================
Uses true norm1 QKV attention and per-stream heads.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import cv2
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
import gc

print("=" * 60)
print("DINOv2 V15d Inference")
print("=" * 60)

# Paths
DATA_DIR = Path("/kaggle/input/csiro-biomass")
WEIGHTS_DIR = Path("/kaggle/input/dinov2-v15d-weights")
BACKBONE_DIR = Path("/kaggle/input/dinov2-large-pretrained")

# Config (must match training exactly)
CONFIG = {
    "img_size": 518,
    "n_targets": 3,
    "hidden_dim": 512,
    "patch_hidden": 128,
    "dropout": 0.1,
    "model_name": "vit_large_patch14_dinov2.lvd142m",
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")


class DINOv2V15dStable(nn.Module):
    """V15d with true norm1 QKV attention and per-stream heads."""
    def __init__(self, model_name, n_targets=3, hidden_dim=512, patch_hidden=128, dropout=0.1):
        super().__init__()

        # Load DINOv2 backbone
        self.backbone = timm.create_model(model_name, pretrained=False, num_classes=0)
        self.embed_dim = self.backbone.embed_dim
        self.n_targets = n_targets

        # Patchwise Density Heads (per stream)
        self.patch_density_left = nn.Sequential(
            nn.Linear(self.embed_dim, patch_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(patch_hidden, n_targets),
            nn.Softplus()
        )
        self.patch_density_right = nn.Sequential(
            nn.Linear(self.embed_dim, patch_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(patch_hidden, n_targets),
            nn.Softplus()
        )

        # Heteroscedastic Heads (per stream)
        pooled_dim = self.embed_dim * 3

        self.mean_head_left = nn.Sequential(
            nn.Linear(pooled_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_targets)
        )
        self.logvar_head_left = nn.Sequential(
            nn.Linear(pooled_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_targets)
        )

        self.mean_head_right = nn.Sequential(
            nn.Linear(pooled_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_targets)
        )
        self.logvar_head_right = nn.Sequential(
            nn.Linear(pooled_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_targets)
        )

    def _compute_attention_weights(self, x):
        """Compute attention weights using norm1(x)."""
        last_block = self.backbone.blocks[-1]
        attn = last_block.attn

        # Apply norm1 BEFORE qkv projection
        x_normed = last_block.norm1(x)

        B, N, C = x_normed.shape
        qkv = attn.qkv(x_normed).reshape(B, N, 3, attn.num_heads, C // attn.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        scale = (C // attn.num_heads) ** -0.5
        attn_weights = (q @ k.transpose(-2, -1)) * scale
        attn_weights = attn_weights.softmax(dim=-1)

        # Get CLS→patch attention
        cls_to_patch_attn = attn_weights[:, :, 0, 1:].mean(dim=1)

        return cls_to_patch_attn

    def _extract_features(self, pixel_values):
        """Extract features with attention pooling."""
        x = self.backbone.patch_embed(pixel_values)
        x = self.backbone._pos_embed(x)
        x = self.backbone.patch_drop(x)
        x = self.backbone.norm_pre(x)

        # Pass through all blocks EXCEPT last
        for blk in self.backbone.blocks[:-1]:
            x = blk(x)

        # Compute attention weights with norm1
        attn_weights = self._compute_attention_weights(x)

        # Apply last block
        x = self.backbone.blocks[-1](x)
        x = self.backbone.norm(x)

        # Extract CLS and patch tokens
        cls_token = x[:, 0]
        patch_tokens = x[:, 1:]

        # Pooling
        avg_pool = patch_tokens.mean(dim=1)
        attn_pool = torch.einsum('bn,bnd->bd', attn_weights, patch_tokens)

        pooled = torch.cat([cls_token, avg_pool, attn_pool], dim=1)

        return pooled, patch_tokens, attn_weights

    def forward(self, x_left, x_right):
        """Forward pass for left and right augmented views."""
        # Extract features
        pooled_left, patches_left, attn_left = self._extract_features(x_left)
        pooled_right, patches_right, attn_right = self._extract_features(x_right)

        # Compute density (no token dropout at inference)
        density_left = self.patch_density_left(patches_left)
        density_right = self.patch_density_right(patches_right)

        # Attention-weighted aggregation
        patch_pred_left = torch.einsum('bn,bnt->bt', attn_left, density_left)
        patch_pred_right = torch.einsum('bn,bnt->bt', attn_right, density_right)

        # Heteroscedastic predictions
        mu_left = self.mean_head_left(pooled_left)
        logvar_left = self.logvar_head_left(pooled_left).clamp(-10, 10)
        mu_right = self.mean_head_right(pooled_right)
        logvar_right = self.logvar_head_right(pooled_right).clamp(-10, 10)

        # Inverse-variance weighting
        w_left = torch.exp(-logvar_left)
        w_right = torch.exp(-logvar_right)
        w_sum = w_left + w_right + 1e-6

        # Fused predictions
        mu_fused = (w_left * mu_left + w_right * mu_right) / w_sum
        patch_pred_fused = (w_left * patch_pred_left + w_right * patch_pred_right) / w_sum

        final_pred = (mu_fused + patch_pred_fused) / 2

        return final_pred


def preprocess_image(img_path, img_size=518):
    """Load and preprocess image (same augmented view for both streams)."""
    img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (img_size, img_size))

    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    img = (img.astype(np.float32) / 255.0 - mean) / std
    img = torch.from_numpy(img).permute(2, 0, 1).float()

    return img


# Load pretrained backbone weights
print("Loading DINOv2-Large pretrained weights...")
backbone_path = BACKBONE_DIR / "pytorch_model.bin"
if backbone_path.exists():
    pretrained_state = torch.load(backbone_path, map_location="cpu")
    print(f"  Loaded pretrained weights: {len(pretrained_state)} keys")
else:
    print("  WARNING: Pretrained backbone not found, using random init")
    pretrained_state = None

# Load test data
test_df = pd.read_csv(DATA_DIR / "test.csv")
test_images = test_df["image_path"].unique().tolist()
print(f"Test images: {len(test_images)}")

all_fold_preds = []

for fold in range(5):
    print(f"\n--- Fold {fold} ---")

    model = DINOv2V15dStable(
        CONFIG["model_name"],
        n_targets=CONFIG["n_targets"],
        hidden_dim=CONFIG["hidden_dim"],
        patch_hidden=CONFIG["patch_hidden"],
        dropout=CONFIG["dropout"]
    )

    # Load pretrained backbone first
    if pretrained_state:
        missing, unexpected = model.backbone.load_state_dict(pretrained_state, strict=False)
        print(f"  Backbone: {len(missing)} missing, {len(unexpected)} unexpected")

    # Load trained weights
    weight_path = WEIGHTS_DIR / f"dinov2_v15d_fold{fold}.pth"
    if weight_path.exists():
        state_dict = torch.load(weight_path, map_location="cpu")
        model.load_state_dict(state_dict, strict=True)
        print(f"  Loaded fold {fold} weights: {len(state_dict)} keys")
    else:
        print(f"  WARNING: Fold {fold} weights not found!")
        continue

    model = model.to(device)
    model.eval()

    fold_preds = []

    with torch.no_grad():
        for img_path in tqdm(test_images, desc=f"Fold {fold}"):
            full_path = DATA_DIR / img_path
            img = preprocess_image(full_path, CONFIG["img_size"])
            img = img.unsqueeze(0).to(device)

            with torch.cuda.amp.autocast():
                # Use same image for both streams (inference mode)
                pred = model(img, img)

            fold_preds.append(pred.cpu().numpy()[0])

    all_fold_preds.append(np.array(fold_preds))

    del model
    gc.collect()
    torch.cuda.empty_cache()

# Average predictions
print("\nAveraging predictions across folds...")
preds = np.mean(all_fold_preds, axis=0)
print(f"Final predictions shape: {preds.shape}")

# Build predictions dict
image_predictions = {}
for i, img_path in enumerate(test_images):
    image_predictions[img_path] = {
        "Dry_Clover_g": float(np.clip(preds[i, 0], 0, None)),
        "Dry_Dead_g": float(np.clip(preds[i, 1], 0, None)),
        "Dry_Green_g": float(np.clip(preds[i, 2], 0, None)),
    }
    image_predictions[img_path]["GDM_g"] = (
        image_predictions[img_path]["Dry_Green_g"] +
        image_predictions[img_path]["Dry_Clover_g"]
    )
    image_predictions[img_path]["Dry_Total_g"] = (
        image_predictions[img_path]["Dry_Green_g"] +
        image_predictions[img_path]["Dry_Dead_g"] +
        image_predictions[img_path]["Dry_Clover_g"]
    )

# Create submission
submission = []
for _, row in test_df.iterrows():
    sample_id = row["sample_id"]
    img_path = row["image_path"]
    target_name = row["target_name"]
    pred_value = image_predictions[img_path][target_name]
    submission.append({"sample_id": sample_id, "target": pred_value})

submission_df = pd.DataFrame(submission)
submission_df.to_csv("submission.csv", index=False)
print(f"\nSubmission saved! Shape: {submission_df.shape}")
print(submission_df.head())
