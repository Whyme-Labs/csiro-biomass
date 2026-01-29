"""
DINOv2 V16 Split Inference - No Aspect Distortion
==================================================
Split 2000x1000 image into left and right 1000x1000 halves.
Each half resized to 518x518 (preserves 1:1 aspect ratio).

CV Score: 0.8014 (NEW BEST!)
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
print("DINOv2 V16 Split Inference - No Aspect Distortion")
print("=" * 60)

# Paths
DATA_DIR = Path("/kaggle/input/csiro-biomass")
WEIGHTS_DIR = Path("/kaggle/input/dinov2-v16-split-weights")
BACKBONE_DIR = Path("/kaggle/input/dinov2-large-pretrained")

# Config (must match training exactly)
CONFIG = {
    "img_size": 518,
    "n_targets": 3,
    "hidden_dim": 512,
    "proj_dim": 256,
    "patch_hidden": 128,
    "dropout": 0.1,
    "model_name": "vit_large_patch14_dinov2.lvd142m",
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")


class DINOv2TwoStreamSplit(nn.Module):
    """2-stream with left/right image split and shared heads."""
    def __init__(self, model_name, n_targets=3, hidden_dim=512, proj_dim=256,
                 patch_hidden=128, dropout=0.1):
        super().__init__()

        # Load DINOv2 backbone
        self.backbone = timm.create_model(model_name, pretrained=False, num_classes=0)
        self.embed_dim = self.backbone.embed_dim
        self.n_targets = n_targets

        # SHARED projection layer
        self.proj_layer = nn.Sequential(
            nn.LayerNorm(self.embed_dim),
            nn.Linear(self.embed_dim, proj_dim)
        )

        # SHARED density head
        self.density_head = nn.Sequential(
            nn.Linear(proj_dim, patch_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(patch_hidden, n_targets),
            nn.Softplus()
        )

        # Pooled dim: CLS + avg + saliency = 3 * proj_dim
        pooled_dim = proj_dim * 3

        # SHARED heteroscedastic heads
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
        """Extract features using norm-based saliency."""
        features = self.backbone.forward_features(x)

        # Extract CLS and patches
        if hasattr(self.backbone, 'num_prefix_tokens'):
            cls_token = features[:, 0]
            patch_tokens = features[:, self.backbone.num_prefix_tokens:]
        else:
            cls_token = features[:, 0]
            patch_tokens = features[:, 1:]

        # Norm-based saliency
        patch_norms = patch_tokens.norm(dim=-1)
        patch_norms = patch_norms.clamp_min(1e-9)
        saliency_weights = patch_norms / patch_norms.sum(dim=-1, keepdim=True)

        # Project
        patch_proj = self.proj_layer(patch_tokens)
        cls_proj = self.proj_layer(cls_token)

        # Pooling
        avg_pool = patch_proj.mean(dim=1)
        saliency_pool = torch.einsum('bn,bnd->bd', saliency_weights, patch_proj)

        pooled = torch.cat([cls_proj, avg_pool, saliency_pool], dim=1)

        return pooled, patch_proj, saliency_weights

    def forward(self, left_img, right_img):
        """Forward pass for left and right halves."""
        # Extract features for left half
        pooled_left, patches_left, saliency_left = self._extract_features(left_img)

        # Extract features for right half
        pooled_right, patches_right, saliency_right = self._extract_features(right_img)

        # Per-patch density predictions
        density_left = self.density_head(patches_left)
        density_right = self.density_head(patches_right)

        # Patch predictions (no token dropout at inference)
        patch_pred_left = torch.einsum('bn,bnt->bt', saliency_left, density_left)
        patch_pred_right = torch.einsum('bn,bnt->bt', saliency_right, density_right)

        # Heteroscedastic predictions
        mu_left = self.mean_head(pooled_left)
        mu_right = self.mean_head(pooled_right)

        logvar_left = torch.clamp(self.logvar_head(pooled_left), -6, 3)
        logvar_right = torch.clamp(self.logvar_head(pooled_right), -6, 3)

        # Variance-weighted fusion
        w_left = torch.exp(-logvar_left)
        w_right = torch.exp(-logvar_right)
        w_sum = w_left + w_right + 1e-6

        # Fused predictions
        mu_fused = (w_left * mu_left + w_right * mu_right) / w_sum
        patch_pred_fused = (w_left * patch_pred_left + w_right * patch_pred_right) / w_sum

        final_pred = (mu_fused + patch_pred_fused) / 2

        return final_pred


def preprocess_image_split(img_path, img_size=518):
    """Load image and split into left and right halves."""
    img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)

    H, W = img.shape[:2]

    # Handle panoramic images (W >= 2*H)
    if W >= 2 * H:
        mid = W // 2
        left_half = img[:, :mid, :]   # Left half: 1000x1000
        right_half = img[:, mid:, :]  # Right half: 1000x1000
    else:
        # Fallback for non-panoramic images
        left_half = img
        right_half = img

    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    def process_half(half):
        half = cv2.resize(half, (img_size, img_size))
        half = (half.astype(np.float32) / 255.0 - mean) / std
        half = torch.from_numpy(half).permute(2, 0, 1).float()
        return half

    left_tensor = process_half(left_half)
    right_tensor = process_half(right_half)

    return left_tensor, right_tensor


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

    model = DINOv2TwoStreamSplit(
        CONFIG["model_name"],
        n_targets=CONFIG["n_targets"],
        hidden_dim=CONFIG["hidden_dim"],
        proj_dim=CONFIG["proj_dim"],
        patch_hidden=CONFIG["patch_hidden"],
        dropout=CONFIG["dropout"]
    )

    # Load pretrained backbone first
    if pretrained_state:
        missing, unexpected = model.backbone.load_state_dict(pretrained_state, strict=False)
        print(f"  Backbone: {len(missing)} missing, {len(unexpected)} unexpected")

    # Load trained weights
    weight_path = WEIGHTS_DIR / f"dinov2_v16_split_fold{fold}.pth"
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
            left, right = preprocess_image_split(full_path, CONFIG["img_size"])
            left = left.unsqueeze(0).to(device)
            right = right.unsqueeze(0).to(device)

            with torch.cuda.amp.autocast():
                pred = model(left, right)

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
