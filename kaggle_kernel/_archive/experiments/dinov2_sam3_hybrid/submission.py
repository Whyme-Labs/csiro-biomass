"""
DINOv2-SAM3 Hybrid Inference Script for Kaggle
===============================================
Matches training architecture exactly:
- DINOv2-Large 2-stream (left/right splits)
- SAM3-style weighted pooling using vegetation masks
- Vegetation index branch
- Constraint enforcement: GDM = Green + Clover, Total = Green + Dead + Clover

Target: 0.70+ LB
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
from transformers import Dinov2Model

# Paths
DATA_DIR = Path("/kaggle/input/csiro-biomass")
WEIGHTS_DIR = Path("/kaggle/input/dinov2-sam3-hybrid-weights")
DINOV2_DIR = Path("/kaggle/input/dinov2-large-hf")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 448
BATCH_SIZE = 1

# =========================================
# Vegetation Indices - SAME AS TRAINING
# =========================================
def compute_veg_indices(img):
    """Compute vegetation indices from RGB image"""
    img_float = img.astype(np.float32) / 255.0
    R, G, B = img_float[:,:,0], img_float[:,:,1], img_float[:,:,2]
    eps = 1e-6

    exg = np.clip((2*G - R - B + 1) / 2, 0, 1)
    vari = np.clip(((G - R) / (G + R - B + eps) + 1) / 2, 0, 1)
    gli = np.clip(((2*G - R - B) / (2*G + R + B + eps) + 1) / 2, 0, 1)

    return np.stack([exg, vari, gli], axis=-1)


def compute_vegetation_masks(img):
    """
    Compute vegetation masks using vegetation indices as proxy.
    Returns: (H, W, 4) masks for [grass, clover, dead, plant]
    """
    img_float = img.astype(np.float32) / 255.0
    R, G, B = img_float[:,:,0], img_float[:,:,1], img_float[:,:,2]
    eps = 1e-6

    exg = 2*G - R - B
    ngrdi = (G - R) / (G + R + eps)
    dead_idx = np.clip((R - G) / (R + G + eps), 0, 1)

    grass_mask = np.clip(exg * 2 + 0.5, 0, 1)
    clover_mask = np.clip(exg * 1.5 + ngrdi, 0, 1)
    dead_mask = np.clip(dead_idx * 2, 0, 1)
    plant_mask = np.clip(grass_mask + clover_mask + dead_mask * 0.5, 0, 1)

    return np.stack([grass_mask, clover_mask, dead_mask, plant_mask], axis=-1)


# =========================================
# Model Architecture - SAME AS TRAINING
# =========================================
class VegIndexEncoder(nn.Module):
    """Lightweight encoder for vegetation indices"""
    def __init__(self, in_channels=3, out_dim=256):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(128, out_dim)

    def forward(self, x):
        x = self.conv(x)
        x = x.flatten(1)
        return self.fc(x)


class DINOv2SAM3Hybrid(nn.Module):
    """
    Hybrid model - MUST MATCH TRAINING EXACTLY
    """
    def __init__(
        self,
        dinov2_path,
        n_targets=3,
        hidden_dim=512,
        dropout=0.3,
        veg_dim=256,
    ):
        super().__init__()

        # Load DINOv2 from local path
        print(f"Loading DINOv2 from {dinov2_path}...")
        self.dinov2 = Dinov2Model.from_pretrained(dinov2_path, local_files_only=True)
        self.embed_dim = self.dinov2.config.hidden_size  # 1024 for large

        # Freeze DINOv2
        for param in self.dinov2.parameters():
            param.requires_grad = False

        # Vegetation index encoder
        self.veg_encoder = VegIndexEncoder(in_channels=3, out_dim=veg_dim)

        # Mask attention projection
        self.mask_proj = nn.Sequential(
            nn.Linear(4, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

        # Total feature dim
        total_dim = self.embed_dim * 4 * 2 + veg_dim * 2

        # Regression head
        self.head = nn.Sequential(
            nn.LayerNorm(total_dim),
            nn.Dropout(dropout),
            nn.Linear(total_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim, n_targets),
        )

    def pool_tokens(self, outputs, mask=None):
        """Pool DINOv2 patch tokens with optional mask weighting"""
        last_hidden = outputs.last_hidden_state
        cls_token = last_hidden[:, 0]
        patch_tokens = last_hidden[:, 1:]

        avg_pool = patch_tokens.mean(dim=1)
        max_pool = patch_tokens.max(dim=1)[0]

        if mask is not None:
            B, C, H, W = mask.shape
            mask_flat = mask.permute(0, 2, 3, 1).reshape(B, H*W, C)
            attn_weights = self.mask_proj(mask_flat).squeeze(-1)
            attn_weights = F.softmax(attn_weights, dim=-1)
            weighted_pool = torch.einsum("bn,bnd->bd", attn_weights, patch_tokens)
        else:
            weighted_pool = avg_pool

        return torch.cat([cls_token, avg_pool, max_pool, weighted_pool], dim=1)

    def forward(self, left, right, mask_left, mask_right, veg_left, veg_right):
        """Forward pass"""
        with torch.no_grad():
            out_left = self.dinov2(pixel_values=left)
            out_right = self.dinov2(pixel_values=right)

        feat_left = self.pool_tokens(out_left, mask_left)
        feat_right = self.pool_tokens(out_right, mask_right)

        veg_feat_left = self.veg_encoder(veg_left)
        veg_feat_right = self.veg_encoder(veg_right)

        combined = torch.cat([
            feat_left, feat_right,
            veg_feat_left, veg_feat_right
        ], dim=1)

        out = self.head(combined)
        return F.softplus(out)


# =========================================
# Preprocessing
# =========================================
def split_into_squares(img):
    """Split rectangular image into two square crops (top/bottom or left/right)"""
    H, W, C = img.shape

    if W >= H:
        # Landscape: split left/right
        left = img[:, :H, :]
        right = img[:, W-H:, :]
    else:
        # Portrait: split top/bottom
        left = img[:W, :, :]   # top square
        right = img[H-W:, :, :]  # bottom square

    return left, right


def preprocess_image(img_path):
    """Load and preprocess image - MUST MATCH TRAINING EXACTLY"""
    img = cv2.imread(str(img_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Compute vegetation indices and masks
    veg_indices = compute_veg_indices(img)
    veg_masks = compute_vegetation_masks(img)

    # Split into squares
    left, right = split_into_squares(img)
    mask_left, mask_right = split_into_squares(veg_masks)
    veg_left, veg_right = split_into_squares(veg_indices)

    # Resize
    left = cv2.resize(left, (IMG_SIZE, IMG_SIZE))
    right = cv2.resize(right, (IMG_SIZE, IMG_SIZE))
    mask_left = cv2.resize(mask_left, (IMG_SIZE // 14, IMG_SIZE // 14))
    mask_right = cv2.resize(mask_right, (IMG_SIZE // 14, IMG_SIZE // 14))
    veg_left = cv2.resize(veg_left, (IMG_SIZE, IMG_SIZE))
    veg_right = cv2.resize(veg_right, (IMG_SIZE, IMG_SIZE))

    # Normalize RGB
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    left = (left.astype(np.float32) / 255.0 - mean) / std
    right = (right.astype(np.float32) / 255.0 - mean) / std

    # Normalize veg indices
    veg_mean = np.array([0.5, 0.5, 0.5])
    veg_std = np.array([0.25, 0.25, 0.25])
    veg_left = (veg_left - veg_mean) / veg_std
    veg_right = (veg_right - veg_mean) / veg_std

    # To tensors
    left = torch.tensor(left.transpose(2, 0, 1), dtype=torch.float32).unsqueeze(0)
    right = torch.tensor(right.transpose(2, 0, 1), dtype=torch.float32).unsqueeze(0)
    mask_left = torch.tensor(mask_left.transpose(2, 0, 1), dtype=torch.float32).unsqueeze(0)
    mask_right = torch.tensor(mask_right.transpose(2, 0, 1), dtype=torch.float32).unsqueeze(0)
    veg_left = torch.tensor(veg_left.transpose(2, 0, 1), dtype=torch.float32).unsqueeze(0)
    veg_right = torch.tensor(veg_right.transpose(2, 0, 1), dtype=torch.float32).unsqueeze(0)

    return left, right, mask_left, mask_right, veg_left, veg_right


# =========================================
# Main Inference
# =========================================
def main():
    print("=" * 60)
    print("DINOv2-SAM3 HYBRID INFERENCE")
    print("=" * 60)
    print(f"Device: {DEVICE}")
    print(f"Image size: {IMG_SIZE}")

    # Load test data
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    test_images = test_df["image_path"].unique().tolist()
    print(f"Test images: {len(test_images)}")

    # Load models
    models = []
    for fold in range(5):
        print(f"Loading fold {fold}...")
        model = DINOv2SAM3Hybrid(
            dinov2_path=str(DINOV2_DIR),
            n_targets=3,
        ).to(DEVICE)

        weights_path = WEIGHTS_DIR / f"dinov2_sam3_hybrid_fold{fold}.pth"
        state_dict = torch.load(weights_path, map_location=DEVICE)
        model.load_state_dict(state_dict)
        model.eval()
        models.append(model)
    print(f"Loaded {len(models)} models")

    # Predict
    image_predictions = {}

    with torch.no_grad():
        for img_path in tqdm(test_images, desc="Predicting"):
            full_path = DATA_DIR / img_path

            # Preprocess
            left, right, mask_left, mask_right, veg_left, veg_right = preprocess_image(full_path)
            left = left.to(DEVICE)
            right = right.to(DEVICE)
            mask_left = mask_left.to(DEVICE)
            mask_right = mask_right.to(DEVICE)
            veg_left = veg_left.to(DEVICE)
            veg_right = veg_right.to(DEVICE)

            # Ensemble prediction
            fold_preds = []
            for model in models:
                pred = model(left, right, mask_left, mask_right, veg_left, veg_right)
                fold_preds.append(pred.cpu().numpy()[0])

            # Average predictions [Green, Dead, Clover]
            avg_pred = np.mean(fold_preds, axis=0)
            avg_pred = np.clip(avg_pred, 0, None)

            # Extract predictions
            pred_green = avg_pred[0]
            pred_dead = avg_pred[1]
            pred_clover = avg_pred[2]

            # Enforce constraints
            pred_gdm = pred_green + pred_clover
            pred_total = pred_green + pred_dead + pred_clover

            # Store
            image_predictions[img_path] = {
                "Dry_Green_g": float(pred_green),
                "Dry_Dead_g": float(pred_dead),
                "Dry_Clover_g": float(pred_clover),
                "GDM_g": float(pred_gdm),
                "Dry_Total_g": float(pred_total),
            }

    # Create submission
    print("\nCreating submission...")
    submission = []
    for _, row in test_df.iterrows():
        sample_id = row["sample_id"]
        img_path = row["image_path"]
        target_name = row["target_name"]

        pred_value = image_predictions[img_path].get(target_name, 0.0)
        submission.append({"sample_id": sample_id, "target": pred_value})

    submission_df = pd.DataFrame(submission)
    submission_df.to_csv("submission.csv", index=False)
    print(f"Saved submission with {len(submission_df)} rows")
    print(submission_df.head())

    # Stats
    print(f"\nPrediction stats:")
    print(f"  Mean target: {submission_df['target'].mean():.4f}")
    print(f"  Std target: {submission_df['target'].std():.4f}")
    print(f"  Min target: {submission_df['target'].min():.4f}")
    print(f"  Max target: {submission_df['target'].max():.4f}")


if __name__ == "__main__":
    main()
