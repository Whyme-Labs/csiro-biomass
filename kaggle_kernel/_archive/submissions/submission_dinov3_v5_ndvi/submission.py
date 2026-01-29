"""
DINOv3 V5 + NDVI Inference Submission
=====================================
Uses V5 architecture with NDVI auxiliary task (discarded at inference).
5-fold ensemble prediction.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
import gc
import warnings
warnings.filterwarnings("ignore")

# Paths
DATA_DIR = Path("/kaggle/input/csiro-biomass")
WEIGHTS_DIR = Path("/kaggle/input/dinov3-v5-ndvi-weights")
PRETRAINED_DIR = Path("/kaggle/input/dinov3-vitl16-pretrained")

# Config - must match training exactly
CONFIG = {
    "img_size": 576,
    "n_biomass_targets": 3,
    "hidden_dim": 512,
    "proj_dim": 256,
    "dropout": 0.1,
    "num_register_tokens": 4,
    "num_query_tokens": 4,
    "num_attn_heads": 4,
    "attn_dropout": 0.1,
    "gate_temp": 1.0,
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")
print(f"Config: {CONFIG}")


# ============================================================================
# Model - V5 Architecture (inference-only, no NDVI head)
# ============================================================================
class DINOv3V5Inference(nn.Module):
    """
    DINOv3 V5 architecture for inference only.
    Uses register tokens, patch gating, query tokens, cross-attention,
    and uncertainty-weighted view fusion.

    Note: NDVI head is trained but NOT used at inference.
    """
    def __init__(self, model_dir, n_biomass=3, hidden_dim=512, proj_dim=256,
                 dropout=0.1, num_register_tokens=4, num_query_tokens=4,
                 num_attn_heads=4, attn_dropout=0.1, gate_temp=1.0):
        super().__init__()

        from transformers import AutoModel, AutoConfig

        print(f"Loading DINOv3 from {model_dir}...")
        config = AutoConfig.from_pretrained(model_dir)
        self.backbone = AutoModel.from_config(config)

        self.embed_dim = config.hidden_size
        self.num_register_tokens = num_register_tokens
        self.gate_temp = gate_temp

        print(f"DINOv3 embed_dim: {self.embed_dim}")

        # Feature projection
        self.proj = nn.Sequential(
            nn.LayerNorm(self.embed_dim),
            nn.Linear(self.embed_dim, proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Patch gating
        self.patch_gate = nn.Sequential(
            nn.Linear(proj_dim, proj_dim // 4),
            nn.GELU(),
            nn.Linear(proj_dim // 4, 1),
        )

        # Query tokens + cross-attention
        self.query_tokens = nn.Parameter(torch.randn(1, num_query_tokens, proj_dim) * 0.02)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=proj_dim,
            num_heads=num_attn_heads,
            dropout=attn_dropout,
            batch_first=True
        )
        self.cross_attn_norm = nn.LayerNorm(proj_dim)

        pooled_dim = proj_dim * 4

        # BIOMASS HEAD (main task)
        self.biomass_mean_head = nn.Sequential(
            nn.Linear(pooled_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_biomass)
        )
        self.biomass_logvar_head = nn.Sequential(
            nn.Linear(pooled_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_biomass)
        )

        # NDVI head (loaded but not used at inference)
        self.ndvi_head = nn.Sequential(
            nn.Linear(pooled_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )

    def _extract_features(self, pixel_values):
        """Extract features with register tokens, patch gating, and cross-attention."""
        outputs = self.backbone(pixel_values=pixel_values, output_hidden_states=True)
        hidden = outputs.last_hidden_state
        B = hidden.shape[0]
        R = self.num_register_tokens

        # Split tokens
        cls_token = hidden[:, 0]
        reg_tokens = hidden[:, 1:1+R]
        patch_tokens = hidden[:, 1+R:]

        # Project all
        cls_proj = self.proj(cls_token)
        reg_proj = self.proj(reg_tokens)
        patch_proj = self.proj(patch_tokens)

        # Register mean
        reg_mean = reg_proj.mean(dim=1)

        # Patch gating with temperature
        gate_logits = self.patch_gate(patch_proj)
        gate_weights = F.softmax(gate_logits / self.gate_temp, dim=1)
        patch_attn = (gate_weights * patch_proj).sum(dim=1)

        # Cross-attention with query tokens
        kv_tokens = torch.cat([reg_proj, patch_proj], dim=1)
        queries = self.query_tokens.expand(B, -1, -1)
        attn_out, _ = self.cross_attn(queries, kv_tokens, kv_tokens)
        attn_out = self.cross_attn_norm(queries + attn_out)
        query_mean = attn_out.mean(dim=1)

        # Concatenate all pooled features
        pooled = torch.cat([cls_proj, reg_mean, patch_attn, query_mean], dim=1)
        return pooled

    def forward(self, left_img, center_img, right_img):
        """Forward pass with 3 views and uncertainty-weighted fusion."""
        # Extract features for each view
        pooled_left = self._extract_features(left_img)
        pooled_center = self._extract_features(center_img)
        pooled_right = self._extract_features(right_img)

        # Biomass predictions per view
        mu_left = self.biomass_mean_head(pooled_left)
        mu_center = self.biomass_mean_head(pooled_center)
        mu_right = self.biomass_mean_head(pooled_right)

        logvar_left = torch.clamp(self.biomass_logvar_head(pooled_left), -6, 3)
        logvar_center = torch.clamp(self.biomass_logvar_head(pooled_center), -6, 3)
        logvar_right = torch.clamp(self.biomass_logvar_head(pooled_right), -6, 3)

        # Uncertainty-weighted fusion
        w_left = torch.exp(-logvar_left)
        w_center = torch.exp(-logvar_center)
        w_right = torch.exp(-logvar_right)
        w_sum = w_left + w_center + w_right + 1e-6

        mu_fused = (w_left * mu_left + w_center * mu_center + w_right * mu_right) / w_sum

        return mu_fused


# ============================================================================
# Image Processing
# ============================================================================
def process_image(img_path, img_size):
    """Process single image into 3 crops."""
    img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
    H, W = img.shape[:2]

    if W >= 2 * H:
        crop_size = H
        left_crop = img[:, :crop_size, :]
        center_start = (W - crop_size) // 2
        center_crop = img[:, center_start:center_start + crop_size, :]
        right_crop = img[:, W - crop_size:, :]
    else:
        left_crop = center_crop = right_crop = img

    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    def process_crop(crop):
        crop = cv2.resize(crop, (img_size, img_size))
        crop = (crop.astype(np.float32) / 255.0 - mean) / std
        crop = torch.from_numpy(crop).permute(2, 0, 1).float()
        return crop.unsqueeze(0)  # Add batch dim

    return process_crop(left_crop), process_crop(center_crop), process_crop(right_crop)


# ============================================================================
# Main Inference
# ============================================================================
def main():
    # Load test data
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    test_images = test_df["image_path"].unique().tolist()
    print(f"Test images: {len(test_images)}")

    # Target columns
    target_cols = ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]

    # Ensemble predictions
    all_fold_preds = []

    for fold in range(5):
        print(f"\n=== Fold {fold + 1}/5 ===")

        # Create model
        model = DINOv3V5Inference(
            str(PRETRAINED_DIR),
            n_biomass=CONFIG["n_biomass_targets"],
            hidden_dim=CONFIG["hidden_dim"],
            proj_dim=CONFIG["proj_dim"],
            dropout=CONFIG["dropout"],
            num_register_tokens=CONFIG["num_register_tokens"],
            num_query_tokens=CONFIG["num_query_tokens"],
            num_attn_heads=CONFIG["num_attn_heads"],
            attn_dropout=CONFIG["attn_dropout"],
            gate_temp=CONFIG["gate_temp"],
        )

        # Load weights
        weights_path = WEIGHTS_DIR / f"dinov3_v5_ndvi_fold{fold}.pth"
        print(f"Loading weights from {weights_path}...")
        state_dict = torch.load(weights_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state_dict)
        model = model.to(device)
        model.eval()

        # Predict
        fold_preds = {}

        with torch.no_grad():
            for img_path in tqdm(test_images, desc=f"Fold {fold}"):
                full_path = DATA_DIR / img_path
                left, center, right = process_image(full_path, CONFIG["img_size"])

                left = left.to(device)
                center = center.to(device)
                right = right.to(device)

                with torch.cuda.amp.autocast():
                    pred = model(left, center, right)

                fold_preds[img_path] = pred.cpu().numpy().squeeze()

        all_fold_preds.append(fold_preds)

        # Clear memory
        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Average predictions across folds
    print("\nAveraging predictions...")
    image_predictions = {}
    for img_path in test_images:
        preds = np.stack([fp[img_path] for fp in all_fold_preds], axis=0)
        avg_pred = preds.mean(axis=0)
        image_predictions[img_path] = {
            target_cols[i]: float(max(0, avg_pred[i]))  # Ensure non-negative
            for i in range(len(target_cols))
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
    print(f"Submission saved: {len(submission_df)} rows")
    print(submission_df.head())


if __name__ == "__main__":
    main()
