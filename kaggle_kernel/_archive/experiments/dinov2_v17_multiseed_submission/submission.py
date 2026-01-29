"""
DINOv2 V17 Multi-Seed (5 seeds x 5 folds = 25 models) - Inference
================================================================
CV: 0.7905 (mean across 5 seeds)
Seed-level CV: 42=0.7936, 43=0.7958, 44=0.7805, 45=0.7844, 46=0.7982

Expected LB gain: +0.02-0.03 from variance reduction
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
print("DINOv2 V17 Multi-Seed Inference (25 models)")
print("=" * 60)

# Paths
DATA_DIR = Path("/kaggle/input/csiro-biomass")
WEIGHTS_DIR = Path("/kaggle/input/dinov2-v17-multiseed-weights")
BACKBONE_DIR = Path("/kaggle/input/dinov2-large-pretrained")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# Config - must match training exactly
CONFIG = {
    "img_size": 518,
    "n_targets": 3,
    "hidden_dim": 512,
    "proj_dim": 256,
    "patch_hidden": 128,
    "dropout": 0.1,
    "token_dropout": 0.3,
    "unfreeze_layers": 4,
    "model_name": "vit_large_patch14_dinov2.lvd142m",
}

# Seeds and folds to use
SEEDS = [42, 43, 44, 45, 46]
N_FOLDS = 5


class DINOv2ThreeStream(nn.Module):
    """DINOv2 3-stream - must match training architecture exactly."""

    def __init__(self, model_name, n_targets=3, hidden_dim=512, proj_dim=256,
                 patch_hidden=128, dropout=0.1, token_dropout=0.3,
                 unfreeze_layers=4):
        super().__init__()

        # Try to load pretrained backbone
        backbone_path = BACKBONE_DIR / "dinov2_vitl14_pretrain.pth"
        if backbone_path.exists():
            self.backbone = timm.create_model(model_name, pretrained=False, num_classes=0)
            state_dict = torch.load(backbone_path, map_location="cpu")
            self.backbone.load_state_dict(state_dict, strict=False)
        else:
            print("  WARNING: Pretrained backbone not found, using random init")
            self.backbone = timm.create_model(model_name, pretrained=False, num_classes=0)

        self.embed_dim = self.backbone.embed_dim
        self.n_targets = n_targets
        self.token_dropout = token_dropout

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
        """Extract features for one crop using shared backbone."""
        features = self.backbone.forward_features(x)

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

        # Project with SHARED layer
        patch_proj = self.proj_layer(patch_tokens)
        cls_proj = self.proj_layer(cls_token)

        # Pooling
        avg_pool = patch_proj.mean(dim=1)
        saliency_pool = torch.einsum('bn,bnd->bd', saliency_weights, patch_proj)

        # Concatenate
        pooled = torch.cat([cls_proj, avg_pool, saliency_pool], dim=1)

        return pooled, patch_proj, saliency_weights

    def forward(self, left_img, center_img, right_img):
        """Forward pass for left, center, and right crops."""
        # Extract features for all three crops
        pooled_left, patches_left, saliency_left = self._extract_features(left_img)
        pooled_center, patches_center, saliency_center = self._extract_features(center_img)
        pooled_right, patches_right, saliency_right = self._extract_features(right_img)

        # Per-patch density predictions
        density_left = self.density_head(patches_left)
        density_center = self.density_head(patches_center)
        density_right = self.density_head(patches_right)

        # Saliency-weighted patch predictions
        patch_pred_left = torch.einsum('bn,bnt->bt', saliency_left, density_left)
        patch_pred_center = torch.einsum('bn,bnt->bt', saliency_center, density_center)
        patch_pred_right = torch.einsum('bn,bnt->bt', saliency_right, density_right)

        # Heteroscedastic predictions
        mu_left = self.mean_head(pooled_left)
        mu_center = self.mean_head(pooled_center)
        mu_right = self.mean_head(pooled_right)

        # Clamp logvar like training does
        logvar_left = torch.clamp(self.logvar_head(pooled_left), -6, 3)
        logvar_center = torch.clamp(self.logvar_head(pooled_center), -6, 3)
        logvar_right = torch.clamp(self.logvar_head(pooled_right), -6, 3)

        # Variance-weighted fusion
        w_left = torch.exp(-logvar_left)
        w_center = torch.exp(-logvar_center)
        w_right = torch.exp(-logvar_right)

        w_sum = w_left + w_center + w_right + 1e-6
        mu_fused = (w_left * mu_left + w_center * mu_center + w_right * mu_right) / w_sum
        patch_fused = (w_left * patch_pred_left + w_center * patch_pred_center + w_right * patch_pred_right) / w_sum

        # Final prediction: divide by 2 like training, NO softplus
        pred = (mu_fused + patch_fused) / 2

        return pred


def preprocess_image(img_path, img_size=518):
    """Preprocess image into 3 crops: left, center, right."""
    img = np.array(Image.open(img_path).convert("RGB"))
    h, w = img.shape[:2]
    crop_w = h  # Square crop

    # Left crop: columns 0 to crop_w
    left_crop = img[:, 0:crop_w]
    # Center crop: middle
    center_start = (w - crop_w) // 2
    center_crop = img[:, center_start:center_start + crop_w]
    # Right crop: last crop_w columns
    right_crop = img[:, w - crop_w:w]

    # Resize
    left_resized = np.array(Image.fromarray(left_crop).resize((img_size, img_size), Image.LANCZOS))
    center_resized = np.array(Image.fromarray(center_crop).resize((img_size, img_size), Image.LANCZOS))
    right_resized = np.array(Image.fromarray(right_crop).resize((img_size, img_size), Image.LANCZOS))

    # Normalize (ImageNet stats) - match training exactly with float32 conversion
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    left_norm = (left_resized.astype(np.float32) / 255.0 - mean) / std
    center_norm = (center_resized.astype(np.float32) / 255.0 - mean) / std
    right_norm = (right_resized.astype(np.float32) / 255.0 - mean) / std

    # To tensor (C, H, W)
    left_t = torch.from_numpy(left_norm.transpose(2, 0, 1)).float()
    center_t = torch.from_numpy(center_norm.transpose(2, 0, 1)).float()
    right_t = torch.from_numpy(right_norm.transpose(2, 0, 1)).float()

    return left_t, center_t, right_t


# Load test data
test_df = pd.read_csv(DATA_DIR / "test.csv")
test_images = test_df["image_path"].unique().tolist()
print(f"Test images: {len(test_images)}")
print(f"Total models to ensemble: {len(SEEDS)} seeds x {N_FOLDS} folds = {len(SEEDS) * N_FOLDS}")

# Inference with multi-seed ensemble
all_model_preds = []
models_loaded = 0

for seed in SEEDS:
    for fold in range(N_FOLDS):
        print(f"\n--- Seed {seed}, Fold {fold} ---")

        # Load model
        model = DINOv2ThreeStream(
            CONFIG["model_name"],
            n_targets=CONFIG["n_targets"],
            hidden_dim=CONFIG["hidden_dim"],
            proj_dim=CONFIG["proj_dim"],
            patch_hidden=CONFIG["patch_hidden"],
            dropout=CONFIG["dropout"],
            token_dropout=CONFIG["token_dropout"],
            unfreeze_layers=CONFIG["unfreeze_layers"]
        ).to(device)

        # Load weights with error handling for corrupted files
        weight_path = WEIGHTS_DIR / f"dinov2_v17_seed{seed}_fold{fold}.pth"
        if weight_path.exists():
            try:
                state_dict = torch.load(weight_path, map_location=device)
                model.load_state_dict(state_dict, strict=True)
                print(f"  Loaded seed{seed}_fold{fold} weights: {len(state_dict)} keys")
                models_loaded += 1
            except Exception as e:
                print(f"  ERROR loading seed{seed}_fold{fold}: {e}")
                print(f"  Skipping corrupted file, continuing with remaining models...")
                del model
                gc.collect()
                torch.cuda.empty_cache()
                continue
        else:
            print(f"  WARNING: seed{seed}_fold{fold} weights not found!")
            del model
            gc.collect()
            torch.cuda.empty_cache()
            continue

        model.eval()

        model_preds = []
        with torch.no_grad():
            for img_path in tqdm(test_images, desc=f"Seed{seed}_Fold{fold}"):
                full_path = DATA_DIR / img_path
                left_t, center_t, right_t = preprocess_image(full_path, CONFIG["img_size"])

                # Add batch dimension
                left_t = left_t.unsqueeze(0).to(device)
                center_t = center_t.unsqueeze(0).to(device)
                right_t = right_t.unsqueeze(0).to(device)

                with torch.amp.autocast('cuda'):
                    pred = model(left_t, center_t, right_t)

                # Model outputs raw values (not log-space), just clip to non-negative
                pred_clipped = torch.clamp(pred, 0, None).cpu().numpy()[0]
                model_preds.append(pred_clipped)

        all_model_preds.append(np.array(model_preds))

        del model
        gc.collect()
        torch.cuda.empty_cache()

# Average predictions across all models
print(f"\nAveraging predictions across {models_loaded} models...")
if len(all_model_preds) > 0:
    final_preds = np.mean(all_model_preds, axis=0)
else:
    print("ERROR: No model predictions available!")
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

# Create submission - iterate over test_df, use sample_id directly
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
