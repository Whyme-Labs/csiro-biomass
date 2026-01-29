"""
DINOv2 4-Stream V2 Inference
============================
4 overlapping windows with shared heads and norm-based saliency.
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
print("DINOv2 4-Stream V2 Inference")
print("=" * 60)

# Paths
DATA_DIR = Path("/kaggle/input/csiro-biomass")
WEIGHTS_DIR = Path("/kaggle/input/dinov2-4stream-v2-weights")
BACKBONE_DIR = Path("/kaggle/input/dinov2-large-pretrained")

# Config (must match training exactly)
CONFIG = {
    "img_size": 518,
    "n_targets": 3,
    "hidden_dim": 512,
    "proj_dim": 256,
    "patch_hidden": 128,
    "dropout": 0.1,
    "num_windows": 4,
    "window_overlap": 0.2,
    "model_name": "vit_large_patch14_dinov2.lvd142m",
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")


class DINOv2FourStreamV2(nn.Module):
    """4-stream with SHARED heads and norm-based saliency."""
    def __init__(self, model_name, n_targets=3, hidden_dim=512, proj_dim=256,
                 patch_hidden=128, dropout=0.1, num_windows=4):
        super().__init__()

        # Load DINOv2 backbone
        self.backbone = timm.create_model(model_name, pretrained=False, num_classes=0)
        self.embed_dim = self.backbone.embed_dim
        self.n_targets = n_targets
        self.num_windows = num_windows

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

    def forward(self, windows):
        """Forward pass for all windows."""
        assert len(windows) == self.num_windows

        all_mu = []
        all_logvar = []
        all_patch_pred = []

        for x in windows:
            pooled, patches, saliency = self._extract_features(x)
            density = self.density_head(patches)
            patch_pred = torch.einsum('bn,bnt->bt', saliency, density)
            mu = self.mean_head(pooled)
            logvar = torch.clamp(self.logvar_head(pooled), -6, 3)

            all_mu.append(mu)
            all_logvar.append(logvar)
            all_patch_pred.append(patch_pred)

        # Stack and fuse
        all_mu = torch.stack(all_mu, dim=0)
        all_logvar = torch.stack(all_logvar, dim=0)
        all_patch_pred = torch.stack(all_patch_pred, dim=0)

        # Inverse-variance weighting
        weights = torch.exp(-all_logvar)
        weights_sum = weights.sum(dim=0, keepdim=True) + 1e-6
        normalized_weights = weights / weights_sum

        mu_fused = (normalized_weights * all_mu).sum(dim=0)
        patch_pred_fused = (normalized_weights * all_patch_pred).sum(dim=0)

        final_pred = (mu_fused + patch_pred_fused) / 2

        return final_pred


def extract_four_windows(img, overlap=0.2):
    """Extract 4 overlapping windows from panoramic image."""
    H, W = img.shape[:2]
    window_size = H

    if W <= window_size:
        return [img, img, img, img]

    step = int(window_size * (1 - overlap))
    total_span = window_size + 3 * step

    if total_span > W:
        step = (W - window_size) // 3
        step = max(step, 1)

    positions = []
    for i in range(4):
        pos = i * step
        pos = min(pos, W - window_size)
        positions.append(pos)

    windows = []
    for pos in positions:
        window = img[:, pos:pos+window_size, :]
        windows.append(window)

    return windows


def preprocess_image(img_path, img_size=518, overlap=0.2):
    """Load and preprocess image into 4 windows."""
    img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)

    windows = extract_four_windows(img, overlap)

    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    processed = []
    for window in windows:
        window = cv2.resize(window, (img_size, img_size))
        window = (window.astype(np.float32) / 255.0 - mean) / std
        window = torch.from_numpy(window).permute(2, 0, 1).float()
        processed.append(window)

    return processed


# Load pretrained backbone weights
print("Loading DINOv2-Large pretrained weights...")
backbone_path = BACKBONE_DIR / "pytorch_model.bin"
if backbone_path.exists():
    pretrained_state = torch.load(backbone_path, map_location="cpu")
    print(f"  Loaded pretrained weights: {len(pretrained_state)} keys")
else:
    print("  WARNING: Pretrained backbone not found, using random init")
    pretrained_state = None

# Load and run inference for each fold
test_df = pd.read_csv(DATA_DIR / "test.csv")
test_images = test_df["image_path"].unique().tolist()
print(f"Test images: {len(test_images)}")

all_fold_preds = []

for fold in range(5):
    print(f"\n--- Fold {fold} ---")

    model = DINOv2FourStreamV2(
        CONFIG["model_name"],
        n_targets=CONFIG["n_targets"],
        hidden_dim=CONFIG["hidden_dim"],
        proj_dim=CONFIG["proj_dim"],
        patch_hidden=CONFIG["patch_hidden"],
        dropout=CONFIG["dropout"],
        num_windows=CONFIG["num_windows"]
    )

    # Load pretrained backbone first
    if pretrained_state:
        missing, unexpected = model.backbone.load_state_dict(pretrained_state, strict=False)
        print(f"  Backbone: {len(missing)} missing, {len(unexpected)} unexpected")

    # Load trained weights
    weight_path = WEIGHTS_DIR / f"dinov2_4stream_v2_fold{fold}.pth"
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
            windows = preprocess_image(full_path, CONFIG["img_size"], CONFIG["window_overlap"])
            windows = [w.unsqueeze(0).to(device) for w in windows]

            with torch.cuda.amp.autocast():
                pred = model(windows)

            fold_preds.append(pred.cpu().numpy()[0])

    all_fold_preds.append(np.array(fold_preds))

    del model
    gc.collect()
    torch.cuda.empty_cache()

# Average predictions across folds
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
    # Derived targets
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
