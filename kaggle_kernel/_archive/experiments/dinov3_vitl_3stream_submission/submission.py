"""
DINOv3 ViT-L 3-Stream Submission Kernel

Architecture:
- 3-stream: left (0-1000), center (500-1500), right (1000-2000)
- Shared DINOv3 ViT-L backbone (300M params)
- Variance-weighted fusion of streams
- 5-fold ensemble

Key differences from DINOv2 V17:
- Patch size 16 (vs 14)
- Image size 576 (vs 518) for similar patch count
- Skip 5 tokens (1 CLS + 4 registers)
- Uses transformers library (offline)
"""

import os
import sys
import subprocess

IS_KAGGLE = os.path.exists("/kaggle")

if IS_KAGGLE:
    # Install transformers from wheel (needed for DINOv3 support)
    CUSTOM_LIB = '/tmp/custom_lib'
    WHEEL_DIR = '/kaggle/input/transformers-dev-wheel'
    os.makedirs(CUSTOM_LIB, exist_ok=True)

    # Install all dependencies in order
    wheels_to_install = [
        'typing_extensions-4.15.0-py3-none-any.whl',
        'packaging-25.0-py3-none-any.whl',
        'filelock-3.20.2-py3-none-any.whl',
        'fsspec-2025.12.0-py3-none-any.whl',
        'tqdm-4.67.1-py3-none-any.whl',
        'requests-2.32.5-py3-none-any.whl',
        'safetensors-0.7.0-cp38-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl',
        'huggingface_hub-1.2.3-py3-none-any.whl',
        'tokenizers-0.22.0-cp39-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl',
        'transformers-5.0.0.dev0-py3-none-any.whl',
    ]

    for wheel in wheels_to_install:
        wheel_path = f'{WHEEL_DIR}/{wheel}'
        if os.path.exists(wheel_path):
            subprocess.run([sys.executable, '-m', 'pip', 'install', wheel_path,
                          '--target', CUSTOM_LIB, '--no-deps', '-q'], check=True)
            print(f"Installed {wheel.split('-')[0]}")

    # Add custom location to the FRONT of sys.path so it takes priority
    sys.path.insert(0, CUSTOM_LIB)

    DATA_DIR = '/kaggle/input/csiro-biomass'
    WEIGHTS_DIR = '/kaggle/input/dinov3-vitl-3stream-weights'
    PRETRAINED_DIR = '/kaggle/input/dinov3-vitl16-pretrained'
else:
    DATA_DIR = '/tmp/test_data'
    WEIGHTS_DIR = '/tmp/weights'
    PRETRAINED_DIR = '/tmp/pretrained'

# Set offline mode for transformers
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
import cv2
import gc

print("=" * 60)
print("DINOv3 ViT-L 3-Stream Inference")
print("=" * 60)

DATA_DIR = Path(DATA_DIR)
WEIGHTS_DIR = Path(WEIGHTS_DIR)
PRETRAINED_DIR = Path(PRETRAINED_DIR)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# Config - must match training exactly
CONFIG = {
    "img_size": 576,  # Divisible by 16
    "n_targets": 3,
    "hidden_dim": 512,
    "proj_dim": 256,
    "patch_hidden": 128,
    "dropout": 0.1,
    "token_dropout": 0.3,
    "unfreeze_layers": 2,
    "num_register_tokens": 4,
}


class DINOv3ThreeStream(nn.Module):
    """DINOv3 ViT-L 3-stream - must match training architecture exactly."""

    def __init__(self, embed_dim=1024, n_targets=3, hidden_dim=512, proj_dim=256,
                 patch_hidden=128, dropout=0.1, num_register_tokens=4):
        super().__init__()

        self.embed_dim = embed_dim
        self.n_targets = n_targets
        self.num_register_tokens = num_register_tokens
        self.tokens_to_skip = 1 + num_register_tokens  # CLS + registers

        # Placeholder for backbone - will be loaded separately
        self.backbone = None

        # SHARED projection layer
        self.proj_layer = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, proj_dim)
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

    def set_backbone(self, backbone):
        """Set the backbone after loading."""
        self.backbone = backbone

    def _extract_features(self, pixel_values):
        """Extract features for one crop using DINOv3 backbone."""
        outputs = self.backbone(pixel_values=pixel_values)
        hidden_states = outputs.last_hidden_state

        # Extract CLS and patches (skip register tokens)
        cls_token = hidden_states[:, 0]
        patch_tokens = hidden_states[:, self.tokens_to_skip:]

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

        # Final prediction: divide by 2 like training
        pred = (mu_fused + patch_fused) / 2

        return pred


def preprocess_image(img_path, img_size=576):
    """Preprocess image into 3 crops: left, center, right.

    MUST match training exactly:
    - Use cv2.resize (not PIL) for consistent interpolation
    - Handle non-panoramic images (W < 2*H) by using same image for all streams
    """
    # Load with cv2 to match training pipeline
    img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
    H, W = img.shape[:2]

    # Extract 3 crops - MUST match training logic exactly
    if W >= 2 * H:  # Panoramic image
        crop_size = H
        left_crop = img[:, :crop_size, :]
        center_start = (W - crop_size) // 2
        center_crop = img[:, center_start:center_start + crop_size, :]
        right_crop = img[:, W - crop_size:, :]
    else:  # Non-panoramic - use same image for all 3 streams (like training)
        left_crop = img
        center_crop = img
        right_crop = img

    # Resize using cv2 to match training
    left_resized = cv2.resize(left_crop, (img_size, img_size))
    center_resized = cv2.resize(center_crop, (img_size, img_size))
    right_resized = cv2.resize(right_crop, (img_size, img_size))

    # Normalize (ImageNet stats) - match training exactly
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


# Load DINOv3 backbone from local pretrained directory
print("\nLoading DINOv3 ViT-L backbone from local...")
from transformers import AutoModel

backbone = AutoModel.from_pretrained(
    str(PRETRAINED_DIR),
    torch_dtype=torch.float32,
    local_files_only=True,
)
backbone = backbone.to(device)
backbone.eval()
print(f"  Backbone loaded from: {PRETRAINED_DIR}")
print(f"  Embed dim: {backbone.config.hidden_size}")

# Freeze backbone
for param in backbone.parameters():
    param.requires_grad = False

# Load test data
test_df = pd.read_csv(DATA_DIR / "test.csv")
test_images = test_df["image_path"].unique().tolist()
print(f"Test images: {len(test_images)}")

# Inference with 5-fold ensemble
all_fold_preds = []

for fold in range(5):
    print(f"\n--- Fold {fold} ---")

    # Create model
    model = DINOv3ThreeStream(
        embed_dim=backbone.config.hidden_size,
        n_targets=CONFIG["n_targets"],
        hidden_dim=CONFIG["hidden_dim"],
        proj_dim=CONFIG["proj_dim"],
        patch_hidden=CONFIG["patch_hidden"],
        dropout=CONFIG["dropout"],
        num_register_tokens=CONFIG["num_register_tokens"]
    ).to(device)

    # Set backbone
    model.set_backbone(backbone)

    # Load weights
    weight_path = WEIGHTS_DIR / f"dinov3_vitl_3stream_fold{fold}.pth"
    if weight_path.exists():
        state_dict = torch.load(weight_path, map_location=device)

        # Load head weights (non-backbone)
        model_keys = set(model.state_dict().keys())
        head_state = {k: v for k, v in state_dict.items() if k in model_keys and 'backbone' not in k}
        model.load_state_dict(head_state, strict=False)
        print(f"  Loaded fold {fold} head weights: {len(head_state)} keys")

        # Load fine-tuned backbone weights
        # Training fine-tunes last 2 encoder layers, so we need those weights!
        backbone_state = {k.replace('backbone.', ''): v for k, v in state_dict.items() if k.startswith('backbone.')}
        if backbone_state:
            missing, unexpected = backbone.load_state_dict(backbone_state, strict=False)
            print(f"  Loaded backbone weights: {len(backbone_state)} keys, {len(missing)} missing, {len(unexpected)} unexpected")
    else:
        print(f"  WARNING: Fold {fold} weights not found!")
        del model
        gc.collect()
        torch.cuda.empty_cache()
        continue

    model.eval()

    fold_preds = []
    with torch.no_grad():
        for img_path in tqdm(test_images, desc=f"Fold {fold}"):
            full_path = DATA_DIR / img_path
            left_t, center_t, right_t = preprocess_image(full_path, CONFIG["img_size"])

            # Add batch dimension
            left_t = left_t.unsqueeze(0).to(device)
            center_t = center_t.unsqueeze(0).to(device)
            right_t = right_t.unsqueeze(0).to(device)

            with torch.amp.autocast('cuda'):
                pred = model(left_t, center_t, right_t)

            # Clip to non-negative
            pred_clipped = torch.clamp(pred, 0, None).cpu().numpy()[0]
            fold_preds.append(pred_clipped)

    all_fold_preds.append(np.array(fold_preds))

    # Only delete the model wrapper, keep backbone
    del model
    gc.collect()
    torch.cuda.empty_cache()

# Clean up backbone
del backbone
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
