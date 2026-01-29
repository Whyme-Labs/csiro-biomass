"""
DINOv3 ViT-L Full Panoramic Submission Kernel

Architecture:
- Native non-square input: 1280×640 (2:1 ratio, 80×40 = 3200 patches)
- DINOv3 ViT-L backbone (300M params) with RoPE
- No cropping needed - full panoramic context preserved
- 5-fold ensemble

Key differences from 3-stream:
- Simpler: no stream fusion or variance weighting needed
- Better context: full spatial information preserved
- RoPE handles aspect ratio naturally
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
    WEIGHTS_DIR = '/kaggle/input/dinov3-vitl-panoramic-weights'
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
print("DINOv3 ViT-L Full Panoramic Inference")
print("=" * 60)

DATA_DIR = Path(DATA_DIR)
WEIGHTS_DIR = Path(WEIGHTS_DIR)
PRETRAINED_DIR = Path(PRETRAINED_DIR)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# Config - must match training exactly
CONFIG = {
    "img_width": 1280,
    "img_height": 640,
    "n_targets": 3,
    "hidden_dim": 512,
    "proj_dim": 256,
    "patch_hidden": 128,
    "dropout": 0.1,
    "num_register_tokens": 4,
}


class DINOv3Panoramic(nn.Module):
    """DINOv3 ViT-L full panoramic - must match training architecture exactly."""

    def __init__(self, embed_dim=1024, n_targets=3, hidden_dim=512, proj_dim=256,
                 patch_hidden=128, dropout=0.1, num_register_tokens=4):
        super().__init__()

        self.embed_dim = embed_dim
        self.n_targets = n_targets
        self.num_register_tokens = num_register_tokens
        self.tokens_to_skip = 1 + num_register_tokens  # CLS + registers

        # Placeholder for backbone - will be loaded separately
        self.backbone = None

        # Projection layer
        self.proj_layer = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, proj_dim)
        )

        # Per-patch density head
        self.density_head = nn.Sequential(
            nn.Linear(proj_dim, patch_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(patch_hidden, n_targets),
            nn.Softplus()
        )

        # Pooled features: CLS + avg + saliency = 3 * proj_dim
        pooled_dim = proj_dim * 3

        # Heteroscedastic heads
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

    def forward(self, pixel_values):
        """Forward pass with full panoramic image."""
        outputs = self.backbone(pixel_values=pixel_values)
        hidden_states = outputs.last_hidden_state

        # Extract CLS token and patch tokens (skip register tokens)
        cls_token = hidden_states[:, 0]
        patch_tokens = hidden_states[:, self.tokens_to_skip:]

        # Norm-based saliency
        patch_norms = patch_tokens.norm(dim=-1)
        patch_norms = patch_norms.clamp_min(1e-9)
        saliency_weights = patch_norms / patch_norms.sum(dim=-1, keepdim=True)

        # Project
        patch_proj = self.proj_layer(patch_tokens)
        cls_proj = self.proj_layer(cls_token)

        # Per-patch density prediction
        density = self.density_head(patch_proj)

        # Saliency-weighted patch prediction
        patch_pred = torch.einsum('bn,bnt->bt', saliency_weights, density)

        # Pooling for heteroscedastic head
        avg_pool = patch_proj.mean(dim=1)
        saliency_pool = torch.einsum('bn,bnd->bd', saliency_weights, patch_proj)
        pooled = torch.cat([cls_proj, avg_pool, saliency_pool], dim=1)

        # Heteroscedastic prediction
        mu = self.mean_head(pooled)

        # Final prediction (mu + patch_pred) / 2
        pred = (mu + patch_pred) / 2

        return pred


def preprocess_image(img_path, img_width=1280, img_height=640):
    """Preprocess image for full panoramic input.

    MUST match training exactly:
    - Use cv2.resize
    - Handle non-panoramic images with padding
    """
    # Load with cv2 to match training pipeline
    img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
    H, W = img.shape[:2]

    # Handle non-panoramic images (W < 2*H)
    if W >= 2 * H:
        # Panoramic - just resize to target
        img_resized = cv2.resize(img, (img_width, img_height))
    else:
        # Non-panoramic - center in panoramic frame with padding
        scale = img_height / H
        new_w = int(W * scale)
        new_h = img_height

        if new_w > img_width:
            # Too wide, scale by width instead
            scale = img_width / W
            new_w = img_width
            new_h = int(H * scale)

        img_scaled = cv2.resize(img, (new_w, new_h))

        # Create panoramic canvas and center the image
        img_resized = np.zeros((img_height, img_width, 3), dtype=np.uint8)
        pad_top = (img_height - new_h) // 2
        pad_left = (img_width - new_w) // 2
        img_resized[pad_top:pad_top + new_h, pad_left:pad_left + new_w] = img_scaled

    # Normalize (ImageNet stats) - match training exactly
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img_norm = (img_resized.astype(np.float32) / 255.0 - mean) / std

    # To tensor (C, H, W)
    img_t = torch.from_numpy(img_norm.transpose(2, 0, 1)).float()

    return img_t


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
    model = DINOv3Panoramic(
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
    weight_path = WEIGHTS_DIR / f"dinov3_vitl_panoramic_fold{fold}.pth"
    if weight_path.exists():
        state_dict = torch.load(weight_path, map_location=device)

        # Load head weights (non-backbone)
        model_keys = set(model.state_dict().keys())
        head_state = {k: v for k, v in state_dict.items() if k in model_keys and 'backbone' not in k}
        model.load_state_dict(head_state, strict=False)
        print(f"  Loaded fold {fold} head weights: {len(head_state)} keys")

        # Load fine-tuned backbone weights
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
            img_t = preprocess_image(full_path, CONFIG["img_width"], CONFIG["img_height"])

            # Add batch dimension
            img_t = img_t.unsqueeze(0).to(device)

            with torch.amp.autocast('cuda'):
                pred = model(img_t)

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
