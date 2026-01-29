"""
DINOv3 ViT-L 3-Stream V8 Fixed - Kaggle Submission
===================================================
V8 fixes from V7:
- Restored head_lr = 1e-3 (was 1e-4 in V7)
- Removed token dropout
- Removed entropy regularization
- Reduced metric-proxy weight from 0.5 to 0.1
- KEPT: softplus outputs, fixed sigma reg
"""

import os
import sys
import subprocess

# Install custom transformers wheel for DINOv3 support (MUST be before importing transformers!)
IS_KAGGLE = os.path.exists("/kaggle")
if IS_KAGGLE:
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

    # Debug: List installed packages
    print("\n=== DEBUG ===")
    print("Installed wheels:")
    for wheel in wheels_to_install:
        print(f"    {wheel}")
    print("=== END DEBUG ===\n")

# Set offline mode for HuggingFace
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import gc
import warnings
warnings.filterwarnings("ignore")

from transformers import AutoModel

# ============================================================
# CONFIG
# ============================================================
CONFIG = {
    "img_size": 576,
    "n_targets": 3,
    "hidden_dim": 512,
    "proj_dim": 256,
    "dropout": 0.1,
    "num_register_tokens": 4,
    "num_query_tokens": 4,
    "num_attn_heads": 4,
    "attn_dropout": 0.1,
    "gate_temp": 1.0,
}

# Paths
DATA_DIR = Path("/kaggle/input/csiro-biomass")
WEIGHTS_DIR = Path("/kaggle/input/dinov3-vitl-3stream-v8-weights")
MODEL_DIR = Path("/kaggle/input/dinov3-vitl16-model")

# Debug: List available files
print("=== DEBUG: Available input directories ===")
for d in Path("/kaggle/input").iterdir():
    print(f"  {d.name}/")
    try:
        for f in list(d.iterdir())[:10]:
            print(f"    {f.name}")
    except:
        pass
print("=== END DEBUG ===\n")


# ============================================================
# MODEL DEFINITION (must match training EXACTLY)
# ============================================================
class DINOv3NativeHeadV8(nn.Module):
    """V8: Same as V7 but without token dropout."""
    def __init__(self, backbone, n_targets=3, hidden_dim=512, proj_dim=256,
                 dropout=0.1, num_register_tokens=4, num_query_tokens=4,
                 num_attn_heads=4, attn_dropout=0.1, gate_temp=1.0):
        super().__init__()

        self.backbone = backbone
        self.embed_dim = self.backbone.config.hidden_size
        self.n_targets = n_targets
        self.num_register_tokens = num_register_tokens
        self.gate_temp = gate_temp

        print(f"DINOv3 embed_dim: {self.embed_dim}")
        print(f"Register tokens: {num_register_tokens}")

        # ============================================
        # PROJECTION LAYER
        # ============================================
        self.proj = nn.Sequential(
            nn.LayerNorm(self.embed_dim),
            nn.Linear(self.embed_dim, proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # ============================================
        # LEARNED PATCH GATING
        # ============================================
        self.patch_gate = nn.Sequential(
            nn.Linear(proj_dim, proj_dim // 4),
            nn.GELU(),
            nn.Linear(proj_dim // 4, 1),
        )

        # ============================================
        # CROSS-ATTENTION PROBE
        # ============================================
        self.query_tokens = nn.Parameter(torch.randn(1, num_query_tokens, proj_dim) * 0.02)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=proj_dim,
            num_heads=num_attn_heads,
            dropout=attn_dropout,
            batch_first=True
        )
        self.cross_attn_norm = nn.LayerNorm(proj_dim)

        # Pooled dim: CLS + reg_mean + patch_attn + query_mean = 4 * proj_dim
        pooled_dim = proj_dim * 4

        # ============================================
        # REGRESSION HEADS
        # ============================================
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

    def _extract_features(self, pixel_values):
        """Extract features with DINOv3-native pooling (no token dropout in inference)."""
        outputs = self.backbone(pixel_values=pixel_values, output_hidden_states=True)
        hidden = outputs.last_hidden_state  # (B, 1+R+N, D)

        B = hidden.shape[0]
        R = self.num_register_tokens

        # Split tokens properly
        cls_token = hidden[:, 0]                    # (B, D) - CLS
        reg_tokens = hidden[:, 1:1+R]               # (B, R, D) - Registers
        patch_tokens = hidden[:, 1+R:]              # (B, N, D) - Patches

        # Project all tokens
        cls_proj = self.proj(cls_token)
        reg_proj = self.proj(reg_tokens)
        patch_proj = self.proj(patch_tokens)

        # Register pooling
        reg_mean = reg_proj.mean(dim=1)

        # Learned patch weighting
        gate_logits = self.patch_gate(patch_proj)
        gate_weights = F.softmax(gate_logits / self.gate_temp, dim=1)
        patch_attn = (gate_weights * patch_proj).sum(dim=1)

        # Cross-attention probe
        kv_tokens = torch.cat([reg_proj, patch_proj], dim=1)
        queries = self.query_tokens.expand(B, -1, -1)
        attn_out, _ = self.cross_attn(queries, kv_tokens, kv_tokens)
        attn_out = self.cross_attn_norm(queries + attn_out)
        query_mean = attn_out.mean(dim=1)

        # Final pooling
        pooled = torch.cat([cls_proj, reg_mean, patch_attn, query_mean], dim=1)

        return pooled

    def forward(self, left_img, center_img, right_img, training=False):
        """Forward pass with softplus for non-negative outputs."""
        pooled_left = self._extract_features(left_img)
        pooled_center = self._extract_features(center_img)
        pooled_right = self._extract_features(right_img)

        # Raw predictions
        mu_raw_left = self.mean_head(pooled_left)
        mu_raw_center = self.mean_head(pooled_center)
        mu_raw_right = self.mean_head(pooled_right)

        # Apply softplus for non-negative outputs
        mu_left = F.softplus(mu_raw_left)
        mu_center = F.softplus(mu_raw_center)
        mu_right = F.softplus(mu_raw_right)

        # Log-variance (clamped)
        logvar_left = torch.clamp(self.logvar_head(pooled_left), -6, 3)
        logvar_center = torch.clamp(self.logvar_head(pooled_center), -6, 3)
        logvar_right = torch.clamp(self.logvar_head(pooled_right), -6, 3)

        # Variance-weighted fusion
        w_left = torch.exp(-logvar_left)
        w_center = torch.exp(-logvar_center)
        w_right = torch.exp(-logvar_right)
        w_sum = w_left + w_center + w_right + 1e-6

        mu_fused = (w_left * mu_left + w_center * mu_center + w_right * mu_right) / w_sum

        return mu_fused


# ============================================================
# IMAGE PREPROCESSING
# ============================================================
MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])


def preprocess_image(img_path, img_size=576):
    """Standard preprocessing - returns left, center, right crops."""
    img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
    H, W = img.shape[:2]

    if W >= 2 * H:
        crop_size = H
        left_crop = img[:, :crop_size, :]
        center_start = (W - crop_size) // 2
        center_crop = img[:, center_start:center_start + crop_size, :]
        right_crop = img[:, W - crop_size:, :]
    else:
        left_crop = img
        center_crop = img
        right_crop = img

    def process_crop(crop):
        crop = cv2.resize(crop, (img_size, img_size))
        crop = (crop.astype(np.float32) / 255.0 - MEAN) / STD
        crop = torch.from_numpy(crop).permute(2, 0, 1).float()
        return crop

    return process_crop(left_crop), process_crop(center_crop), process_crop(right_crop)


def preprocess_image_hflip(img_path, img_size=576):
    """Horizontal flip TTA - swap left and right after flipping."""
    img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
    # Horizontal flip
    img = img[:, ::-1, :].copy()

    H, W = img.shape[:2]

    if W >= 2 * H:
        crop_size = H
        # After hflip: left becomes right and vice versa
        right_crop = img[:, :crop_size, :]  # Was left before flip
        center_start = (W - crop_size) // 2
        center_crop = img[:, center_start:center_start + crop_size, :]
        left_crop = img[:, W - crop_size:, :]  # Was right before flip
    else:
        left_crop = img
        center_crop = img
        right_crop = img

    def process_crop(crop):
        crop = cv2.resize(crop, (img_size, img_size))
        crop = (crop.astype(np.float32) / 255.0 - MEAN) / STD
        crop = torch.from_numpy(crop).permute(2, 0, 1).float()
        return crop

    return process_crop(left_crop), process_crop(center_crop), process_crop(right_crop)


# ============================================================
# MAIN
# ============================================================
print("=" * 60)
print("DINOv3 ViT-L 3-Stream V8 FIXED + TTA Submission")
print("=" * 60)
print(f"Image size: {CONFIG['img_size']}")
print(f"Register tokens: {CONFIG['num_register_tokens']} (USED as global memory)")
print(f"Query tokens: {CONFIG['num_query_tokens']} (cross-attention probe)")
print(f"Gate temperature: {CONFIG['gate_temp']} (learned patch weighting)")
print("V8 fixes: restored head_lr, removed token dropout/entropy reg")
print("TTA: Original + Horizontal flip (with left/right swap)")

# Load test data
test_df = pd.read_csv(DATA_DIR / "test.csv")
test_images = test_df["image_path"].unique().tolist()
print(f"Test images: {len(test_images)}")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Find weight files
weight_files = sorted(WEIGHTS_DIR.glob("dinov3_vitl_3stream_v8_fixed_fold*.pth"))
if not weight_files:
    # Fallback pattern
    weight_files = sorted(WEIGHTS_DIR.glob("*.pth"))
    weight_files = [f for f in weight_files if "fold" in f.name]

print(f"Found {len(weight_files)} fold weights")

# Collect predictions across folds
all_fold_preds = []

for fold_idx, weight_path in enumerate(weight_files):
    print(f"\n{'='*40}")
    print(f"FOLD {fold_idx}")
    print(f"{'='*40}")

    # Load backbone
    print(f"Loading DINOv3 from {MODEL_DIR}...")
    backbone = AutoModel.from_pretrained(
        str(MODEL_DIR),
        torch_dtype=torch.float32,
        output_hidden_states=True,
        local_files_only=True
    )

    # Build model
    model = DINOv3NativeHeadV8(
        backbone=backbone,
        n_targets=CONFIG["n_targets"],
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
    print(f"Loading weights from {weight_path}...")
    state_dict = torch.load(weight_path, map_location="cpu")
    model.load_state_dict(state_dict)
    print(f"Loaded weights from {weight_path}")

    model = model.to(device)
    model.eval()

    fold_preds = []

    with torch.no_grad():
        for img_path in tqdm(test_images, desc=f"Fold {fold_idx}"):
            full_path = DATA_DIR / img_path

            # Original prediction
            left, center, right = preprocess_image(full_path, CONFIG["img_size"])
            left = left.unsqueeze(0).to(device)
            center = center.unsqueeze(0).to(device)
            right = right.unsqueeze(0).to(device)

            pred_orig = model(left, center, right, training=False)
            pred_orig = pred_orig.cpu().numpy()[0]  # (3,)

            # Horizontal flip TTA
            left_f, center_f, right_f = preprocess_image_hflip(full_path, CONFIG["img_size"])
            left_f = left_f.unsqueeze(0).to(device)
            center_f = center_f.unsqueeze(0).to(device)
            right_f = right_f.unsqueeze(0).to(device)

            pred_flip = model(left_f, center_f, right_f, training=False)
            pred_flip = pred_flip.cpu().numpy()[0]  # (3,)

            # Average in log-space for TTA
            pred_orig_clipped = np.clip(pred_orig, 1e-6, None)
            pred_flip_clipped = np.clip(pred_flip, 1e-6, None)
            log_avg = (np.log1p(pred_orig_clipped) + np.log1p(pred_flip_clipped)) / 2
            pred = np.expm1(log_avg)

            fold_preds.append(pred)

    all_fold_preds.append(np.array(fold_preds))

    # Cleanup
    del model, backbone
    gc.collect()
    torch.cuda.empty_cache()

# Average across folds (in log-space)
print("\nAveraging predictions across folds...")
all_fold_preds = np.array(all_fold_preds)  # (n_folds, n_images, 3)
log_preds = np.log1p(np.clip(all_fold_preds, 1e-6, None))
avg_log_preds = log_preds.mean(axis=0)  # (n_images, 3)
final_preds = np.expm1(avg_log_preds)  # (n_images, 3)

# Build predictions dict
image_predictions = {}
for i, img_path in enumerate(test_images):
    pred_clover = float(np.clip(final_preds[i, 0], 0, None))
    pred_dead = float(np.clip(final_preds[i, 1], 0, None))
    pred_green = float(np.clip(final_preds[i, 2], 0, None))

    image_predictions[img_path] = {
        "Dry_Clover_g": pred_clover,
        "Dry_Dead_g": pred_dead,
        "Dry_Green_g": pred_green,
        "Dry_Total_g": pred_clover + pred_dead + pred_green,
        "GDM_g": pred_green + pred_clover,
    }

# Create submission
print("Creating submission...")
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

# Print prediction statistics
print("\nPrediction statistics:")
for target in ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g", "Dry_Total_g", "GDM_g"]:
    vals = [image_predictions[img][target] for img in test_images]
    print(f"  {target}: mean={np.mean(vals):.2f}, std={np.std(vals):.2f}, "
          f"min={np.min(vals):.2f}, max={np.max(vals):.2f}")
