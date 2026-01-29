"""
DINOv3 V5 Knowledge Distillation Ensemble
==========================================
- 5-fold ensemble trained with knowledge distillation
- TTA with horizontal flip
- CV: 0.8696
"""

import os
import sys
import subprocess

# ============================================================================
# Install DINOv3 dependencies
# ============================================================================
IS_KAGGLE = os.path.exists("/kaggle")
if IS_KAGGLE:
    CUSTOM_LIB = '/tmp/custom_lib'
    WHEEL_DIR = '/kaggle/input/transformers-dev-wheel'
    os.makedirs(CUSTOM_LIB, exist_ok=True)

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

    sys.path.insert(0, CUSTOM_LIB)

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import cv2
from pathlib import Path
from tqdm import tqdm
import gc

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# ============================================================================
# Config - Must match training exactly!
# ============================================================================
if IS_KAGGLE:
    DATA_DIR = Path("/kaggle/input/csiro-biomass")
    WEIGHTS_DIR = Path("/kaggle/input/dinov3-v5-kd-weights")
    DINOV3_MODEL_PATH = str(Path("/kaggle/input/dinov3-vitl16-model"))
else:
    DATA_DIR = Path("/kaggle/input/csiro-biomass")
    WEIGHTS_DIR = Path("/tmp/dinov3_v5_kd_weights")
    DINOV3_MODEL_PATH = str(Path("/tmp/dinov3_vitl16"))

N_FOLDS = 5

CONFIG = {
    "img_size": 576,
    "n_targets": 3,
    "hidden_dim": 512,
    "proj_dim": 256,
    "dropout": 0.1,
    "model_name": DINOV3_MODEL_PATH,
    "num_register_tokens": 4,
    "num_query_tokens": 4,
    "num_attn_heads": 4,
    "attn_dropout": 0.1,
    "gate_temp": 1.0,
}

print("=" * 60)
print("DINOv3 V5 Knowledge Distillation Ensemble")
print(f"Folds: {N_FOLDS}, TTA: horizontal flip")
print("=" * 60)


# ============================================================================
# MODEL DEFINITION - Same as training!
# ============================================================================
class DINOv3NativeHeadFineTuned(nn.Module):
    """DINOv3 V5 with native aggregation."""
    def __init__(self, model_name, n_targets=3, hidden_dim=512, proj_dim=256,
                 dropout=0.1, num_register_tokens=4, num_query_tokens=4,
                 num_attn_heads=4, attn_dropout=0.1, gate_temp=1.0):
        super().__init__()

        from transformers import AutoModel
        self.backbone = AutoModel.from_pretrained(
            model_name,
            torch_dtype=torch.float32,
            output_hidden_states=True,
            local_files_only=True,
        )
        self.embed_dim = self.backbone.config.hidden_size
        self.n_targets = n_targets
        self.num_register_tokens = num_register_tokens
        self.gate_temp = gate_temp

        self.proj = nn.Sequential(
            nn.LayerNorm(self.embed_dim),
            nn.Linear(self.embed_dim, proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.patch_gate = nn.Sequential(
            nn.Linear(proj_dim, proj_dim // 4),
            nn.GELU(),
            nn.Linear(proj_dim // 4, 1),
        )

        self.query_tokens = nn.Parameter(torch.randn(1, num_query_tokens, proj_dim) * 0.02)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=proj_dim,
            num_heads=num_attn_heads,
            dropout=attn_dropout,
            batch_first=True
        )
        self.cross_attn_norm = nn.LayerNorm(proj_dim)

        pooled_dim = proj_dim * 4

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
        outputs = self.backbone(pixel_values=pixel_values, output_hidden_states=True)
        hidden = outputs.last_hidden_state
        B = hidden.shape[0]
        R = self.num_register_tokens

        cls_token = hidden[:, 0]
        reg_tokens = hidden[:, 1:1+R]
        patch_tokens = hidden[:, 1+R:]

        cls_proj = self.proj(cls_token)
        reg_proj = self.proj(reg_tokens)
        patch_proj = self.proj(patch_tokens)

        reg_mean = reg_proj.mean(dim=1)

        gate_logits = self.patch_gate(patch_proj)
        gate_weights = F.softmax(gate_logits / self.gate_temp, dim=1)
        patch_attn = (gate_weights * patch_proj).sum(dim=1)

        kv_tokens = torch.cat([reg_proj, patch_proj], dim=1)
        queries = self.query_tokens.expand(B, -1, -1)
        attn_out, _ = self.cross_attn(queries, kv_tokens, kv_tokens)
        attn_out = self.cross_attn_norm(queries + attn_out)
        query_mean = attn_out.mean(dim=1)

        pooled = torch.cat([cls_proj, reg_mean, patch_attn, query_mean], dim=1)
        return pooled

    def forward(self, left_img, center_img, right_img):
        pooled_left = self._extract_features(left_img)
        pooled_center = self._extract_features(center_img)
        pooled_right = self._extract_features(right_img)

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
        return mu_fused


# ============================================================================
# Image Processing - MUST MATCH training exactly!
# Uses H x H square crops with overlapping regions (NOT 1/3 strips)
# ============================================================================
def load_and_preprocess(img, img_size):
    """Load and preprocess image matching training pipeline."""
    H, W = img.shape[:2]

    # CRITICAL: Same cropping logic as original V5 training!
    # Uses H x H square crops with overlapping regions
    if W >= 2 * H:
        crop_size = H
        left = img[:, :crop_size, :]
        center_start = (W - crop_size) // 2
        center = img[:, center_start:center_start + crop_size, :]
        right = img[:, W - crop_size:, :]
    else:
        left = img
        center = img
        right = img

    # Resize each view
    left = cv2.resize(left, (img_size, img_size))
    center = cv2.resize(center, (img_size, img_size))
    right = cv2.resize(right, (img_size, img_size))

    # Normalize
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    def to_tensor(view):
        view = view.astype(np.float32) / 255.0
        view = (view - mean) / std
        view = view.transpose(2, 0, 1)
        return torch.from_numpy(view).float()

    return to_tensor(left), to_tensor(center), to_tensor(right)


def load_and_preprocess_flipped(img, img_size):
    """Load and preprocess horizontally flipped image (TTA)."""
    H, W = img.shape[:2]

    # CRITICAL: Same cropping logic as original V5 training!
    if W >= 2 * H:
        crop_size = H
        left = img[:, :crop_size, :]
        center_start = (W - crop_size) // 2
        center = img[:, center_start:center_start + crop_size, :]
        right = img[:, W - crop_size:, :]
    else:
        left = img.copy()
        center = img.copy()
        right = img.copy()

    # Horizontal flip: swap left<->right and flip each crop
    left_flipped = cv2.flip(right, 1)
    center_flipped = cv2.flip(center, 1)
    right_flipped = cv2.flip(left, 1)

    # Resize each view
    left_flipped = cv2.resize(left_flipped, (img_size, img_size))
    center_flipped = cv2.resize(center_flipped, (img_size, img_size))
    right_flipped = cv2.resize(right_flipped, (img_size, img_size))

    # Normalize
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    def to_tensor(view):
        view = view.astype(np.float32) / 255.0
        view = (view - mean) / std
        view = view.transpose(2, 0, 1)
        return torch.from_numpy(view).float()

    return to_tensor(left_flipped), to_tensor(center_flipped), to_tensor(right_flipped)


# ============================================================================
# Main Inference
# ============================================================================
def main():
    # Load test data
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    test_images = test_df["image_path"].unique().tolist()
    print(f"Test images: {len(test_images)}")

    # Load all fold models
    print(f"\nLoading {N_FOLDS} fold models...")
    models = []
    for fold in range(N_FOLDS):
        print(f"  Loading fold {fold}...")
        model = DINOv3NativeHeadFineTuned(
            model_name=CONFIG["model_name"],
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

        weights_path = WEIGHTS_DIR / f"dinov3_v5_kd_fold{fold}.pth"
        state_dict = torch.load(weights_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state_dict)
        model = model.to(device)
        model.eval()
        models.append(model)
        print(f"    Loaded weights from {weights_path}")

    print("All models loaded!")

    # Inference with ensemble
    image_predictions = {}

    for img_idx, img_path in enumerate(tqdm(test_images, desc="Inference")):
        # Load image
        full_path = DATA_DIR / img_path
        img = cv2.cvtColor(cv2.imread(str(full_path)), cv2.COLOR_BGR2RGB)

        # Prepare tensors (original and flipped)
        left, center, right = load_and_preprocess(img, CONFIG["img_size"])
        left = left.unsqueeze(0).to(device)
        center = center.unsqueeze(0).to(device)
        right = right.unsqueeze(0).to(device)

        left_f, center_f, right_f = load_and_preprocess_flipped(img, CONFIG["img_size"])
        left_f = left_f.unsqueeze(0).to(device)
        center_f = center_f.unsqueeze(0).to(device)
        right_f = right_f.unsqueeze(0).to(device)

        # Ensemble predictions
        all_preds = []
        with torch.no_grad():
            for model in models:
                # Original
                pred_orig = model(left, center, right).cpu().numpy()[0]
                # Flipped (TTA)
                pred_flip = model(left_f, center_f, right_f).cpu().numpy()[0]
                # Average
                pred = (pred_orig + pred_flip) / 2.0
                all_preds.append(pred)

        # Average across all folds
        pred = np.mean(all_preds, axis=0)
        pred = np.clip(pred, 0, None)

        if img_idx == 0:
            print(f"  First image predictions from each fold:")
            for i, p in enumerate(all_preds):
                print(f"    Fold {i}: {p}")
            print(f"  Ensemble average: {pred}")

        # Store predictions
        clover, dead, green = pred
        image_predictions[img_path] = {
            "Dry_Clover_g": float(clover),
            "Dry_Dead_g": float(dead),
            "Dry_Green_g": float(green),
            "Dry_Total_g": float(clover + dead + green),
            "GDM_g": float(clover + green),
        }

        # Clear memory periodically
        if img_idx % 20 == 0:
            gc.collect()
            torch.cuda.empty_cache()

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
    print(submission_df.head(10))

    # Statistics
    print("\nPrediction statistics:")
    for col in ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g", "Dry_Total_g", "GDM_g"]:
        vals = [image_predictions[img][col] for img in test_images]
        print(f"  {col}: mean={np.mean(vals):.2f}, std={np.std(vals):.2f}")


if __name__ == "__main__":
    main()
