"""
DINOv3 V5 with TTA + Geometric Mean
====================================
Adds:
1. TTA: horizontal flip (swap left-right crops)
2. TTA: vertical flip
3. Geometric mean aggregation across folds + TTA
"""

import os
import sys
import subprocess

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
import cv2
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
import gc
import warnings
warnings.filterwarnings("ignore")

DATA_DIR = Path("/kaggle/input/csiro-biomass")
WEIGHTS_DIR = Path("/kaggle/input/dinov3-vitl-3stream-v5-weights")
KAGGLE_MODEL_PATH = "/kaggle/input/dinov3-vitl16-model"

CONFIG = {
    "img_size": 576,
    "n_targets": 3,
    "hidden_dim": 512,
    "proj_dim": 256,
    "dropout": 0.1,
    "model_name": KAGGLE_MODEL_PATH,
    "num_register_tokens": 4,
    "num_query_tokens": 4,
    "num_attn_heads": 4,
    "attn_dropout": 0.1,
    "gate_temp": 1.0,
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")


class DINOv3NativeHeadFineTuned(nn.Module):
    def __init__(self, model_name, n_targets=3, hidden_dim=512, proj_dim=256,
                 dropout=0.1, num_register_tokens=4, num_query_tokens=4,
                 num_attn_heads=4, attn_dropout=0.1, gate_temp=1.0):
        super().__init__()

        from transformers import AutoModel
        self.backbone = AutoModel.from_pretrained(
            model_name, torch_dtype=torch.float32,
            output_hidden_states=True, local_files_only=True,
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
            embed_dim=proj_dim, num_heads=num_attn_heads,
            dropout=attn_dropout, batch_first=True
        )
        self.cross_attn_norm = nn.LayerNorm(proj_dim)

        pooled_dim = proj_dim * 4
        self.mean_head = nn.Sequential(
            nn.Linear(pooled_dim, hidden_dim), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, n_targets)
        )
        self.logvar_head = nn.Sequential(
            nn.Linear(pooled_dim, hidden_dim), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, n_targets)
        )

    def _extract_features(self, pixel_values):
        outputs = self.backbone(pixel_values=pixel_values, output_hidden_states=True)
        hidden = outputs.last_hidden_state
        B, R = hidden.shape[0], self.num_register_tokens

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

        return torch.cat([cls_proj, reg_mean, patch_attn, query_mean], dim=1)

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

        return (w_left * mu_left + w_center * mu_center + w_right * mu_right) / w_sum


def load_and_crop_image(img_path, img_size=576):
    """Load image and return 3 crops (before normalization for TTA)."""
    img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
    H, W = img.shape[:2]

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

    return left, center, right


def process_crop(crop, img_size=576):
    """Resize and normalize a crop."""
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    crop = cv2.resize(crop, (img_size, img_size))
    crop = (crop.astype(np.float32) / 255.0 - mean) / std
    return torch.from_numpy(crop).permute(2, 0, 1).float()


def predict_with_tta(model, left, center, right, img_size, device):
    """
    Run inference with TTA:
    1. Original
    2. Horizontal flip (swap left-right + flip each)
    3. Vertical flip
    """
    preds = []

    # 1. Original
    l = process_crop(left, img_size).unsqueeze(0).to(device)
    c = process_crop(center, img_size).unsqueeze(0).to(device)
    r = process_crop(right, img_size).unsqueeze(0).to(device)
    pred = model(l, c, r).cpu().numpy()[0]
    preds.append(pred)

    # 2. Horizontal flip: swap left-right AND flip each crop horizontally
    l_hflip = process_crop(right[:, ::-1, :].copy(), img_size).unsqueeze(0).to(device)
    c_hflip = process_crop(center[:, ::-1, :].copy(), img_size).unsqueeze(0).to(device)
    r_hflip = process_crop(left[:, ::-1, :].copy(), img_size).unsqueeze(0).to(device)
    pred = model(l_hflip, c_hflip, r_hflip).cpu().numpy()[0]
    preds.append(pred)

    # 3. Vertical flip
    l_vflip = process_crop(left[::-1, :, :].copy(), img_size).unsqueeze(0).to(device)
    c_vflip = process_crop(center[::-1, :, :].copy(), img_size).unsqueeze(0).to(device)
    r_vflip = process_crop(right[::-1, :, :].copy(), img_size).unsqueeze(0).to(device)
    pred = model(l_vflip, c_vflip, r_vflip).cpu().numpy()[0]
    preds.append(pred)

    return np.array(preds)  # (3, n_targets)


def geometric_mean(preds, eps=1.0):
    """
    Geometric mean for positive values.
    preds: (n_samples, n_targets)
    Add eps to handle zeros, subtract after.
    """
    log_preds = np.log(preds + eps)
    return np.exp(log_preds.mean(axis=0)) - eps


def main():
    print("=" * 60)
    print("DINOv3 V5 + TTA + GEOMETRIC MEAN")
    print("=" * 60)
    print("TTA: original + h-flip + v-flip")
    print("Aggregation: geometric mean across folds and TTA")

    test_df = pd.read_csv(DATA_DIR / "test.csv")
    test_images = test_df["image_path"].unique().tolist()
    print(f"Test images: {len(test_images)}")

    # Collect ALL predictions (folds x TTA)
    all_predictions = {img: [] for img in test_images}

    n_folds = 5
    for fold in range(n_folds):
        print(f"\n{'='*40}")
        print(f"FOLD {fold}")
        print(f"{'='*40}")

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

        weights_path = WEIGHTS_DIR / f"dinov3_vitl_3stream_v5_finetuned_fold{fold}.pth"
        state_dict = torch.load(weights_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state_dict)
        model = model.to(device)
        model.eval()

        with torch.no_grad():
            for img_path in tqdm(test_images, desc=f"Fold {fold}"):
                left, center, right = load_and_crop_image(
                    DATA_DIR / img_path, CONFIG["img_size"]
                )
                # Get TTA predictions (3 x n_targets)
                tta_preds = predict_with_tta(
                    model, left, center, right, CONFIG["img_size"], device
                )
                # Add all TTA predictions
                for p in tta_preds:
                    all_predictions[img_path].append(np.clip(p, 0, None))

        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Aggregate with geometric mean
    print("\nAggregating with geometric mean...")
    image_predictions = {}
    for img_path in test_images:
        preds = np.array(all_predictions[img_path])  # (n_folds * 3, n_targets)

        # Geometric mean
        avg_pred = geometric_mean(preds, eps=1.0)
        avg_pred = np.clip(avg_pred, 0, None)

        image_predictions[img_path] = {
            "Dry_Clover_g": float(avg_pred[0]),
            "Dry_Dead_g": float(avg_pred[1]),
            "Dry_Green_g": float(avg_pred[2]),
            "Dry_Total_g": float(avg_pred[0] + avg_pred[1] + avg_pred[2]),
            "GDM_g": float(avg_pred[0] + avg_pred[2]),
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

    # Stats
    print("\nPrediction stats:")
    for col in ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]:
        vals = [image_predictions[img][col] for img in test_images]
        print(f"  {col}: mean={np.mean(vals):.2f}, std={np.std(vals):.2f}, "
              f"min={np.min(vals):.2f}, max={np.max(vals):.2f}")


if __name__ == "__main__":
    main()
