"""
DINOv3 2-Stream V14e - Manual Preprocessing Inference
======================================================
CV 0.7508 - Best DINOv3 result!
Key: Manual preprocessing at 512x512 (bypasses AutoImageProcessor's 224x224 resize)

Required Kaggle datasets:
1. dinov3-vith16plus-pretrained: DINOv3 ViT-H16+ pretrained weights
2. dinov3-v14e-weights: Trained fold weights
3. transformers-dev-wheel: Transformers dev with DINOv3 support
"""

import os
import subprocess
import sys

# === KAGGLE SETUP ===
IS_KAGGLE = os.path.exists('/kaggle')

if IS_KAGGLE:
    # Install to /tmp to avoid conflicts and keep out of output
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
            subprocess.run([sys.executable, '-m', 'pip', 'install', wheel_path, '--target', CUSTOM_LIB, '--no-deps', '-q'], check=True)
            print(f"Installed {wheel.split('-')[0]}")

    # Add custom location to the FRONT of sys.path so it takes priority
    sys.path.insert(0, CUSTOM_LIB)

    DATA_DIR = '/kaggle/input/csiro-biomass'
    WEIGHTS_DIR = '/kaggle/input/dinov3-v14e-weights'
    PRETRAINED_DIR = '/kaggle/input/dinov3-vith16plus-pretrained'
else:
    # Local testing
    DATA_DIR = '/Users/sohweimeng/Documents/projects/biomass-ai/kaggle_kernel'
    WEIGHTS_DIR = '/tmp/dinov3-v14e-weights'
    PRETRAINED_DIR = '/tmp/dinov3-pretrained'

import gc
import warnings
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import cv2
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm

# Set up transformers to use local model
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

from transformers import AutoModel

# =========================================
# Configuration (must match training)
# =========================================
CONFIG = {
    "img_size": 512,  # NOT 224! Manual preprocessing
    "batch_size": 2,
    "n_folds": 5,
    "n_targets": 3,  # Clover, Dead, Green
    "hidden_dim": 512,
    "dropout": 0.1,
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")


# =========================================
# Model Architecture (matches V14e training)
# =========================================
class DINOv3SimpleRegressor(nn.Module):
    """DINOv3 with simple head - matches V14e training."""
    def __init__(self, pretrained_path, n_targets=3, hidden_dim=512, dropout=0.1):
        super().__init__()

        print(f"Loading DINOv3 from {pretrained_path}...")
        self.backbone = AutoModel.from_pretrained(pretrained_path)
        self.embed_dim = self.backbone.config.hidden_size
        print(f"DINOv3 embed_dim: {self.embed_dim}")

        # Freeze backbone for inference
        for param in self.backbone.parameters():
            param.requires_grad = False

        # Pooled dim: CLS + avg + max = 3 * embed_dim (per stream)
        # Combined: 2 streams = 6 * embed_dim
        pooled_dim = self.embed_dim * 3
        combined_dim = pooled_dim * 2

        # Simple head (matching V14e training)
        self.head = nn.Sequential(
            nn.Linear(combined_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_targets),
        )

    def _pool_tokens(self, pixel_values):
        """Extract and pool features from DINOv3."""
        outputs = self.backbone(pixel_values=pixel_values)
        hidden_states = outputs.last_hidden_state

        cls_token = hidden_states[:, 0]
        patch_tokens = hidden_states[:, 5:]  # Skip CLS + 4 register tokens

        avg_pool = patch_tokens.mean(dim=1)
        max_pool = patch_tokens.max(dim=1)[0]

        return torch.cat([cls_token, avg_pool, max_pool], dim=1)

    def forward(self, x_left, x_right):
        with torch.no_grad():
            emb_left = self._pool_tokens(x_left)
            emb_right = self._pool_tokens(x_right)

        combined = torch.cat([emb_left, emb_right], dim=1)
        return self.head(combined)


# =========================================
# Dataset with Manual Preprocessing
# =========================================
class BiomassTestDataset(Dataset):
    """Test dataset with MANUAL preprocessing (no AutoImageProcessor!)."""
    def __init__(self, image_paths, data_dir, img_size=512):
        self.image_paths = image_paths
        self.data_dir = Path(data_dir)
        self.img_size = img_size

        # ImageNet normalization (same as training)
        self.mean = np.array([0.485, 0.456, 0.406])
        self.std = np.array([0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.image_paths)

    def split_into_two_squares(self, img):
        H, W = img.shape[:2]
        if W >= H:
            return img[:, :H, :], img[:, W-H:, :]
        else:
            return img[:W, :, :], img[H-W:, :, :]

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        full_path = self.data_dir / img_path

        img = cv2.imread(str(full_path))
        if img is None:
            print(f"Warning: Could not load {full_path}")
            return {
                "left": torch.zeros(3, self.img_size, self.img_size),
                "right": torch.zeros(3, self.img_size, self.img_size),
                "image_path": img_path,
            }

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        left, right = self.split_into_two_squares(img)

        # Resize to img_size (512, divisible by patch size 16)
        left = cv2.resize(left, (self.img_size, self.img_size))
        right = cv2.resize(right, (self.img_size, self.img_size))

        # MANUAL normalization (same as training!)
        left = (left.astype(np.float32) / 255.0 - self.mean) / self.std
        right = (right.astype(np.float32) / 255.0 - self.mean) / self.std

        # Convert to tensor (C, H, W)
        left = torch.from_numpy(left).permute(2, 0, 1).float()
        right = torch.from_numpy(right).permute(2, 0, 1).float()

        return {
            "left": left,
            "right": right,
            "image_path": img_path,
        }


# =========================================
# Inference
# =========================================
@torch.no_grad()
def run_inference(model, loader, device):
    model.eval()
    all_preds = []
    all_paths = []

    for batch in tqdm(loader, desc="Inference"):
        left = batch["left"].to(device)
        right = batch["right"].to(device)
        paths = batch["image_path"]

        with torch.cuda.amp.autocast():
            pred = model(left, right)

        all_preds.append(pred.cpu().numpy())
        all_paths.extend(paths)

    return np.vstack(all_preds), all_paths


# =========================================
# Main
# =========================================
def main():
    print("=" * 60)
    print("DINOv3 2-STREAM V14e INFERENCE")
    print("Manual Preprocessing at 512x512")
    print("=" * 60)

    # Load test data
    test_df = pd.read_csv(f"{DATA_DIR}/test.csv")
    test_images = test_df["image_path"].unique().tolist()
    print(f"Test images: {len(test_images)}")

    # Dataset and loader
    test_dataset = BiomassTestDataset(
        test_images,
        DATA_DIR,
        img_size=CONFIG["img_size"],
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    # Collect all predictions
    all_fold_preds = []

    for fold in range(CONFIG["n_folds"]):
        print(f"\n--- Fold {fold} ---")

        # Load model
        model = DINOv3SimpleRegressor(
            pretrained_path=PRETRAINED_DIR,
            n_targets=CONFIG["n_targets"],
            hidden_dim=CONFIG["hidden_dim"],
            dropout=CONFIG["dropout"],
        ).to(device)

        # Load trained weights (V14e)
        weights_path = f"{WEIGHTS_DIR}/dinov3_v14e_manual_fold{fold}.pth"
        if not Path(weights_path).exists():
            print(f"Warning: {weights_path} not found, skipping fold {fold}")
            continue

        state_dict = torch.load(weights_path, map_location=device)
        model.load_state_dict(state_dict)
        print(f"Loaded weights from {weights_path}")

        # Run inference
        preds, paths = run_inference(model, test_loader, device)
        all_fold_preds.append(preds)

        # Cleanup
        del model, state_dict
        gc.collect()
        torch.cuda.empty_cache()

    if not all_fold_preds:
        raise RuntimeError("No fold weights found!")

    # Average predictions across folds
    ensemble_preds = np.mean(all_fold_preds, axis=0)
    print(f"\nEnsemble predictions shape: {ensemble_preds.shape}")

    # Build predictions dict
    # Model output order: Clover, Dead, Green
    image_predictions = {}
    for i, img_path in enumerate(test_images):
        pred_clover = float(np.clip(ensemble_preds[i, 0], 0, None))
        pred_dead = float(np.clip(ensemble_preds[i, 1], 0, None))
        pred_green = float(np.clip(ensemble_preds[i, 2], 0, None))

        # Derive GDM and Total
        pred_gdm = pred_green + pred_clover
        pred_total = pred_green + pred_dead + pred_clover

        image_predictions[img_path] = {
            "Dry_Clover_g": pred_clover,
            "Dry_Dead_g": pred_dead,
            "Dry_Green_g": pred_green,
            "GDM_g": pred_gdm,
            "Dry_Total_g": pred_total,
        }

    # Create submission
    submission = []
    for _, row in test_df.iterrows():
        sample_id = row["sample_id"]
        img_path = row["image_path"]
        target_name = row["target_name"]

        pred_value = image_predictions[img_path][target_name]
        submission.append({
            "sample_id": sample_id,
            "target": pred_value,
        })

    submission_df = pd.DataFrame(submission)
    submission_df.to_csv("submission.csv", index=False)

    print(f"\nSubmission saved: {len(submission_df)} rows")
    print(submission_df.head(10))

    # Stats
    print("\n--- Prediction Stats ---")
    for target in ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g", "GDM_g", "Dry_Total_g"]:
        vals = [p[target] for p in image_predictions.values()]
        print(f"{target}: mean={np.mean(vals):.2f}, std={np.std(vals):.2f}, "
              f"min={np.min(vals):.2f}, max={np.max(vals):.2f}")


if __name__ == "__main__":
    main()
