"""
DINOv3 2-Stream V15 - Kaggle Submission
========================================
Proper V15 port with norm-saliency pooling, heteroscedastic fusion,
and patchwise density regression. CRITICAL: Skip register tokens!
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

    # Install all dependencies in order (matching V14e)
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
    WEIGHTS_DIR = '/kaggle/input/dinov3-v15-weights'
    PRETRAINED_DIR = '/kaggle/input/dinov3-vith16plus-pretrained'
else:
    DATA_DIR = '/tmp/test_data'
    WEIGHTS_DIR = '/tmp/weights'
    PRETRAINED_DIR = '/tmp/pretrained'

# Set offline mode for transformers
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import cv2
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
from transformers import AutoModel


# === Configuration (MUST match training exactly) ===
CONFIG = {
    "img_size": 512,
    "n_targets": 3,
    "hidden_dim": 512,
    "proj_dim": 256,
    "patch_hidden": 128,
    "dropout": 0.1,
    "saliency_temp": 0.1,
    "num_register_tokens": 4,
    "model_name": "facebook/dinov3-vith16plus-pretrain-lvd1689m",
}


class DINOv3TripleInnovation(nn.Module):
    """
    DINOv3 with V15 innovations - inference only version.
    CRITICAL: Match training architecture exactly!
    """
    def __init__(self, pretrained_path, n_targets=3, hidden_dim=512, proj_dim=256,
                 patch_hidden=128, dropout=0.1, saliency_temp=0.1, num_register_tokens=4):
        super().__init__()

        print(f"Loading DINOv3 from {pretrained_path}...")
        self.backbone = AutoModel.from_pretrained(pretrained_path, local_files_only=True)
        self.embed_dim = self.backbone.config.hidden_size
        self.n_targets = n_targets
        self.saliency_temp = saliency_temp
        self.num_register_tokens = num_register_tokens

        print(f"DINOv3 embed_dim: {self.embed_dim}")
        print(f"Register tokens to skip: {num_register_tokens}")

        # Project to fixed dimension
        self.proj_left = nn.Sequential(
            nn.LayerNorm(self.embed_dim),
            nn.Linear(self.embed_dim, proj_dim)
        )
        self.proj_right = nn.Sequential(
            nn.LayerNorm(self.embed_dim),
            nn.Linear(self.embed_dim, proj_dim)
        )

        # Saliency projection for norm-saliency
        self.saliency_proj = nn.Linear(self.embed_dim, 1)

        # Patchwise Density Head
        self.patch_density_left = nn.Sequential(
            nn.Linear(proj_dim, patch_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(patch_hidden, n_targets),
            nn.Softplus()
        )
        self.patch_density_right = nn.Sequential(
            nn.Linear(proj_dim, patch_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(patch_hidden, n_targets),
            nn.Softplus()
        )

        # Pooled dim: CLS + avg + saliency_weighted = 3 * proj_dim
        pooled_dim = proj_dim * 3

        # Heteroscedastic heads
        self.mean_head_left = nn.Sequential(
            nn.Linear(pooled_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_targets)
        )
        self.logvar_head_left = nn.Sequential(
            nn.Linear(pooled_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_targets)
        )
        self.mean_head_right = nn.Sequential(
            nn.Linear(pooled_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_targets)
        )
        self.logvar_head_right = nn.Sequential(
            nn.Linear(pooled_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_targets)
        )

    def _compute_norm_saliency(self, patch_tokens):
        """Compute saliency weights using learned projection."""
        saliency_scores = self.saliency_proj(patch_tokens).squeeze(-1)  # (B, N)
        saliency_weights = F.softmax(saliency_scores / self.saliency_temp, dim=-1)
        return saliency_weights

    def _extract_features(self, pixel_values, proj_layer):
        """
        Extract patch tokens, EXCLUDING register tokens.
        DINOv3 sequence: [CLS] + [REG x R] + [PATCH x N]
        """
        outputs = self.backbone(pixel_values=pixel_values)
        hidden_states = outputs.last_hidden_state  # (B, 1+R+N, D)

        # Extract CLS (index 0)
        cls_token = hidden_states[:, 0]  # (B, D)

        # Extract PATCH tokens (skip CLS and register tokens)
        patch_start_idx = 1 + self.num_register_tokens
        patch_tokens = hidden_states[:, patch_start_idx:]  # (B, N, D)

        # Compute saliency on patch tokens only
        saliency_weights = self._compute_norm_saliency(patch_tokens)  # (B, N)

        # Project tokens
        patch_proj = proj_layer(patch_tokens)  # (B, N, proj_dim)
        cls_proj = proj_layer(cls_token)  # (B, proj_dim)

        # Pooling
        avg_pool = patch_proj.mean(dim=1)  # (B, proj_dim)
        saliency_pool = torch.einsum('bn,bnd->bd', saliency_weights, patch_proj)  # (B, proj_dim)

        # Concatenate: CLS + avg + saliency_weighted
        pooled = torch.cat([cls_proj, avg_pool, saliency_pool], dim=1)  # (B, 3*proj_dim)

        return pooled, patch_proj, saliency_weights

    def forward(self, x_left, x_right, training=False):
        # Extract features
        pooled_left, patches_left, saliency_left = self._extract_features(x_left, self.proj_left)
        pooled_right, patches_right, saliency_right = self._extract_features(x_right, self.proj_right)

        # Per-patch density prediction (no token dropout for inference)
        density_left = self.patch_density_left(patches_left)
        density_right = self.patch_density_right(patches_right)

        # Saliency-weighted aggregation
        patch_pred_left = torch.einsum('bn,bnt->bt', saliency_left, density_left)
        patch_pred_right = torch.einsum('bn,bnt->bt', saliency_right, density_right)

        # Heteroscedastic predictions
        mu_left = self.mean_head_left(pooled_left)
        logvar_left = torch.clamp(self.logvar_head_left(pooled_left), -6, 3)

        mu_right = self.mean_head_right(pooled_right)
        logvar_right = torch.clamp(self.logvar_head_right(pooled_right), -6, 3)

        # Inverse-variance weighting
        w_left = torch.exp(-logvar_left)
        w_right = torch.exp(-logvar_right)

        eps = 1e-6
        mu_fused = (w_left * mu_left + w_right * mu_right) / (w_left + w_right + eps)

        # Combine predictions
        patch_pred = (patch_pred_left + patch_pred_right) / 2
        final_pred = (mu_fused + patch_pred) / 2

        return {'pred': final_pred}


class TestDataset(Dataset):
    """Dataset for test inference - matches training preprocessing exactly."""
    def __init__(self, image_paths, data_dir, img_size=512):
        self.image_paths = image_paths
        self.data_dir = Path(data_dir)
        self.img_size = img_size

        # ImageNet normalization (MUST match training)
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
        img = cv2.cvtColor(cv2.imread(str(self.data_dir / img_path)), cv2.COLOR_BGR2RGB)

        left, right = self.split_into_two_squares(img)
        left = cv2.resize(left, (self.img_size, self.img_size))
        right = cv2.resize(right, (self.img_size, self.img_size))

        # Normalize (MUST match training)
        left = (left.astype(np.float32) / 255.0 - self.mean) / self.std
        right = (right.astype(np.float32) / 255.0 - self.mean) / self.std

        left = torch.from_numpy(left).permute(2, 0, 1).float()
        right = torch.from_numpy(right).permute(2, 0, 1).float()

        return {"left": left, "right": right, "path": img_path}


def main():
    print("=" * 60)
    print("DINOv3 2-STREAM V15 SUBMISSION")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Use global paths defined at top of file
    data_dir = Path(DATA_DIR)
    weights_dir = Path(WEIGHTS_DIR)
    pretrained_dir = Path(PRETRAINED_DIR)

    # Load test data
    test_df = pd.read_csv(data_dir / "test.csv")
    test_images = test_df["image_path"].unique().tolist()
    print(f"Test images: {len(test_images)}")

    test_dataset = TestDataset(test_images, data_dir, CONFIG["img_size"])
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=2)

    # Find weight files
    weight_files = sorted(weights_dir.glob("dinov3_v15_fold*.pth"))
    if not weight_files:
        weight_files = sorted(weights_dir.glob("*.pth"))
    print(f"Found {len(weight_files)} weight files")

    # Collect predictions from all folds
    all_predictions = {}

    for weight_path in weight_files:
        print(f"\nLoading {weight_path.name}...")

        # Create model using local pretrained directory
        model = DINOv3TripleInnovation(
            pretrained_dir,
            n_targets=CONFIG["n_targets"],
            hidden_dim=CONFIG["hidden_dim"],
            proj_dim=CONFIG["proj_dim"],
            patch_hidden=CONFIG["patch_hidden"],
            dropout=CONFIG["dropout"],
            saliency_temp=CONFIG["saliency_temp"],
            num_register_tokens=CONFIG["num_register_tokens"]
        ).to(device)

        # Load weights
        state_dict = torch.load(weight_path, map_location=device, weights_only=True)
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        print(f"Loaded {len(state_dict)} keys")

        # Inference
        fold_preds = {}
        with torch.no_grad(), torch.cuda.amp.autocast():
            for batch in tqdm(test_loader, desc="Inference"):
                left = batch["left"].to(device)
                right = batch["right"].to(device)
                path = batch["path"][0]

                outputs = model(left, right, training=False)
                pred = outputs['pred'].cpu().numpy()[0]

                fold_preds[path] = pred

        # Accumulate
        for path, pred in fold_preds.items():
            if path not in all_predictions:
                all_predictions[path] = []
            all_predictions[path].append(pred)

        # Clear memory
        del model, state_dict
        torch.cuda.empty_cache()
        import gc
        gc.collect()

    # Average predictions across folds
    print("\nAveraging predictions across folds...")
    image_predictions = {}
    for path, preds in all_predictions.items():
        avg_pred = np.mean(preds, axis=0)
        # Clip to non-negative
        avg_pred = np.clip(avg_pred, 0, None)

        pred_clover = float(avg_pred[0])
        pred_dead = float(avg_pred[1])
        pred_green = float(avg_pred[2])

        image_predictions[path] = {
            "Dry_Clover_g": pred_clover,
            "Dry_Dead_g": pred_dead,
            "Dry_Green_g": pred_green,
            "Dry_Total_g": pred_clover + pred_dead + pred_green,
            "GDM_g": pred_clover + pred_green,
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

    print(f"\nSubmission saved: {len(submission_df)} rows")
    print(submission_df.head(10))

    # Stats
    print("\nPrediction stats:")
    for target in ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g", "Dry_Total_g", "GDM_g"]:
        values = [p[target] for p in image_predictions.values()]
        print(f"  {target}: mean={np.mean(values):.2f}, std={np.std(values):.2f}, "
              f"min={np.min(values):.2f}, max={np.max(values):.2f}")


if __name__ == "__main__":
    main()
