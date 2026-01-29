"""
DINOv2 2-Stream v2 Inference with TTA
=====================================
- Higher resolution (518px)
- 8x Test-Time Augmentation
- Constraint enforcement
"""

import os
import gc
import sys
import warnings
warnings.filterwarnings("ignore")

# Paths
DATA_DIR = "/kaggle/input/csiro-biomass"
WEIGHTS_DIR = "/kaggle/input/dinov2-2stream-v2-weights"
PRETRAINED_DIR = "/kaggle/input/dinov2-large-pretrained"

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import cv2
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm

# Set up transformers to use local model
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

from transformers import Dinov2Model, Dinov2Config

# =========================================
# Configuration
# =========================================
CONFIG = {
    "img_size": 518,  # DINOv2 native resolution
    "batch_size": 2,  # Reduced for TTA
    "n_folds": 5,
    "n_targets": 3,  # Green, Dead, Clover
    "hidden_dim": 512,
    "dropout": 0.3,
    "use_tta": True,  # Enable TTA
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")


# =========================================
# Model Architecture (MUST MATCH TRAINING)
# =========================================
class DINOv2TwoStream(nn.Module):
    """
    DINOv2 2-stream model.
    Processes left and right image halves separately.
    """
    def __init__(
        self,
        n_targets=3,
        pretrained_path=None,
        hidden_dim=512,
        dropout=0.3,
    ):
        super().__init__()

        print(f"Loading DINOv2 from {pretrained_path}...")
        if pretrained_path and Path(pretrained_path).exists():
            self.backbone = Dinov2Model.from_pretrained(pretrained_path)
        else:
            print("ERROR: Pretrained path not found!")
            self.backbone = Dinov2Model.from_pretrained("facebook/dinov2-large")

        self.embed_dim = self.backbone.config.hidden_size

        # Freeze backbone (matching training)
        for param in self.backbone.parameters():
            param.requires_grad = False
        print("Backbone frozen")

        # Pooled dim: CLS + avg + max = 3 * embed_dim
        pooled_dim = self.embed_dim * 3

        # Regression head (processes both streams)
        self.regressor = nn.Sequential(
            nn.LayerNorm(pooled_dim * 2),  # 2 streams
            nn.Dropout(dropout),
            nn.Linear(pooled_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim, n_targets),
        )

    def _pool_tokens(self, outputs):
        """Pool DINOv2 outputs: CLS + avg + max"""
        last_hidden = outputs.last_hidden_state
        cls = last_hidden[:, 0]
        patches = last_hidden[:, 1:]

        avg_pool = patches.mean(dim=1)
        max_pool = patches.max(dim=1)[0]

        return torch.cat([cls, avg_pool, max_pool], dim=1)

    def forward(self, x_left, x_right):
        # Process both streams
        with torch.no_grad():
            out_left = self.backbone(pixel_values=x_left)
            out_right = self.backbone(pixel_values=x_right)

        emb_left = self._pool_tokens(out_left)
        emb_right = self._pool_tokens(out_right)

        combined = torch.cat([emb_left, emb_right], dim=1)
        out = self.regressor(combined)

        return F.softplus(out)  # Ensure positive


# =========================================
# TTA Functions
# =========================================
def apply_tta_transform(img, transform_idx):
    """Apply TTA transformation to image"""
    # 8 transformations: identity + 3 rotations + horizontal flip + 3 flipped rotations
    if transform_idx == 0:
        return img  # Identity
    elif transform_idx == 1:
        return np.rot90(img, 1)  # 90 degrees
    elif transform_idx == 2:
        return np.rot90(img, 2)  # 180 degrees
    elif transform_idx == 3:
        return np.rot90(img, 3)  # 270 degrees
    elif transform_idx == 4:
        return np.fliplr(img)  # Horizontal flip
    elif transform_idx == 5:
        return np.rot90(np.fliplr(img), 1)  # Flip + 90
    elif transform_idx == 6:
        return np.rot90(np.fliplr(img), 2)  # Flip + 180
    elif transform_idx == 7:
        return np.rot90(np.fliplr(img), 3)  # Flip + 270
    return img


# =========================================
# Dataset (MUST MATCH TRAINING)
# =========================================
class BiomassTestDataset(Dataset):
    def __init__(self, image_paths, data_dir, img_size=518, tta_idx=0):
        self.image_paths = image_paths
        self.data_dir = Path(data_dir)
        self.img_size = img_size
        self.tta_idx = tta_idx

        # ImageNet normalization (matching training)
        self.mean = np.array([0.485, 0.456, 0.406])
        self.std = np.array([0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.image_paths)

    def split_into_squares(self, img):
        """Split image into left/right overlapping squares (MATCHING TRAINING)"""
        H, W = img.shape[:2]

        if W >= H:
            # Landscape: take left and right squares
            left_img = img[:, :H, :]
            right_img = img[:, W-H:, :]
        else:
            # Portrait: take top and bottom squares
            left_img = img[:W, :, :]
            right_img = img[H-W:, :, :]

        return left_img, right_img

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        full_path = self.data_dir / img_path

        # Load image
        img = cv2.imread(str(full_path))
        if img is None:
            print(f"Warning: Could not load {full_path}")
            return {
                "left": torch.zeros(3, self.img_size, self.img_size),
                "right": torch.zeros(3, self.img_size, self.img_size),
                "image_path": img_path,
            }

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Apply TTA transformation
        img = apply_tta_transform(img, self.tta_idx)
        img = np.ascontiguousarray(img)

        # Split into left/right squares (matching training)
        left_img, right_img = self.split_into_squares(img)

        # Resize to DINOv2 native resolution
        left_img = cv2.resize(left_img, (self.img_size, self.img_size))
        right_img = cv2.resize(right_img, (self.img_size, self.img_size))

        # Normalize for DINOv2 (matching training)
        left_norm = (left_img.astype(np.float32) / 255.0 - self.mean) / self.std
        right_norm = (right_img.astype(np.float32) / 255.0 - self.mean) / self.std

        # To tensors
        left_tensor = torch.tensor(left_norm.transpose(2, 0, 1), dtype=torch.float32)
        right_tensor = torch.tensor(right_norm.transpose(2, 0, 1), dtype=torch.float32)

        return {
            "left": left_tensor,
            "right": right_tensor,
            "image_path": img_path,
        }


# =========================================
# Inference Function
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
            preds = model(left, right)

        all_preds.append(preds.cpu().numpy())
        all_paths.extend(paths)

    return np.vstack(all_preds), all_paths


# =========================================
# Main
# =========================================
def main():
    print("=" * 60)
    print("DINOv2 2-STREAM v2 INFERENCE WITH TTA")
    print("=" * 60)

    # Load test data
    test_df = pd.read_csv(f"{DATA_DIR}/test.csv")
    test_images = test_df["image_path"].unique().tolist()
    print(f"Test images: {len(test_images)}")

    # Number of TTA transforms
    n_tta = 8 if CONFIG["use_tta"] else 1
    print(f"Using {n_tta}x TTA")

    # Collect all predictions
    all_fold_tta_preds = []

    for fold in range(CONFIG["n_folds"]):
        print(f"\n--- Fold {fold} ---")

        # Load model
        model = DINOv2TwoStream(
            n_targets=CONFIG["n_targets"],
            pretrained_path=PRETRAINED_DIR,
            hidden_dim=CONFIG["hidden_dim"],
            dropout=CONFIG["dropout"],
        ).to(device)

        # Load trained weights
        weights_path = f"{WEIGHTS_DIR}/dinov2_2stream_v2_fold{fold}.pth"
        if not Path(weights_path).exists():
            print(f"Warning: {weights_path} not found, skipping fold {fold}")
            continue

        state_dict = torch.load(weights_path, map_location=device)
        model.load_state_dict(state_dict)
        print(f"Loaded weights from {weights_path}")

        # TTA predictions for this fold
        fold_tta_preds = []

        for tta_idx in range(n_tta):
            if n_tta > 1:
                print(f"  TTA {tta_idx+1}/{n_tta}")

            test_dataset = BiomassTestDataset(
                test_images,
                DATA_DIR,
                img_size=CONFIG["img_size"],
                tta_idx=tta_idx,
            )
            test_loader = DataLoader(
                test_dataset,
                batch_size=CONFIG["batch_size"],
                shuffle=False,
                num_workers=2,
                pin_memory=True,
            )

            preds, paths = run_inference(model, test_loader, device)
            fold_tta_preds.append(preds)

        # Average TTA predictions for this fold
        fold_avg = np.mean(fold_tta_preds, axis=0)
        all_fold_tta_preds.append(fold_avg)

        # Cleanup
        del model, state_dict
        gc.collect()
        torch.cuda.empty_cache()

    if not all_fold_tta_preds:
        raise RuntimeError("No fold weights found!")

    # Average predictions across folds (in log space for robustness)
    log_preds = [np.log1p(np.clip(p, 0, None)) for p in all_fold_tta_preds]
    avg_log = np.mean(log_preds, axis=0)
    ensemble_preds = np.expm1(avg_log)

    print(f"\nEnsemble predictions shape: {ensemble_preds.shape}")

    # Build predictions dict (matching training order: Green, Dead, Clover)
    image_predictions = {}
    for i, img_path in enumerate(test_images):
        pred_green = float(np.clip(ensemble_preds[i, 0], 0, None))
        pred_dead = float(np.clip(ensemble_preds[i, 1], 0, None))
        pred_clover = float(np.clip(ensemble_preds[i, 2], 0, None))

        # Enforce constraints: GDM = Green + Clover, Total = Green + Dead + Clover
        pred_gdm = pred_green + pred_clover
        pred_total = pred_green + pred_dead + pred_clover

        image_predictions[img_path] = {
            "Dry_Green_g": pred_green,
            "Dry_Dead_g": pred_dead,
            "Dry_Clover_g": pred_clover,
            "GDM_g": pred_gdm,
            "Dry_Total_g": pred_total,
        }

    # Create submission (MATCHING WORKING PATTERN)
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
    for target in ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g", "GDM_g", "Dry_Total_g"]:
        vals = [p[target] for p in image_predictions.values()]
        print(f"{target}: mean={np.mean(vals):.2f}, std={np.std(vals):.2f}, "
              f"min={np.min(vals):.2f}, max={np.max(vals):.2f}")


if __name__ == "__main__":
    main()
