"""
DINOv2 2-Stream v4 Inference (CPT + v3 Architecture)
=====================================================
Key architecture:
- CPT backbone weights (vegetation-pretrained)
- NO LayerNorm before Linear
- NO F.softplus output activation
- dropout=0.1
- img_size=448
- Target order: Clover, Dead, Green
"""

import os
import gc
import sys
import warnings
warnings.filterwarnings("ignore")

# Paths
DATA_DIR = "/kaggle/input/csiro-biomass"
WEIGHTS_DIR = "/kaggle/input/dinov2-2stream-v4-weights-fresh"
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
# Configuration - MATCHING REFERENCE
# =========================================
CONFIG = {
    "img_size": 448,  # Reference uses 448
    "batch_size": 4,
    "n_folds": 5,
    "n_targets": 3,  # Clover, Dead, Green
    "hidden_dim": 512,
    "dropout": 0.1,  # Reference uses 0.1
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")


# =========================================
# Model Architecture - MATCHING REFERENCE
# =========================================
class DINOv2TwoStreamRegressor(nn.Module):
    """
    DINOv2 2-stream model - MATCHING REFERENCE ARCHITECTURE.
    NO LayerNorm, NO F.softplus.
    """
    def __init__(
        self,
        n_targets=3,
        pretrained_path=None,
        hidden_dim=512,
        dropout=0.1,
    ):
        super().__init__()

        print(f"Loading DINOv2 from {pretrained_path}...")
        if pretrained_path and Path(pretrained_path).exists():
            self.backbone = Dinov2Model.from_pretrained(pretrained_path)
        else:
            print("ERROR: Pretrained path not found!")
            self.backbone = Dinov2Model.from_pretrained("facebook/dinov2-large")

        self.embed_dim = self.backbone.config.hidden_size

        # Freeze backbone
        for param in self.backbone.parameters():
            param.requires_grad = False
        print("Backbone frozen")

        # Pooled dim: CLS + avg + max = 3 * embed_dim
        pooled_dim = self.embed_dim * 3

        # Regression head - MATCHING REFERENCE (NO LayerNorm!)
        self.regressor = nn.Sequential(
            nn.Linear(pooled_dim * 2, hidden_dim),  # 2 streams
            nn.GELU(),
            nn.Dropout(dropout),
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

        # NO F.softplus - just return raw output (MATCHING REFERENCE!)
        return self.regressor(combined)


# =========================================
# Dataset - MATCHING REFERENCE
# =========================================
class BiomassTestDataset(Dataset):
    def __init__(self, image_paths, data_dir, img_size=448):
        self.image_paths = image_paths
        self.data_dir = Path(data_dir)
        self.img_size = img_size

        # ImageNet normalization
        self.mean = np.array([0.485, 0.456, 0.406])
        self.std = np.array([0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.image_paths)

    def split_into_two_squares(self, img):
        """Split image into left/right overlapping squares (MATCHING REFERENCE)"""
        H, W = img.shape[:2]

        if W >= H:
            # Landscape: take left and right squares
            left = img[:, :H, :]
            right = img[:, W-H:, :]
        else:
            # Portrait: swap dimensions
            left = img[:W, :, :]
            right = img[H-W:, :, :]

        return left, right

    def to_tensor(self, img):
        """Convert image to tensor and normalize to ImageNet"""
        img = img.astype(np.float32) / 255.0
        img = (img - self.mean) / self.std
        return torch.tensor(img.transpose(2, 0, 1), dtype=torch.float32)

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

        # Split into left/right squares
        x_left, x_right = self.split_into_two_squares(img)

        # Resize to input resolution
        x_left = cv2.resize(x_left, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        x_right = cv2.resize(x_right, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)

        # To tensors
        x_left = self.to_tensor(x_left)
        x_right = self.to_tensor(x_right)

        return {
            "left": x_left,
            "right": x_right,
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
    print("DINOv2 2-STREAM v4 INFERENCE (CPT + v3 Architecture)")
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
        model = DINOv2TwoStreamRegressor(
            n_targets=CONFIG["n_targets"],
            pretrained_path=PRETRAINED_DIR,
            hidden_dim=CONFIG["hidden_dim"],
            dropout=CONFIG["dropout"],
        ).to(device)

        # Load trained weights
        weights_path = f"{WEIGHTS_DIR}/dinov2_2stream_v4_fold{fold}.pth"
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
