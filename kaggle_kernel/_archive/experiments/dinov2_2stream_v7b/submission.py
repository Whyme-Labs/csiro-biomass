"""
DINOv2 2-Stream v7b Inference (GeM Pooling + Deeper Head)
=========================================================
V7b achieved CV 0.7816 ± 0.0372 - slight improvement over V7!
Key changes from V7:
- Generalized Mean (GeM) pooling instead of avg/max
- Deeper regression head (3 layers with LayerNorm)
"""

import os
import gc
import sys
import warnings
warnings.filterwarnings("ignore")

# Paths
DATA_DIR = "/kaggle/input/csiro-biomass"
WEIGHTS_DIR = "/kaggle/input/dinov2-2stream-v7b-weights"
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
    "batch_size": 2,
    "n_folds": 5,
    "n_targets": 3,  # Clover, Dead, Green
    "hidden_dim": 768,  # Larger hidden dim for V7b
    "dropout": 0.15,
    "use_tta": True,
    "use_multicrop": True,
    "gem_p": 3.0,
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")


# =========================================
# GeM Pooling
# =========================================
class GeM(nn.Module):
    def __init__(self, p=3.0, eps=1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x):
        # x: [B, num_patches, dim]
        return x.clamp(min=self.eps).pow(self.p).mean(dim=1).pow(1.0 / self.p)


# =========================================
# Model Architecture (matches V7b training)
# =========================================
class DINOv2TwoStreamRegressorV7b(nn.Module):
    def __init__(
        self,
        n_targets=3,
        pretrained_path=None,
        hidden_dim=768,
        dropout=0.15,
        gem_p=3.0,
    ):
        super().__init__()

        print(f"Loading DINOv2 from {pretrained_path}...")
        if pretrained_path and Path(pretrained_path).exists():
            self.backbone = Dinov2Model.from_pretrained(pretrained_path)
        else:
            print("ERROR: Pretrained path not found!")
            self.backbone = Dinov2Model.from_pretrained("facebook/dinov2-large")

        self.embed_dim = self.backbone.config.hidden_size

        # For inference, we keep backbone frozen (no gradients needed)
        for param in self.backbone.parameters():
            param.requires_grad = False
        print("Backbone frozen")

        # GeM pooling for patch tokens
        self.gem_pool = GeM(p=gem_p)

        # Pooled dim: CLS + GeM = 2 * embed_dim per stream
        pooled_dim = self.embed_dim * 2

        # Deeper regression head with LayerNorm (matches V7b training)
        self.regressor = nn.Sequential(
            nn.LayerNorm(pooled_dim * 2),
            nn.Linear(pooled_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout / 2),
            nn.Linear(hidden_dim // 2, n_targets),
        )

    def _pool_tokens(self, outputs):
        last_hidden = outputs.last_hidden_state
        cls = last_hidden[:, 0]  # CLS token
        patches = last_hidden[:, 1:]  # Patch tokens
        gem = self.gem_pool(patches)  # GeM pooling
        return torch.cat([cls, gem], dim=1)

    def forward(self, x_left, x_right):
        with torch.no_grad():
            out_left = self.backbone(pixel_values=x_left)
            out_right = self.backbone(pixel_values=x_right)

        emb_left = self._pool_tokens(out_left)
        emb_right = self._pool_tokens(out_right)

        combined = torch.cat([emb_left, emb_right], dim=1)

        return self.regressor(combined)


# =========================================
# Dataset with Multi-Crop Support
# =========================================
class BiomassTestDataset(Dataset):
    def __init__(self, image_paths, data_dir, img_size=518, use_multicrop=True):
        self.image_paths = image_paths
        self.data_dir = Path(data_dir)
        self.img_size = img_size
        self.use_multicrop = use_multicrop

        # ImageNet normalization
        self.mean = np.array([0.485, 0.456, 0.406])
        self.std = np.array([0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.image_paths)

    def get_crops(self, img):
        """Extract multiple crops from panoramic image."""
        H, W = img.shape[:2]
        crops = []

        if W >= H:
            side = H
            left = img[:, :side, :]
            center_start = (W - side) // 2
            center = img[:, center_start:center_start+side, :]
            right = img[:, W-side:, :]

            if self.use_multicrop:
                crops = [
                    (left, right),
                    (left, center),
                    (center, right),
                ]
            else:
                crops = [(left, right)]
        else:
            side = W
            left = img[:side, :, :]
            center_start = (H - side) // 2
            center = img[center_start:center_start+side, :, :]
            right = img[H-side:, :, :]

            if self.use_multicrop:
                crops = [
                    (left, right),
                    (left, center),
                    (center, right),
                ]
            else:
                crops = [(left, right)]

        return crops

    def to_tensor(self, img):
        img = img.astype(np.float32) / 255.0
        img = (img - self.mean) / self.std
        return torch.tensor(img.transpose(2, 0, 1), dtype=torch.float32)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        full_path = self.data_dir / img_path

        img = cv2.imread(str(full_path))
        if img is None:
            print(f"Warning: Could not load {full_path}")
            n_crops = 3 if self.use_multicrop else 1
            return {
                "crops": [(
                    torch.zeros(3, self.img_size, self.img_size),
                    torch.zeros(3, self.img_size, self.img_size)
                ) for _ in range(n_crops)],
                "image_path": img_path,
            }

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        crop_pairs = self.get_crops(img)

        processed_crops = []
        for left, right in crop_pairs:
            left_resized = cv2.resize(left, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
            right_resized = cv2.resize(right, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)

            processed_crops.append((
                self.to_tensor(left_resized),
                self.to_tensor(right_resized)
            ))

        return {
            "crops": processed_crops,
            "image_path": img_path,
        }


# =========================================
# Inference Function with TTA
# =========================================
@torch.no_grad()
def run_inference(model, loader, device, use_tta=True):
    model.eval()
    all_preds = []
    all_paths = []

    for batch in tqdm(loader, desc="Inference"):
        crops_list = batch["crops"]
        paths = batch["image_path"]

        batch_preds = []

        for crop_idx in range(len(crops_list)):
            left_batch = crops_list[crop_idx][0].to(device)
            right_batch = crops_list[crop_idx][1].to(device)

            with torch.cuda.amp.autocast():
                pred = model(left_batch, right_batch)
                batch_preds.append(pred.cpu().numpy())

                if use_tta:
                    # TTA: Horizontal flip
                    left_flip = torch.flip(left_batch, dims=[3])
                    right_flip = torch.flip(right_batch, dims=[3])
                    pred_flip = model(left_flip, right_flip)
                    batch_preds.append(pred_flip.cpu().numpy())

        batch_pred_avg = np.mean(batch_preds, axis=0)
        all_preds.append(batch_pred_avg)
        all_paths.extend(paths)

    return np.vstack(all_preds), all_paths


# =========================================
# Custom collate function
# =========================================
def collate_fn(batch):
    n_crops = len(batch[0]["crops"])

    crops_batched = []
    for crop_idx in range(n_crops):
        lefts = torch.stack([b["crops"][crop_idx][0] for b in batch])
        rights = torch.stack([b["crops"][crop_idx][1] for b in batch])
        crops_batched.append((lefts, rights))

    paths = [b["image_path"] for b in batch]

    return {
        "crops": crops_batched,
        "image_path": paths,
    }


# =========================================
# Main
# =========================================
def main():
    print("=" * 60)
    print("DINOv2 2-STREAM v7b INFERENCE (GeM Pooling + Deeper Head)")
    print("=" * 60)
    print(f"Multi-crop: {CONFIG['use_multicrop']}")
    print(f"TTA: {CONFIG['use_tta']}")

    # Load test data
    test_df = pd.read_csv(f"{DATA_DIR}/test.csv")
    test_images = test_df["image_path"].unique().tolist()
    print(f"Test images: {len(test_images)}")

    # Dataset and loader
    test_dataset = BiomassTestDataset(
        test_images,
        DATA_DIR,
        img_size=CONFIG["img_size"],
        use_multicrop=CONFIG["use_multicrop"],
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    # Collect all predictions
    all_fold_preds = []

    for fold in range(CONFIG["n_folds"]):
        print(f"\n--- Fold {fold} ---")

        # Load model
        model = DINOv2TwoStreamRegressorV7b(
            n_targets=CONFIG["n_targets"],
            pretrained_path=PRETRAINED_DIR,
            hidden_dim=CONFIG["hidden_dim"],
            dropout=CONFIG["dropout"],
            gem_p=CONFIG["gem_p"],
        ).to(device)

        # Load trained weights (V7b)
        weights_path = f"{WEIGHTS_DIR}/dinov2_2stream_v7b_fold{fold}.pth"
        if not Path(weights_path).exists():
            print(f"Warning: {weights_path} not found, skipping fold {fold}")
            continue

        state_dict = torch.load(weights_path, map_location=device)
        model.load_state_dict(state_dict)
        print(f"Loaded weights from {weights_path}")

        # Run inference
        preds, paths = run_inference(
            model, test_loader, device,
            use_tta=CONFIG["use_tta"]
        )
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
