"""
DINOv2 2-Stream V7d Inference - Unfreeze 2 Layers
==================================================
FIXED: Now loads finetuned backbone layers, not just the head!
"""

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

# Paths
DATA_DIR = Path("/kaggle/input/csiro-biomass")
WEIGHTS_DIR = Path("/kaggle/input/dinov2-2stream-v7d-weights")
DINOV2_DIR = Path("/kaggle/input/dinov2-large-pretrained")

# Config - MUST match training exactly
CONFIG = {
    "img_size": 518,
    "n_targets": 3,
    "hidden_dim": 512,
    "dropout": 0.1,
    "n_folds": 5,
    "unfreeze_layers": 2,
}

MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])


class DINOv2TwoStreamRegressor(nn.Module):
    """Full model matching training architecture exactly."""
    def __init__(self, backbone, n_targets=3, hidden_dim=512, dropout=0.1):
        super().__init__()
        self.backbone = backbone
        self.embed_dim = backbone.config.hidden_size

        # Pooled dim: CLS + avg + max = 3 * embed_dim
        pooled_dim = self.embed_dim * 3

        self.regressor = nn.Sequential(
            nn.Linear(pooled_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_targets),
        )

    def _pool_tokens(self, outputs):
        last_hidden = outputs.last_hidden_state
        cls = last_hidden[:, 0]
        patches = last_hidden[:, 1:]
        return torch.cat([cls, patches.mean(dim=1), patches.max(dim=1)[0]], dim=1)

    def forward(self, x_left, x_right):
        emb_left = self._pool_tokens(self.backbone(pixel_values=x_left))
        emb_right = self._pool_tokens(self.backbone(pixel_values=x_right))
        return self.regressor(torch.cat([emb_left, emb_right], dim=1))


def split_into_two_squares(img):
    H, W = img.shape[:2]
    if W >= H:
        return img[:, :H, :], img[:, W-H:, :]
    return img[:W, :, :], img[H-W:, :, :]


def preprocess_image(img_path, img_size):
    img = cv2.imread(str(img_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    x_left, x_right = split_into_two_squares(img)
    x_left = cv2.resize(x_left, (img_size, img_size))
    x_right = cv2.resize(x_right, (img_size, img_size))

    def to_tensor(x):
        x = x.astype(np.float32) / 255.0
        x = (x - MEAN) / STD
        return torch.tensor(x.transpose(2, 0, 1), dtype=torch.float32)

    return to_tensor(x_left).unsqueeze(0), to_tensor(x_right).unsqueeze(0)


def main():
    print("=" * 60)
    print("DINOv2 2-Stream V7d (Unfreeze 2 Layers) Inference")
    print("FIXED: Loading finetuned backbone layers!")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load test data
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    test_images = test_df["image_path"].unique().tolist()
    print(f"Test images: {len(test_images)}")

    # Check available folds
    available_folds = []
    for fold in range(CONFIG["n_folds"]):
        weight_path = WEIGHTS_DIR / f"dinov2_2stream_v7d_fold{fold}.pth"
        if weight_path.exists():
            available_folds.append(fold)
    print(f"Available folds: {available_folds}")

    # Predict with each fold
    all_fold_preds = []

    for fold in available_folds:
        print(f"\n--- Fold {fold} ---")
        gc.collect()
        torch.cuda.empty_cache()

        try:
            # Load DINOv2-Large backbone fresh for each fold
            print("Loading DINOv2-Large backbone...")
            from transformers import Dinov2Model

            try:
                backbone = Dinov2Model.from_pretrained(str(DINOV2_DIR))
            except:
                backbone = Dinov2Model.from_pretrained("facebook/dinov2-large")

            # Create full model
            model = DINOv2TwoStreamRegressor(
                backbone=backbone,
                n_targets=CONFIG["n_targets"],
                hidden_dim=CONFIG["hidden_dim"],
                dropout=CONFIG["dropout"]
            )

            # Load FULL checkpoint (includes finetuned backbone layers!)
            weight_path = WEIGHTS_DIR / f"dinov2_2stream_v7d_fold{fold}.pth"
            checkpoint = torch.load(weight_path, map_location="cpu")

            # Debug: show what keys are in checkpoint
            backbone_keys = [k for k in checkpoint.keys() if k.startswith("backbone.")]
            regressor_keys = [k for k in checkpoint.keys() if k.startswith("regressor.")]
            print(f"  Checkpoint has {len(backbone_keys)} backbone keys, {len(regressor_keys)} regressor keys")

            # Load full state dict
            model.load_state_dict(checkpoint, strict=False)
            print(f"  Loaded full model weights (including finetuned backbone)")

            model = model.to(device).half()
            model.eval()

            # Predict
            fold_preds = []

            with torch.no_grad(), torch.cuda.amp.autocast():
                for img_path in tqdm(test_images, desc=f"Fold {fold}"):
                    full_path = DATA_DIR / img_path
                    x_left, x_right = preprocess_image(full_path, CONFIG["img_size"])
                    x_left = x_left.to(device).half()
                    x_right = x_right.to(device).half()

                    pred = model(x_left, x_right)
                    fold_preds.append(pred.cpu().float().numpy()[0])

            all_fold_preds.append(np.array(fold_preds))

            del model, backbone
            gc.collect()
            torch.cuda.empty_cache()

        except Exception as e:
            print(f"Fold {fold} failed: {e}")
            import traceback
            traceback.print_exc()
            gc.collect()
            torch.cuda.empty_cache()
            continue

    # Ensemble predictions
    print("\nEnsembling predictions...")
    avg_preds = np.mean(all_fold_preds, axis=0)
    avg_preds = np.clip(avg_preds, 0, None)

    # Build image predictions dict
    image_predictions = {}
    for i, img_path in enumerate(test_images):
        pred = avg_preds[i]
        pred_clover = pred[0]
        pred_dead = pred[1]
        pred_green = pred[2]
        pred_gdm = pred_green + pred_clover
        pred_total = pred_green + pred_dead + pred_clover

        image_predictions[img_path] = {
            "Dry_Clover_g": float(pred_clover),
            "Dry_Dead_g": float(pred_dead),
            "Dry_Green_g": float(pred_green),
            "GDM_g": float(pred_gdm),
            "Dry_Total_g": float(pred_total),
        }

    # Create submission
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
    print(submission_df.head())


if __name__ == "__main__":
    main()
