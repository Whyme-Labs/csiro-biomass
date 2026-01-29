"""
DINOv2 2-Stream V9 (Giant) Inference
=====================================
WARNING: DINOv2-Giant may be too large for Kaggle T4 (16GB)
Using aggressive memory optimization.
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
WEIGHTS_DIR = Path("/kaggle/input/dinov2-2stream-v9-weights")
DINOV2_DIR = Path("/kaggle/input/dinov2-giant-pretrained")

# Config - MUST match training exactly
CONFIG = {
    "img_size": 518,
    "n_targets": 3,
    "hidden_dim": 768,
    "dropout": 0.1,
    "n_folds": 5,
    "model_name": "facebook/dinov2-giant",
}

TARGET_COLS = ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]
MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])


class DINOv2TwoStreamRegressorGiant(nn.Module):
    def __init__(self, n_targets=3, hidden_dim=768, dropout=0.1, embed_dim=1536):
        super().__init__()
        self.embed_dim = embed_dim

        # Pooled dim: CLS + avg + max = 3 * embed_dim
        pooled_dim = self.embed_dim * 3

        self.regressor = nn.Sequential(
            nn.LayerNorm(pooled_dim * 2),
            nn.Linear(pooled_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_targets),
        )

    def _pool_tokens(self, hidden_state):
        cls = hidden_state[:, 0]
        patches = hidden_state[:, 1:]
        avg_pool = patches.mean(dim=1)
        max_pool = patches.max(dim=1)[0]
        return torch.cat([cls, avg_pool, max_pool], dim=1)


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
    print("DINOv2 2-Stream V9 (Giant) Inference")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # Load test data
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    test_images = test_df["image_path"].unique().tolist()
    print(f"Test images: {len(test_images)}")

    # Load DINOv2-Giant backbone
    print("Loading DINOv2-Giant backbone...")
    from transformers import Dinov2Model

    try:
        # Try loading from local pretrained directory
        backbone = Dinov2Model.from_pretrained(str(DINOV2_DIR))
    except:
        # Fallback to HuggingFace (needs internet)
        backbone = Dinov2Model.from_pretrained(CONFIG["model_name"])

    backbone = backbone.to(device).half()  # FP16 for memory
    backbone.eval()

    embed_dim = backbone.config.hidden_size
    print(f"Backbone embed_dim: {embed_dim}")

    # Check available folds
    available_folds = []
    for fold in range(CONFIG["n_folds"]):
        weight_path = WEIGHTS_DIR / f"dinov2_2stream_v9_fold{fold}.pth"
        if weight_path.exists():
            available_folds.append(fold)
    print(f"Available folds: {available_folds}")

    # Predict with each fold (one at a time for memory)
    all_fold_preds = []

    for fold in available_folds:
        print(f"\n--- Fold {fold} ---")
        gc.collect()
        torch.cuda.empty_cache()

        # Create regressor head
        head = DINOv2TwoStreamRegressorGiant(
            n_targets=CONFIG["n_targets"],
            hidden_dim=CONFIG["hidden_dim"],
            dropout=CONFIG["dropout"],
            embed_dim=embed_dim
        )

        # Load weights
        weight_path = WEIGHTS_DIR / f"dinov2_2stream_v9_fold{fold}.pth"
        checkpoint = torch.load(weight_path, map_location="cpu")

        # Extract only regressor weights
        regressor_state = {k.replace("regressor.", ""): v for k, v in checkpoint.items()
                          if k.startswith("regressor.")}
        head.regressor.load_state_dict(regressor_state)
        head = head.to(device).half()
        head.eval()

        # Predict
        fold_preds = []

        with torch.no_grad(), torch.cuda.amp.autocast():
            for img_path in tqdm(test_images, desc=f"Fold {fold}"):
                full_path = DATA_DIR / img_path
                x_left, x_right = preprocess_image(full_path, CONFIG["img_size"])
                x_left = x_left.to(device).half()
                x_right = x_right.to(device).half()

                # Get backbone features
                out_left = backbone(pixel_values=x_left)
                out_right = backbone(pixel_values=x_right)

                # Pool features
                emb_left = head._pool_tokens(out_left.last_hidden_state)
                emb_right = head._pool_tokens(out_right.last_hidden_state)

                # Combine and predict
                combined = torch.cat([emb_left, emb_right], dim=1)
                pred = head.regressor(combined)

                fold_preds.append(pred.cpu().float().numpy()[0])

        all_fold_preds.append(np.array(fold_preds))

        # Clear fold model
        del head
        gc.collect()
        torch.cuda.empty_cache()

    # Clear backbone
    del backbone
    gc.collect()
    torch.cuda.empty_cache()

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
