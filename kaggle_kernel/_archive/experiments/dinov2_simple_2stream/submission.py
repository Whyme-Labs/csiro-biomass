"""
DINOv2 Simple 2-Stream Inference Script for Kaggle
===================================================
Matches the 0.67 LB reference notebook exactly:
- DINOv2-Large backbone (frozen)
- 2-stream (left/right splits)
- Simple CLS + avg + max pooling (NO masks, NO vegetation encoder)
- Predicts (Clover, Dead, Green), derives Total and GDM

Target: 0.67+ LB
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
import albumentations as A
from albumentations.pytorch import ToTensorV2
from transformers import AutoModel

# Paths
DATA_DIR = Path("/kaggle/input/csiro-biomass")
WEIGHTS_DIR = Path("/kaggle/input/dinov2-simple-2stream-weights")
DINOV2_DIR = Path("/kaggle/input/dinov2-large-hf")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 448
BATCH_SIZE = 8


# =========================================
# Model Architecture - Matches Reference
# =========================================
class DINOv2TwoStreamRegressor(nn.Module):
    """
    Simple 2-stream DINOv2 regressor - matches simonedegasperis/inference-dinov2-2-streams
    """
    def __init__(self, n_targets=3, model_path=None, freeze_backbone=True, hidden_dim=512, dropout=0.1):
        super().__init__()

        # Load DINOv2
        print(f"Loading DINOv2 from {model_path}...")
        self.backbone = AutoModel.from_pretrained(model_path, local_files_only=True)
        embed_dim = self.backbone.config.hidden_size  # 1024 for large

        # Pooled dimension: CLS + avg + max
        pooled_dim = embed_dim * 3

        # Simple regressor head
        self.regressor = nn.Sequential(
            nn.Linear(pooled_dim * 2, hidden_dim),  # *2 for left+right streams
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_targets)
        )

        # Freeze backbone
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

    def _pool_tokens(self, outputs):
        """Simple CLS + avg + max pooling"""
        last_hidden = outputs.last_hidden_state
        cls = last_hidden[:, 0]
        patches = last_hidden[:, 1:]

        avg_pool = patches.mean(dim=1)
        max_pool = patches.max(dim=1)[0]

        return torch.cat([cls, avg_pool, max_pool], dim=1)

    def forward(self, x_left, x_right):
        out_l = self.backbone(pixel_values=x_left)
        out_r = self.backbone(pixel_values=x_right)

        emb_l = self._pool_tokens(out_l)
        emb_r = self._pool_tokens(out_r)

        combined = torch.cat([emb_l, emb_r], dim=1)
        return self.regressor(combined)


# =========================================
# Preprocessing - Matches Reference
# =========================================
def get_transforms():
    return A.Compose([
        A.Resize(IMG_SIZE, IMG_SIZE),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


def split_into_two_squares(img):
    """Split rectangular image into two square crops (left & right)"""
    H, W, _ = img.shape
    if W >= H:
        # Landscape: split left/right
        left = img[:, :H, :]
        right = img[:, W-H:, :]
    else:
        # Portrait: split top/bottom
        left = img[:W, :, :]
        right = img[H-W:, :, :]
    return left, right


def expand_predictions_np(preds_3, targets=["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]):
    """
    Expand the 3 NN predictions (N, 3) to 5 predictions (N, 5).
    Matches reference notebook logic.
    """
    P_Clover = np.clip(preds_3[:, 0], a_min=0, a_max=None)
    P_Dead = np.clip(preds_3[:, 1], a_min=0, a_max=None)
    P_Green = np.clip(preds_3[:, 2], a_min=0, a_max=None)

    # Derive Total and GDM from constraints
    P_GDM = np.clip(P_Green + P_Clover, a_min=0, a_max=None)
    P_Total = np.clip(P_GDM + P_Dead, a_min=0, a_max=None)

    preds_5 = np.stack([P_Clover, P_Dead, P_Green, P_Total, P_GDM], axis=1)
    return preds_5


# =========================================
# Main Inference
# =========================================
def main():
    print("=" * 60)
    print("DINOv2 SIMPLE 2-STREAM INFERENCE")
    print("=" * 60)
    print(f"Device: {DEVICE}")
    print(f"Image size: {IMG_SIZE}")

    # Load test data
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    test_unique_df = test_df.drop_duplicates(subset="image_path").reset_index(drop=True)
    print(f"Test images: {len(test_unique_df)}")

    # Transforms
    transform = get_transforms()

    # Load models (5-fold ensemble)
    models = []
    for fold in range(5):
        print(f"Loading fold {fold}...")
        model = DINOv2TwoStreamRegressor(
            n_targets=3,
            model_path=str(DINOV2_DIR),
            freeze_backbone=True,
            hidden_dim=512,
            dropout=0.1
        ).to(DEVICE)

        weights_path = WEIGHTS_DIR / f"model_fold_{fold}.pth"
        state_dict = torch.load(weights_path, map_location=DEVICE)
        model.load_state_dict(state_dict)
        model.eval()
        models.append(model)
    print(f"Loaded {len(models)} models")

    # Predict
    all_preds_3 = []

    with torch.no_grad():
        for idx in tqdm(range(len(test_unique_df)), desc="Predicting"):
            img_path = test_unique_df.iloc[idx]["image_path"]
            full_path = DATA_DIR / img_path

            # Load and preprocess image
            img = cv2.imread(str(full_path))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            # Split into two squares
            x_left, x_right = split_into_two_squares(img)

            # Apply transforms
            x_left = transform(image=x_left)["image"].unsqueeze(0).to(DEVICE)
            x_right = transform(image=x_right)["image"].unsqueeze(0).to(DEVICE)

            # Ensemble prediction
            fold_preds = []
            for model in models:
                pred = model(x_left, x_right)
                fold_preds.append(pred.cpu().numpy()[0])

            # Average predictions
            avg_pred = np.mean(fold_preds, axis=0)
            all_preds_3.append(avg_pred)

    # Convert to numpy array
    all_preds_3 = np.array(all_preds_3)  # (n_images, 3)

    # Expand to 5 targets
    all_preds_5 = expand_predictions_np(all_preds_3)  # (n_images, 5)

    # Create submission DataFrame
    target_cols = ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g", "Dry_Total_g", "GDM_g"]
    preds_df = pd.DataFrame(all_preds_5, columns=target_cols)
    test_unique_df = pd.concat([test_unique_df.reset_index(drop=True), preds_df], axis=1)

    # Melt to long format
    test_pred_long_df = test_unique_df.melt(
        id_vars=["image_path"],
        value_vars=target_cols,
        var_name="target_name",
        value_name="target"
    )

    # Merge with original test_df to get sample_id
    submission_df = test_df[["sample_id", "image_path", "target_name"]].merge(
        test_pred_long_df,
        on=["image_path", "target_name"],
        how="left"
    )

    # Final submission
    final_submission = submission_df[["sample_id", "target"]].copy()

    # Sanitize
    final_submission["target"] = final_submission["target"].fillna(0)
    final_submission["target"] = final_submission["target"].replace([np.inf, -np.inf], 0)
    final_submission["target"] = final_submission["target"].clip(lower=0)

    # Save
    final_submission.to_csv("submission.csv", index=False)
    print(f"\nSaved submission with {len(final_submission)} rows")
    print(final_submission.head())

    # Stats
    print(f"\nPrediction stats:")
    print(f"  Mean target: {final_submission['target'].mean():.4f}")
    print(f"  Std target: {final_submission['target'].std():.4f}")
    print(f"  Min target: {final_submission['target'].min():.4f}")
    print(f"  Max target: {final_submission['target'].max():.4f}")


if __name__ == "__main__":
    main()
