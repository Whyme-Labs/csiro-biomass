"""
DenseNet-169 submission for CSIRO Biomass Prediction
Log-R² = 0.6246 on local validation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import pandas as pd
import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm

# Config
IMAGE_SIZE = 384
BATCH_SIZE = 16
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Device: {DEVICE}")

# Paths - adjust for Kaggle
if Path("/kaggle/input").exists():
    DATA_DIR = Path("/kaggle/input/csiro-biomass")
    MODEL_PATH = Path("/kaggle/input/densenet-biomass/densenet_best.pth")
else:
    DATA_DIR = Path("data")
    MODEL_PATH = Path("kaggle_kernel/densenet_best.pth")

# DenseNet Model - must match training architecture exactly
class DenseNetRegressor(nn.Module):
    def __init__(self, model_name="densenet169", num_outputs=3):
        super().__init__()
        self.backbone = timm.create_model(model_name, pretrained=False, num_classes=0)
        feat_dim = self.backbone.num_features

        self.head = nn.Sequential(
            nn.Linear(feat_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_outputs),
        )

    def forward(self, x):
        features = self.backbone(x)
        output = self.head(features)
        return F.softplus(output)


def load_model():
    model = DenseNetRegressor()
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(DEVICE)
    model.eval()
    print(f"Loaded model from epoch {checkpoint['epoch']} with Log-R2 = {checkpoint['r2']:.4f}")
    return model


def preprocess_image(img_path):
    img = cv2.imread(str(img_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

    # Normalize
    img = img.astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = (img - mean) / std

    img = torch.from_numpy(img).permute(2, 0, 1).float()
    return img


def predict_with_tta(model, img_path):
    """Test-time augmentation: average predictions over flips."""
    img = cv2.imread(str(img_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

    predictions = []

    # Original + 3 rotations + flips = 8 augmentations
    augmentations = [
        lambda x: x,  # Original
        lambda x: np.fliplr(x),  # Horizontal flip
        lambda x: np.flipud(x),  # Vertical flip
        lambda x: np.rot90(x, 1),  # 90 degrees
        lambda x: np.rot90(x, 2),  # 180 degrees
        lambda x: np.rot90(x, 3),  # 270 degrees
        lambda x: np.fliplr(np.rot90(x, 1)),  # 90 + flip
        lambda x: np.flipud(np.rot90(x, 1)),  # 90 + vflip
    ]

    for aug in augmentations:
        aug_img = aug(img.copy()).copy()

        # Normalize
        aug_img = aug_img.astype(np.float32) / 255.0
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        aug_img = (aug_img - mean) / std

        tensor = torch.from_numpy(aug_img).permute(2, 0, 1).float().unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            pred = model(tensor)
            predictions.append(pred.cpu().numpy())

    # Average predictions
    return np.mean(predictions, axis=0)[0]


def main():
    # Load model
    model = load_model()

    # Load test data
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    print(f"Test samples: {len(test_df)}")

    # Get unique images
    unique_images = test_df["image_path"].unique()
    print(f"Unique test images: {len(unique_images)}")

    # Predict for each image
    image_predictions = {}

    for img_path in tqdm(unique_images, desc="Predicting"):
        full_path = DATA_DIR / img_path
        preds = predict_with_tta(model, full_path)  # Use TTA
        image_predictions[img_path] = {
            "Dry_Green_g": preds[0],
            "Dry_Dead_g": preds[1],
            "Dry_Clover_g": preds[2],
        }

    # Build submission
    results = []
    for _, row in test_df.iterrows():
        img_path = row["image_path"]
        target_name = row["target_name"]
        sample_id = row["sample_id"]

        if target_name in ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g"]:
            pred = image_predictions[img_path][target_name]
        elif target_name == "GDM_g":
            pred = image_predictions[img_path]["Dry_Green_g"] + image_predictions[img_path]["Dry_Clover_g"]
        elif target_name == "Dry_Total_g":
            pred = (image_predictions[img_path]["Dry_Green_g"] +
                   image_predictions[img_path]["Dry_Dead_g"] +
                   image_predictions[img_path]["Dry_Clover_g"])
        else:
            pred = 0.0

        results.append({
            "sample_id": sample_id,
            "target": max(0, pred)  # Ensure non-negative
        })

    # Save submission
    submission_df = pd.DataFrame(results)
    submission_df.to_csv("submission.csv", index=False)
    print(f"\nSubmission saved! Shape: {submission_df.shape}")
    print(submission_df.head(10))

    # Stats
    print(f"\nPrediction stats:")
    print(f"  Min: {submission_df['target'].min():.2f}")
    print(f"  Max: {submission_df['target'].max():.2f}")
    print(f"  Mean: {submission_df['target'].mean():.2f}")


if __name__ == "__main__":
    main()
