"""
EfficientNet-B4 submission with TTA for CSIRO Biomass Prediction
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

print("Starting EfficientNet-B4 inference with TTA...")

# Config
IMAGE_SIZE = 384
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

# Paths - adjust for Kaggle
if Path("/kaggle/input").exists():
    DATA_DIR = Path("/kaggle/input/csiro-biomass")
    MODEL_PATH = Path("/kaggle/input/efficientnet-biomass/effnet_b4_best.pth")
else:
    DATA_DIR = Path("data")
    MODEL_PATH = Path("kaggle_kernel/effnet_b4_best.pth")


# Model architecture (must match training)
class EfficientNetRegressor(nn.Module):
    def __init__(self, model_name="efficientnet_b4", num_outputs=3):
        super().__init__()
        self.backbone = timm.create_model(model_name, pretrained=False, num_classes=0)
        feat_dim = self.backbone.num_features

        self.head = nn.Sequential(
            nn.Linear(feat_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_outputs),
        )

    def forward(self, x):
        features = self.backbone(x)
        output = self.head(features)
        return F.softplus(output)


# Load model
model = EfficientNetRegressor()
checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(DEVICE)
model.eval()
print(f"Loaded model from epoch {checkpoint.get('epoch', 'unknown')}, loss={checkpoint.get('loss', 'unknown'):.4f}")


def predict_with_tta(model, img_path):
    """Test-time augmentation: average predictions over flips and rotations."""
    img = cv2.imread(str(img_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

    predictions = []

    # 8 augmentations: original + flips + rotations
    augmentations = [
        lambda x: x,  # Original
        lambda x: np.fliplr(x),  # Horizontal flip
        lambda x: np.flipud(x),  # Vertical flip
        lambda x: np.rot90(x, 1),  # 90 degrees
        lambda x: np.rot90(x, 2),  # 180 degrees
        lambda x: np.rot90(x, 3),  # 270 degrees
        lambda x: np.fliplr(np.rot90(x, 1)),  # 90 + hflip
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


# Load test data
test_df = pd.read_csv(DATA_DIR / "test.csv")
print(f"Test samples: {len(test_df)}")

# Get unique images
unique_images = test_df["image_path"].unique()
print(f"Unique test images: {len(unique_images)}")

# Predict for each image with TTA
image_predictions = {}
for img_path in tqdm(unique_images, desc="Predicting with TTA"):
    full_path = DATA_DIR / img_path
    preds = predict_with_tta(model, full_path)

    green, dead, clover = preds[0], preds[1], preds[2]
    gdm = green + clover
    total = green + dead + clover

    image_predictions[img_path] = {
        "Dry_Green_g": green,
        "Dry_Dead_g": dead,
        "Dry_Clover_g": clover,
        "GDM_g": gdm,
        "Dry_Total_g": total,
    }

# Build submission
submission_rows = []
for _, row in test_df.iterrows():
    sample_id = row["sample_id"]
    target_name = row["target_name"]
    pred = image_predictions[row["image_path"]][target_name]
    submission_rows.append({
        "sample_id": sample_id,
        "target": max(0, pred),
    })

# Save submission
submission = pd.DataFrame(submission_rows)
submission.to_csv("submission.csv", index=False)
print(f"Submission saved: {len(submission)} rows")
print(submission.head())

# Stats
print(f"\nPrediction stats:")
print(f"  Min: {submission['target'].min():.2f}")
print(f"  Max: {submission['target'].max():.2f}")
print(f"  Mean: {submission['target'].mean():.2f}")
