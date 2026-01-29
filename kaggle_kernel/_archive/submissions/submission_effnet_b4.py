"""
EfficientNet-B4 submission for CSIRO Biomass Prediction
Larger model (~19M params) - better accuracy expected
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import pandas as pd
import numpy as np
import cv2
from pathlib import Path
import albumentations as A

print("Starting EfficientNet-B4 inference...")

# Paths - adjust for Kaggle
if Path("/kaggle/input").exists():
    DATA_DIR = Path("/kaggle/input/csiro-biomass")
    MODEL_PATH = Path("/kaggle/input/efficientnet-biomass/effnet_b4_best.pth")
else:
    DATA_DIR = Path("data")
    MODEL_PATH = Path("kaggle_kernel/effnet_b4_best.pth")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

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

# Test transforms
IMAGE_SIZE = 384
test_transform = A.Compose([
    A.Resize(height=IMAGE_SIZE, width=IMAGE_SIZE),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Load test data
test_df = pd.read_csv(DATA_DIR / "test.csv")
print(f"Test samples: {len(test_df)}")

# Inference
target_names = ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g", "GDM_g", "Dry_Total_g"]

unique_images = test_df["image_path"].unique()
print(f"Unique test images: {len(unique_images)}")

# Create mapping from image_path to predictions
image_to_pred = {}
with torch.no_grad():
    for img_path in unique_images:
        full_path = DATA_DIR / img_path
        img = cv2.imread(str(full_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = test_transform(image=img)["image"]
        img = torch.from_numpy(img).permute(2, 0, 1).float().unsqueeze(0).to(DEVICE)

        preds = model(img).cpu().numpy()[0]

        # Derive all 5 targets
        green, dead, clover = preds[0], preds[1], preds[2]
        gdm = green + clover
        total = green + dead + clover

        image_to_pred[img_path] = {
            "Dry_Green_g": green,
            "Dry_Dead_g": dead,
            "Dry_Clover_g": clover,
            "GDM_g": gdm,
            "Dry_Total_g": total,
        }

# Build submission matching test.csv format
submission_rows = []
for _, row in test_df.iterrows():
    sample_id = row["sample_id"]
    target_name = row["target_name"]
    pred = image_to_pred[row["image_path"]][target_name]
    submission_rows.append({
        "sample_id": sample_id,
        "target": pred,
    })

# Create submission
submission = pd.DataFrame(submission_rows)
submission.to_csv("submission.csv", index=False)
print(f"Submission saved: {len(submission)} rows")
print(submission.head())
