"""
ConvNeXt-L 512x512 for Biomass Prediction
Best validation loss: 0.1853
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import pandas as pd
import numpy as np
import cv2
from pathlib import Path

# Paths
DATA_DIR = Path("/kaggle/input/csiro-biomass")
WEIGHTS_PATH = Path("/kaggle/input/convnextl-512-biomass-weights/convnextl_512_best.pth")

# Configuration
IMAGE_SIZE = 512
NUM_CHANNELS = 6
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

MEAN = np.array([0.485, 0.456, 0.406, 0.5, 0.5, 0.5])
STD = np.array([0.229, 0.224, 0.225, 0.25, 0.25, 0.25])


def compute_vegetation_indices(img):
    img_float = img.astype(np.float32) / 255.0
    R, G, B = img_float[:, :, 0], img_float[:, :, 1], img_float[:, :, 2]
    eps = 1e-6

    exg = np.clip((2 * G - R - B + 1) / 2, 0, 1)
    vari = np.clip(((G - R) / (G + R - B + eps) + 1) / 2, 0, 1)
    gli = np.clip(((2 * G - R - B) / (2 * G + R + B + eps) + 1) / 2, 0, 1)

    return np.stack([R, G, B, exg, vari, gli], axis=-1)


class ConvNeXtRegressor(nn.Module):
    def __init__(self, num_outputs=3, in_channels=6):
        super().__init__()

        self.backbone = timm.create_model(
            "convnext_large.fb_in22k_ft_in1k_384",
            pretrained=False,
            num_classes=0,
            in_chans=in_channels
        )

        backbone_dim = self.backbone.num_features

        self.head = nn.Sequential(
            nn.Linear(backbone_dim, 512),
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


def preprocess(img):
    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
    img_6ch = compute_vegetation_indices(img)
    img_6ch = (img_6ch - MEAN) / STD
    img_6ch = np.transpose(img_6ch, (2, 0, 1)).astype(np.float32)
    return torch.tensor(img_6ch)


def get_tta_images(img):
    images = [img]
    images.append(np.fliplr(img).copy())
    images.append(np.flipud(img).copy())
    images.append(np.fliplr(np.flipud(img)).copy())
    images.append(np.rot90(img, 1).copy())
    images.append(np.rot90(img, 2).copy())
    images.append(np.rot90(img, 3).copy())
    images.append(np.rot90(np.fliplr(img), 1).copy())
    return images


# Load model
print("Loading ConvNeXt-L 512x512 model...")
model = ConvNeXtRegressor(num_outputs=3, in_channels=NUM_CHANNELS)
checkpoint = torch.load(WEIGHTS_PATH, map_location=DEVICE)
model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(DEVICE)
model.eval()
print(f"Loaded model with val_loss: {checkpoint.get('val_loss', 'N/A'):.4f}")

# Load test data
test_df = pd.read_csv(DATA_DIR / "test.csv")
print(f"Test samples: {len(test_df)}")

unique_images = test_df["image_path"].unique()
print(f"Unique test images: {len(unique_images)}")

# Inference with TTA
image_to_pred = {}
with torch.no_grad():
    for img_path in unique_images:
        full_path = DATA_DIR / img_path
        img = cv2.imread(str(full_path))
        if img is None:
            print(f"Warning: Could not load {full_path}")
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        tta_images = get_tta_images(img)
        tta_preds = []

        for tta_img in tta_images:
            tensor = preprocess(tta_img).unsqueeze(0).to(DEVICE)
            pred = model(tensor).cpu().numpy()[0]
            tta_preds.append(pred)

        avg_pred = np.mean(tta_preds, axis=0)
        green, dead, clover = avg_pred[0], avg_pred[1], avg_pred[2]
        gdm = green + clover
        total = green + dead + clover

        image_to_pred[img_path] = {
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
    pred = image_to_pred[row["image_path"]][target_name]
    submission_rows.append({
        "sample_id": sample_id,
        "target": pred,
    })

submission = pd.DataFrame(submission_rows)
submission.to_csv("submission.csv", index=False)
print(f"Submission saved: {len(submission)} rows")
print(submission.head())
