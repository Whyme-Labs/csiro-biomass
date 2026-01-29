"""
Dual Encoder (ConvNeXt + DINOv2) for Biomass Prediction - Full Data Training
Train loss: 0.0148 (trained on all data, no validation split)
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
WEIGHTS_PATH = Path("/kaggle/input/dual-encoder-fulldata-weights/dual_encoder_fulldata_best.pth")

# Configuration
IMAGE_SIZE = 384
DINOV2_SIZE = 518
NUM_CHANNELS = 6
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

# Normalization constants
MEAN_6CH = np.array([0.485, 0.456, 0.406, 0.5, 0.5, 0.5])
STD_6CH = np.array([0.229, 0.224, 0.225, 0.25, 0.25, 0.25])
MEAN_3CH = np.array([0.485, 0.456, 0.406])
STD_3CH = np.array([0.229, 0.224, 0.225])


def compute_vegetation_indices(img):
    img_float = img.astype(np.float32) / 255.0
    R, G, B = img_float[:, :, 0], img_float[:, :, 1], img_float[:, :, 2]
    eps = 1e-6

    exg = np.clip((2 * G - R - B + 1) / 2, 0, 1)
    vari = np.clip(((G - R) / (G + R - B + eps) + 1) / 2, 0, 1)
    gli = np.clip(((2 * G - R - B) / (2 * G + R + B + eps) + 1) / 2, 0, 1)

    return np.stack([R, G, B, exg, vari, gli], axis=-1)


class DualEncoderRegressor(nn.Module):
    def __init__(self, num_outputs=3, in_channels=6):
        super().__init__()

        self.convnext = timm.create_model(
            "convnext_base.fb_in22k_ft_in1k_384",
            pretrained=False,
            num_classes=0,
            in_chans=in_channels
        )
        convnext_dim = self.convnext.num_features

        self.dinov2 = timm.create_model(
            "vit_base_patch14_dinov2.lvd142m",
            pretrained=False,
            num_classes=0,
        )
        dinov2_dim = self.dinov2.num_features

        combined_dim = convnext_dim + dinov2_dim

        self.fusion = nn.Sequential(
            nn.Linear(combined_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.3),
        )

        self.head = nn.Sequential(
            nn.Linear(512, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_outputs),
        )

    def forward(self, x_6ch, x_3ch):
        convnext_feat = self.convnext(x_6ch)
        x_3ch_resized = F.interpolate(x_3ch, size=(DINOV2_SIZE, DINOV2_SIZE), mode='bilinear', align_corners=False)
        dinov2_feat = self.dinov2(x_3ch_resized)
        combined = torch.cat([convnext_feat, dinov2_feat], dim=1)
        fused = self.fusion(combined)
        output = self.head(fused)
        return F.softplus(output)


def preprocess(img):
    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

    # 6-channel for ConvNeXt
    img_6ch = compute_vegetation_indices(img)
    img_6ch = (img_6ch - MEAN_6CH) / STD_6CH
    img_6ch = np.transpose(img_6ch, (2, 0, 1)).astype(np.float32)

    # 3-channel for DINOv2
    img_3ch = img.astype(np.float32) / 255.0
    img_3ch = (img_3ch - MEAN_3CH) / STD_3CH
    img_3ch = np.transpose(img_3ch, (2, 0, 1)).astype(np.float32)

    return torch.tensor(img_6ch), torch.tensor(img_3ch)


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
print("Loading Dual Encoder model (full data training)...")
model = DualEncoderRegressor(num_outputs=3, in_channels=NUM_CHANNELS)
checkpoint = torch.load(WEIGHTS_PATH, map_location=DEVICE)
model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(DEVICE)
model.eval()
print(f"Loaded model with train_loss: {checkpoint.get('train_loss', 'N/A'):.4f}")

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
            tensor_6ch, tensor_3ch = preprocess(tta_img)
            tensor_6ch = tensor_6ch.unsqueeze(0).to(DEVICE)
            tensor_3ch = tensor_3ch.unsqueeze(0).to(DEVICE)
            pred = model(tensor_6ch, tensor_3ch).cpu().numpy()[0]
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
