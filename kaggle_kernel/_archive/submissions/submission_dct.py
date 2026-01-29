"""
Swin-B with DCT (Frequency Domain) features for CSIRO Biomass Prediction
6-channel input: RGB + Low/Mid/High frequency bands
Best loss: 0.0571 at epoch 193
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import pandas as pd
import numpy as np
import cv2
from pathlib import Path
from scipy.fftpack import dct, idct

# Paths
if Path("/kaggle/input").exists():
    DATA_DIR = Path("/kaggle/input/csiro-biomass")
    MODEL_PATH = Path("/kaggle/input/dct-biomass/dct_best.pth")
else:
    DATA_DIR = Path("data")
    MODEL_PATH = Path("kaggle_kernel/dct_best.pth")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")
IMAGE_SIZE = 384
NUM_CHANNELS = 6

# Normalization stats for 6 channels
MEAN = np.array([0.485, 0.456, 0.406, 0.5, 0.5, 0.5])
STD = np.array([0.229, 0.224, 0.225, 0.25, 0.25, 0.25])


def compute_dct_features(img, size=384):
    """
    Compute DCT-based frequency features from RGB image.
    Input: img (H, W, 3) uint8 RGB image
    Output: (H, W, 6) float32 array with RGB + frequency bands
    """
    # Convert to float [0, 1]
    img_float = img.astype(np.float32) / 255.0

    # Convert to grayscale for frequency analysis
    gray = 0.299 * img_float[:, :, 0] + 0.587 * img_float[:, :, 1] + 0.114 * img_float[:, :, 2]

    # Compute 2D DCT
    dct_coeffs = dct(dct(gray.T, norm='ortho').T, norm='ortho')

    # Create frequency masks
    h, w = dct_coeffs.shape
    y_coords, x_coords = np.ogrid[:h, :w]
    dist = np.sqrt((y_coords / h) ** 2 + (x_coords / w) ** 2)

    low_mask = dist < 0.1
    mid_mask = (dist >= 0.1) & (dist < 0.4)
    high_mask = dist >= 0.4

    def extract_band(mask):
        band = np.zeros_like(dct_coeffs)
        band[mask] = dct_coeffs[mask]
        spatial = idct(idct(band.T, norm='ortho').T, norm='ortho')
        spatial = (spatial - spatial.min()) / (spatial.max() - spatial.min() + 1e-8)
        return spatial

    low_freq = extract_band(low_mask)
    mid_freq = extract_band(mid_mask)
    high_freq = extract_band(high_mask)

    result = np.stack([
        img_float[:, :, 0],
        img_float[:, :, 1],
        img_float[:, :, 2],
        low_freq,
        mid_freq,
        high_freq,
    ], axis=-1)

    return result.astype(np.float32)


# Model architecture
class DCTRegressor(nn.Module):
    def __init__(self, num_outputs=3, in_channels=6):
        super().__init__()

        self.backbone = timm.create_model(
            "swin_base_patch4_window12_384",
            pretrained=False,
            num_classes=0,
            in_chans=3
        )

        old_proj = self.backbone.patch_embed.proj
        new_proj = nn.Conv2d(
            in_channels=in_channels,
            out_channels=old_proj.out_channels,
            kernel_size=old_proj.kernel_size,
            stride=old_proj.stride,
            padding=old_proj.padding,
        )
        self.backbone.patch_embed.proj = new_proj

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
model = DCTRegressor(in_channels=NUM_CHANNELS)
checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(DEVICE)
model.eval()
print(f"Loaded model from epoch {checkpoint['epoch']} with loss {checkpoint['loss']:.4f}")


def preprocess(img):
    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
    img_6ch = compute_dct_features(img, IMAGE_SIZE)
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


# Load test data
test_df = pd.read_csv(DATA_DIR / "test.csv")
print(f"Test samples: {len(test_df)}")

target_names = ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g", "GDM_g", "Dry_Total_g"]
unique_images = test_df["image_path"].unique()
print(f"Unique test images: {len(unique_images)}")

# Inference with TTA
image_to_pred = {}
with torch.no_grad():
    for img_path in unique_images:
        full_path = DATA_DIR / img_path
        img = cv2.imread(str(full_path))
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
