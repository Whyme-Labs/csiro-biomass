"""
Swin-B with Vegetation Indices for CSIRO Biomass Prediction
6-channel input: RGB + ExG + VARI + GLI
Best loss: 0.0536 at epoch 177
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
if Path("/kaggle/input").exists():
    DATA_DIR = Path("/kaggle/input/csiro-biomass")
    MODEL_PATH = Path("/kaggle/input/vegindex-biomass/vegindex_best.pth")
else:
    DATA_DIR = Path("data")
    MODEL_PATH = Path("kaggle_kernel/vegindex_best.pth")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")
IMAGE_SIZE = 384
NUM_CHANNELS = 6

# Normalization stats for 6 channels
# RGB uses ImageNet stats, indices use mean=0.5, std=0.25
MEAN = np.array([0.485, 0.456, 0.406, 0.5, 0.5, 0.5])
STD = np.array([0.229, 0.224, 0.225, 0.25, 0.25, 0.25])


def compute_vegetation_indices(img):
    """
    Compute vegetation indices from RGB image.
    Input: img (H, W, 3) uint8 RGB image
    Output: (H, W, 6) float32 array with RGB + indices
    """
    # Convert to float [0, 1]
    img_float = img.astype(np.float32) / 255.0
    R, G, B = img_float[:, :, 0], img_float[:, :, 1], img_float[:, :, 2]

    eps = 1e-6

    # Excess Green Index: ExG = 2*G - R - B
    exg = 2 * G - R - B
    exg = (exg + 1) / 2  # Normalize to [0, 1]
    exg = np.clip(exg, 0, 1)

    # Visible Atmospherically Resistant Index: VARI = (G-R)/(G+R-B+eps)
    vari = (G - R) / (G + R - B + eps)
    vari = (vari + 1) / 2  # Normalize to [0, 1]
    vari = np.clip(vari, 0, 1)

    # Green Leaf Index: GLI = (2*G - R - B)/(2*G + R + B + eps)
    gli = (2 * G - R - B) / (2 * G + R + B + eps)
    gli = (gli + 1) / 2  # Normalize to [0, 1]
    gli = np.clip(gli, 0, 1)

    # Stack all channels
    result = np.stack([R, G, B, exg, vari, gli], axis=-1)
    return result


# Model architecture (must match training)
class VegIndexRegressor(nn.Module):
    def __init__(self, num_outputs=3, in_channels=6):
        super().__init__()

        # Create Swin-B backbone
        self.backbone = timm.create_model(
            "swin_base_patch4_window12_384",
            pretrained=False,
            num_classes=0,
            in_chans=3
        )

        # Modify first conv layer to accept 6 channels
        old_proj = self.backbone.patch_embed.proj
        new_proj = nn.Conv2d(
            in_channels=in_channels,
            out_channels=old_proj.out_channels,
            kernel_size=old_proj.kernel_size,
            stride=old_proj.stride,
            padding=old_proj.padding,
        )
        self.backbone.patch_embed.proj = new_proj

        feat_dim = self.backbone.num_features  # 1024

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
model = VegIndexRegressor(in_channels=NUM_CHANNELS)
checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(DEVICE)
model.eval()
print(f"Loaded model from epoch {checkpoint['epoch']} with loss {checkpoint['loss']:.4f}")


def preprocess(img):
    """Preprocess image with vegetation indices"""
    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
    # Compute 6-channel image
    img_6ch = compute_vegetation_indices(img)
    # Normalize
    img_6ch = (img_6ch - MEAN) / STD
    # Transpose to (C, H, W)
    img_6ch = np.transpose(img_6ch, (2, 0, 1)).astype(np.float32)
    return torch.tensor(img_6ch)


# TTA augmentations
def get_tta_images(img):
    """Generate TTA variations: original + flips + rotations"""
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
