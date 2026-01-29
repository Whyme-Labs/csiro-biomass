"""
Swin-L with 6-channel VegIndex (RGB + ExG + VARI + GLI)
Best val_loss: 0.4734 at epoch 191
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
    MODEL_PATH = Path("/kaggle/input/swinl-vegindex-biomass/swinl_vegindex_best.pth")
else:
    DATA_DIR = Path("data")
    MODEL_PATH = Path("kaggle_kernel/swinl_vegindex_best.pth")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

IMAGE_SIZE = 384
NUM_CHANNELS = 6  # RGB (3) + ExG + VARI + GLI

# Normalization stats for 6 channels
MEAN = np.array([0.485, 0.456, 0.406, 0.5, 0.5, 0.5])
STD = np.array([0.229, 0.224, 0.225, 0.25, 0.25, 0.25])


def compute_vegetation_indices(img):
    """
    Compute vegetation indices from RGB.
    Input: img (H, W, 3) uint8 RGB
    Output: (H, W, 6) float32 [R, G, B, ExG, VARI, GLI]
    """
    img_float = img.astype(np.float32) / 255.0
    R = img_float[:, :, 0]
    G = img_float[:, :, 1]
    B = img_float[:, :, 2]
    eps = 1e-6

    # ExG (Excess Green)
    exg = 2 * G - R - B
    exg = (exg + 1) / 2  # Normalize to [0, 1]

    # VARI (Visible Atmospherically Resistant Index)
    vari = (G - R) / (G + R - B + eps)
    vari = (vari + 1) / 2

    # GLI (Green Leaf Index)
    gli = (2 * G - R - B) / (2 * G + R + B + eps)
    gli = (gli + 1) / 2

    result = np.stack([R, G, B, exg, vari, gli], axis=-1)
    return result.astype(np.float32)


# Swin-L model with 6-channel input
class SwinLVegIndexRegressor(nn.Module):
    def __init__(self, num_outputs=3, in_channels=6):
        super().__init__()

        self.backbone = timm.create_model(
            "swin_large_patch4_window12_384",
            pretrained=False,
            num_classes=0,
            in_chans=3
        )

        # Modify first conv for 6 channels
        old_proj = self.backbone.patch_embed.proj
        new_proj = nn.Conv2d(
            in_channels=in_channels,
            out_channels=old_proj.out_channels,
            kernel_size=old_proj.kernel_size,
            stride=old_proj.stride,
            padding=old_proj.padding,
        )
        self.backbone.patch_embed.proj = new_proj

        feat_dim = self.backbone.num_features  # 1536 for Swin-L

        self.head = nn.Sequential(
            nn.Linear(feat_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_outputs),
        )

    def forward(self, x):
        features = self.backbone(x)
        output = self.head(features)
        return F.softplus(output)


# Load model
model = SwinLVegIndexRegressor(in_channels=NUM_CHANNELS)
checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(DEVICE)
model.eval()
print(f"Loaded model from epoch {checkpoint['epoch']} with loss {checkpoint['loss']:.4f}")


def preprocess(img):
    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
    features = compute_vegetation_indices(img)
    features = (features - MEAN) / STD
    tensor = torch.tensor(features).permute(2, 0, 1).float()
    return tensor


def get_tta_images(img):
    """8-fold TTA: original + flips + rotations"""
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
            tensor = preprocess(tta_img)
            tensor = tensor.unsqueeze(0).to(DEVICE)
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
