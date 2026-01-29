"""
Swin-B with 10-channel VegIndex V2
Training loss: 0.0514 (matching original ~0.05)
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
    MODEL_PATH = Path("/kaggle/input/swinb-10ch-v2-biomass/swinb_10ch_v2_best.pth")
else:
    DATA_DIR = Path("data")
    MODEL_PATH = Path("kaggle_kernel/swinb_10ch_v2_best.pth")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")
IMAGE_SIZE = 384
NUM_CHANNELS = 10

# Normalization stats
MEAN = np.array([0.485, 0.456, 0.406, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
STD = np.array([0.229, 0.224, 0.225, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25])


def compute_enhanced_vegindex(img):
    """Compute 10-channel features from RGB."""
    img_float = img.astype(np.float32) / 255.0
    R = img_float[:, :, 0]
    G = img_float[:, :, 1]
    B = img_float[:, :, 2]
    eps = 1e-6

    # ExG
    exg = 2 * G - R - B
    exg_norm = (exg + 2) / 4

    # VARI
    vari = (G - R) / (G + R - B + eps)
    vari_norm = np.clip((vari + 1) / 2, 0, 1)

    # GLI
    gli = (2 * G - R - B) / (2 * G + R + B + eps)
    gli_norm = np.clip((gli + 1) / 2, 0, 1)

    # RGBVI
    g_sq = G * G
    rb = R * B
    rgbvi = (g_sq - rb) / (g_sq + rb + eps)
    rgbvi_norm = np.clip((rgbvi + 1) / 2, 0, 1)

    # NGRDI
    ngrdi = (G - R) / (G + R + eps)
    ngrdi_norm = np.clip((ngrdi + 1) / 2, 0, 1)

    # TGI
    tgi = G - 0.39 * R - 0.61 * B
    tgi_norm = np.clip((tgi + 0.5) / 1.0, 0, 1)

    # ExGR
    exgr = exg - 1.4 * (R - G)
    exgr_norm = np.clip((exgr + 2) / 4, 0, 1)

    result = np.stack([
        R, G, B,
        exg_norm, vari_norm, gli_norm,
        rgbvi_norm, ngrdi_norm, tgi_norm, exgr_norm,
    ], axis=-1)

    return result.astype(np.float32)


class SwinB10ChRegressor(nn.Module):
    def __init__(self, num_outputs=3, in_channels=10):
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


def preprocess(img):
    """Preprocess image with vegetation indices"""
    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
    img_10ch = compute_enhanced_vegindex(img)
    img_10ch = (img_10ch - MEAN) / STD
    img_10ch = np.transpose(img_10ch, (2, 0, 1)).astype(np.float32)
    return torch.tensor(img_10ch)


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


# Load model
model = SwinB10ChRegressor(in_channels=NUM_CHANNELS)
checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(DEVICE)
model.eval()
print(f"Loaded model from epoch {checkpoint.get('epoch', 'N/A')} with loss {checkpoint.get('loss', 'N/A'):.4f}")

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
