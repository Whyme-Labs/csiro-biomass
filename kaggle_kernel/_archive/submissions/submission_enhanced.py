"""
Enhanced Swin-L + Swin-S Multi-scale with comprehensive vegetation indices.
10-channel input: RGB (3) + 7 vegetation indices
Multi-scale: 384 (main) + 224 (aux)
Best loss: 0.1691 at epoch 199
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
    MODEL_PATH = Path("/kaggle/input/enhanced-biomass/enhanced_best.pth")
else:
    DATA_DIR = Path("data")
    MODEL_PATH = Path("kaggle_kernel/enhanced_best.pth")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

IMAGE_SIZE_MAIN = 384
IMAGE_SIZE_AUX = 224
NUM_CHANNELS = 10

# Normalization stats
MEAN = np.array([0.485, 0.456, 0.406, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
STD = np.array([0.229, 0.224, 0.225, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25])


def compute_enhanced_vegindex(img):
    """Compute comprehensive vegetation indices from RGB."""
    img_float = img.astype(np.float32) / 255.0
    R = img_float[:, :, 0]
    G = img_float[:, :, 1]
    B = img_float[:, :, 2]
    eps = 1e-6

    exg = 2 * G - R - B
    exg_norm = (exg + 2) / 4

    vari = (G - R) / (G + R - B + eps)
    vari_norm = np.clip((vari + 1) / 2, 0, 1)

    gli = (2 * G - R - B) / (2 * G + R + B + eps)
    gli_norm = np.clip((gli + 1) / 2, 0, 1)

    g_sq = G * G
    rb = R * B
    rgbvi = (g_sq - rb) / (g_sq + rb + eps)
    rgbvi_norm = np.clip((rgbvi + 1) / 2, 0, 1)

    ngrdi = (G - R) / (G + R + eps)
    ngrdi_norm = np.clip((ngrdi + 1) / 2, 0, 1)

    tgi = G - 0.39 * R - 0.61 * B
    tgi_norm = np.clip((tgi + 0.5) / 1.0, 0, 1)

    exgr = exg - 1.4 * (R - G)
    exgr_norm = np.clip((exgr + 2) / 4, 0, 1)

    result = np.stack([
        R, G, B,
        exg_norm,
        vari_norm,
        gli_norm,
        rgbvi_norm,
        ngrdi_norm,
        tgi_norm,
        exgr_norm,
    ], axis=-1)

    return result.astype(np.float32)


# Multi-scale Swin-L model
class MultiScaleSwinL(nn.Module):
    def __init__(self, num_outputs=3, in_channels=10):
        super().__init__()

        self.backbone_main = timm.create_model(
            "swin_large_patch4_window12_384",
            pretrained=False,
            num_classes=0,
            in_chans=3
        )

        old_proj = self.backbone_main.patch_embed.proj
        new_proj = nn.Conv2d(
            in_channels=in_channels,
            out_channels=old_proj.out_channels,
            kernel_size=old_proj.kernel_size,
            stride=old_proj.stride,
            padding=old_proj.padding,
        )
        self.backbone_main.patch_embed.proj = new_proj

        self.backbone_aux = timm.create_model(
            "swin_small_patch4_window7_224",
            pretrained=False,
            num_classes=0,
            in_chans=3
        )

        old_proj_aux = self.backbone_aux.patch_embed.proj
        new_proj_aux = nn.Conv2d(
            in_channels=in_channels,
            out_channels=old_proj_aux.out_channels,
            kernel_size=old_proj_aux.kernel_size,
            stride=old_proj_aux.stride,
            padding=old_proj_aux.padding,
        )
        self.backbone_aux.patch_embed.proj = new_proj_aux

        feat_dim_main = self.backbone_main.num_features
        feat_dim_aux = self.backbone_aux.num_features

        self.fusion = nn.Sequential(
            nn.Linear(feat_dim_main + feat_dim_aux, 1024),
            nn.LayerNorm(1024),
            nn.GELU(),
            nn.Dropout(0.3),
        )

        self.head = nn.Sequential(
            nn.Linear(1024, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_outputs),
        )

    def forward(self, x_main, x_aux):
        feat_main = self.backbone_main(x_main)
        feat_aux = self.backbone_aux(x_aux)
        feat_combined = torch.cat([feat_main, feat_aux], dim=1)
        feat_fused = self.fusion(feat_combined)
        output = self.head(feat_fused)
        return F.softplus(output)


# Load model
model = MultiScaleSwinL(in_channels=NUM_CHANNELS)
checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(DEVICE)
model.eval()
print(f"Loaded model from epoch {checkpoint['epoch']} with loss {checkpoint['loss']:.4f}")


def preprocess(img):
    img_main = cv2.resize(img, (IMAGE_SIZE_MAIN, IMAGE_SIZE_MAIN))
    img_aux = cv2.resize(img, (IMAGE_SIZE_AUX, IMAGE_SIZE_AUX))

    feat_main = compute_enhanced_vegindex(img_main)
    feat_aux = compute_enhanced_vegindex(img_aux)

    feat_main = (feat_main - MEAN) / STD
    feat_aux = (feat_aux - MEAN) / STD

    tensor_main = torch.tensor(feat_main).permute(2, 0, 1).float()
    tensor_aux = torch.tensor(feat_aux).permute(2, 0, 1).float()

    return tensor_main, tensor_aux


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
            tensor_main, tensor_aux = preprocess(tta_img)
            tensor_main = tensor_main.unsqueeze(0).to(DEVICE)
            tensor_aux = tensor_aux.unsqueeze(0).to(DEVICE)
            pred = model(tensor_main, tensor_aux).cpu().numpy()[0]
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
