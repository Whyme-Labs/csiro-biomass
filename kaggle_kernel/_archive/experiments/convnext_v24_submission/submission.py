"""
ConvNeXt V24 Submission - GAP + GeM Pooling with Seam Blending
CV: 0.7735
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import cv2
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
import gc

# Paths
COMP_DIR = Path("/kaggle/input/csiro-biomass")
WEIGHTS_DIR = Path("/kaggle/input/convnext-v24-weights")

# Config (must match training)
CONFIG = {
    "crop_size": 448,  # Inference at high-res
    "blend_width": 24,
    "model_name": "convnext_large.fb_in22k_ft_in1k",
    "hidden_dim": 512,
    "dropout": 0.1,
    "n_targets": 3,
}

MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])


class GeM(nn.Module):
    """Generalized Mean Pooling."""
    def __init__(self, p=3.0, eps=1e-6, trainable=True):
        super().__init__()
        self.eps = eps
        if trainable:
            self.p = nn.Parameter(torch.tensor(p))
        else:
            self.register_buffer('p', torch.tensor(p))

    def forward(self, x):
        x = x.clamp(min=self.eps)
        return x.pow(self.p).mean(dim=(2, 3)).pow(1.0 / self.p)


class ConvNeXtV24(nn.Module):
    """ConvNeXt V24 with GAP + GeM pooling."""
    def __init__(self, model_name, n_targets=3, hidden_dim=512, dropout=0.1,
                 gem_p=3.0, gem_trainable=True):
        super().__init__()

        self.backbone = timm.create_model(
            model_name,
            pretrained=False,  # Load weights from checkpoint
            num_classes=0,
            global_pool="",
        )
        self.embed_dim = self.backbone.num_features

        self.gem = GeM(p=gem_p, trainable=gem_trainable)

        # MLP head - takes GAP + GeM (2 × embed_dim)
        self.head = nn.Sequential(
            nn.LayerNorm(self.embed_dim * 2),
            nn.Linear(self.embed_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, n_targets)
        )

    def forward(self, panorama):
        feat = self.backbone(panorama)
        gap = feat.mean(dim=(2, 3))
        gem = self.gem(F.relu(feat))
        emb = torch.cat([gap, gem], dim=1)
        raw = self.head(emb)
        pred_log = F.softplus(raw)
        return pred_log


def blend_seams(panorama, blend_width):
    """Blend seams in panorama using linear ramp."""
    H, W, C = panorama.shape
    crop_w = W // 3

    seam1_center = crop_w
    seam2_center = 2 * crop_w

    result = panorama.copy().astype(np.float32)

    for seam_center in [seam1_center, seam2_center]:
        x_start = max(0, seam_center - blend_width)
        x_end = min(W, seam_center + blend_width)

        for x in range(x_start, x_end):
            alpha = (x - x_start) / (x_end - x_start)
            left_col = max(0, x_start - 1)
            right_col = min(W - 1, x_end)
            result[:, x, :] = (1 - alpha) * panorama[:, left_col, :] + alpha * panorama[:, right_col, :]

    return result.astype(np.uint8)


def build_panorama(img, crop_size, blend_width):
    """Build panorama from image with seam blending."""
    H, W = img.shape[:2]
    crop = min(H, W)

    # Vertical center
    y0 = max((H - crop) // 2, 0)
    y1 = min(y0 + crop, H)

    # Horizontal positions (centered)
    if W >= 3 * crop:
        extra = W - 3 * crop
        s = extra // 2
        left_start = s
        center_start = s + crop
        right_start = s + 2 * crop
    else:
        left_start = 0
        center_start = max((W - crop) // 2, 0)
        right_start = max(W - crop, 0)

    # Extract and resize crops
    left_crop = cv2.resize(img[y0:y1, left_start:left_start + crop, :], (crop_size, crop_size))
    center_crop = cv2.resize(img[y0:y1, center_start:center_start + crop, :], (crop_size, crop_size))
    right_crop = cv2.resize(img[y0:y1, right_start:right_start + crop, :], (crop_size, crop_size))

    # Stitch panorama
    panorama = np.concatenate([left_crop, center_crop, right_crop], axis=1)

    # Apply seam blending
    if blend_width > 0:
        panorama = blend_seams(panorama, blend_width)

    return panorama


def preprocess_panorama(panorama):
    """Normalize and convert to tensor."""
    panorama = panorama.astype(np.float32) / 255.0
    panorama = (panorama - MEAN) / STD
    panorama = torch.from_numpy(panorama).permute(2, 0, 1).float()
    return panorama


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load test data
    test_df = pd.read_csv(COMP_DIR / "test.csv")
    test_images = test_df["image_path"].unique().tolist()
    print(f"Test images: {len(test_images)}")

    # Load model
    print("Loading ConvNeXt V24 model...")
    model = ConvNeXtV24(
        CONFIG["model_name"],
        n_targets=CONFIG["n_targets"],
        hidden_dim=CONFIG["hidden_dim"],
        dropout=CONFIG["dropout"],
    ).to(device)

    # Load weights
    weights_path = WEIGHTS_DIR / "convnext_large_v24_fold0.pth"
    print(f"Loading weights from {weights_path}")
    state_dict = torch.load(weights_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    print(f"Model loaded. GeM p = {model.gem.p.item():.3f}")

    # Inference
    image_predictions = {}

    with torch.no_grad():
        for img_path in tqdm(test_images, desc="Inference"):
            full_path = COMP_DIR / img_path
            img = cv2.cvtColor(cv2.imread(str(full_path)), cv2.COLOR_BGR2RGB)

            # Build panorama
            panorama = build_panorama(img, CONFIG["crop_size"], CONFIG["blend_width"])

            # Preprocess
            panorama_tensor = preprocess_panorama(panorama).unsqueeze(0).to(device)

            # Forward pass
            with torch.cuda.amp.autocast():
                pred_log = model(panorama_tensor)

            # Convert from log space to linear
            pred = torch.expm1(pred_log).clamp_min(0).cpu().numpy()[0]

            # Store predictions
            pred_clover, pred_dead, pred_green = pred[0], pred[1], pred[2]
            pred_total = pred_clover + pred_dead + pred_green
            pred_gdm = pred_clover + pred_green

            image_predictions[img_path] = {
                "Dry_Clover_g": float(pred_clover),
                "Dry_Dead_g": float(pred_dead),
                "Dry_Green_g": float(pred_green),
                "Dry_Total_g": float(pred_total),
                "GDM_g": float(pred_gdm),
            }

    # Create submission
    print("Creating submission...")
    submission = []
    for _, row in test_df.iterrows():
        sample_id = row["sample_id"]
        img_path = row["image_path"]
        target_name = row["target_name"]
        pred_value = image_predictions[img_path][target_name]
        submission.append({"sample_id": sample_id, "target": pred_value})

    submission_df = pd.DataFrame(submission)
    submission_df.to_csv("submission.csv", index=False)
    print(f"Submission saved: {len(submission_df)} rows")
    print(submission_df.head(10))

    # Cleanup
    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
