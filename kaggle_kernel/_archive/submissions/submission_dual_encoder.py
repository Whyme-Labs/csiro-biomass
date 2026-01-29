"""
Submission script for Dual Encoder (ConvNeXt + DINOv2) model
Best validation loss: 0.1655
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

# Configuration
IMAGE_SIZE = 384
DINOV2_SIZE = 518  # DINOv2 native resolution
NUM_CHANNELS = 6
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Paths
DATA_DIR = Path("/kaggle/input/csiro-biomass-2024")
WEIGHTS_PATH = Path("/kaggle/input/dual-encoder-biomass-weights/dual_encoder_best.pth")


def compute_vegetation_indices(img):
    """Compute 6-channel vegetation indices from RGB image."""
    img_float = img.astype(np.float32) / 255.0
    R, G, B = img_float[:, :, 0], img_float[:, :, 1], img_float[:, :, 2]
    eps = 1e-6

    exg = np.clip((2 * G - R - B + 1) / 2, 0, 1)
    vari = np.clip(((G - R) / (G + R - B + eps) + 1) / 2, 0, 1)
    gli = np.clip(((2 * G - R - B) / (2 * G + R + B + eps) + 1) / 2, 0, 1)

    return np.stack([R, G, B, exg, vari, gli], axis=-1)


# Normalization constants
MEAN_6CH = np.array([0.485, 0.456, 0.406, 0.5, 0.5, 0.5])
STD_6CH = np.array([0.229, 0.224, 0.225, 0.25, 0.25, 0.25])
MEAN_3CH = np.array([0.485, 0.456, 0.406])
STD_3CH = np.array([0.229, 0.224, 0.225])


class DualEncoderRegressor(nn.Module):
    """Dual encoder combining ConvNeXt (texture) + DINOv2 (semantic)"""
    def __init__(self, num_outputs=3, in_channels=6):
        super().__init__()

        # ConvNeXt encoder for texture/vegetation indices
        self.convnext = timm.create_model(
            "convnext_base.fb_in22k_ft_in1k_384",
            pretrained=False,
            num_classes=0,
            in_chans=in_channels
        )
        convnext_dim = self.convnext.num_features  # 1024

        # DINOv2 encoder for semantic features
        self.dinov2 = timm.create_model(
            "vit_base_patch14_dinov2.lvd142m",
            pretrained=False,
            num_classes=0,
        )
        dinov2_dim = self.dinov2.num_features  # 768

        # Fusion and head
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
        # ConvNeXt features
        convnext_feat = self.convnext(x_6ch)

        # DINOv2 features (resize to 518x518)
        x_3ch_resized = F.interpolate(x_3ch, size=(DINOV2_SIZE, DINOV2_SIZE), mode='bilinear', align_corners=False)
        dinov2_feat = self.dinov2(x_3ch_resized)

        # Concatenate and fuse
        combined = torch.cat([convnext_feat, dinov2_feat], dim=1)
        fused = self.fusion(combined)
        output = self.head(fused)

        return F.softplus(output)


def load_and_preprocess_image(img_path):
    """Load and preprocess image for inference."""
    img = cv2.imread(str(img_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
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


def apply_tta(model, img_6ch, img_3ch):
    """Apply test-time augmentation (8x: flips + rotations)."""
    predictions = []

    for flip_h in [False, True]:
        for flip_v in [False, True]:
            for rot in [0, 1]:  # 0 or 90 degrees
                aug_6ch = img_6ch.clone()
                aug_3ch = img_3ch.clone()

                if flip_h:
                    aug_6ch = torch.flip(aug_6ch, dims=[-1])
                    aug_3ch = torch.flip(aug_3ch, dims=[-1])
                if flip_v:
                    aug_6ch = torch.flip(aug_6ch, dims=[-2])
                    aug_3ch = torch.flip(aug_3ch, dims=[-2])
                if rot == 1:
                    aug_6ch = torch.rot90(aug_6ch, k=1, dims=[-2, -1])
                    aug_3ch = torch.rot90(aug_3ch, k=1, dims=[-2, -1])

                with torch.no_grad():
                    pred = model(aug_6ch.unsqueeze(0).to(DEVICE), aug_3ch.unsqueeze(0).to(DEVICE))
                    predictions.append(pred.cpu())

    return torch.stack(predictions).mean(dim=0).squeeze()


def main():
    print(f"Device: {DEVICE}")

    # Load model
    print("Loading Dual Encoder model...")
    model = DualEncoderRegressor(num_outputs=3, in_channels=NUM_CHANNELS).to(DEVICE)

    checkpoint = torch.load(WEIGHTS_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print(f"Model loaded (val_loss: {checkpoint.get('val_loss', 'N/A'):.4f})")

    # Load test data
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    test_images = test_df["image_path"].unique()
    print(f"Processing {len(test_images)} test images...")

    # Generate predictions
    results = []
    target_names = ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g", "GDM_g", "Dry_Total_g"]

    for img_path in tqdm(test_images, desc="Predicting"):
        full_path = DATA_DIR / img_path
        img_6ch, img_3ch = load_and_preprocess_image(full_path)

        # TTA prediction
        preds = apply_tta(model, img_6ch, img_3ch)
        pred_green, pred_dead, pred_clover = preds[0].item(), preds[1].item(), preds[2].item()

        # Compute derived targets
        pred_gdm = pred_green + pred_clover
        pred_total = pred_green + pred_dead + pred_clover

        all_preds = [pred_green, pred_dead, pred_clover, pred_gdm, pred_total]

        for target_name, pred_value in zip(target_names, all_preds):
            results.append({
                "image_path": img_path,
                "target_name": target_name,
                "target": max(0, pred_value)  # Ensure non-negative
            })

    # Create submission
    submission_df = pd.DataFrame(results)
    submission_df.to_csv("submission.csv", index=False)
    print(f"Submission saved: {len(submission_df)} rows")
    print(submission_df.head(10))


if __name__ == "__main__":
    main()
