"""
Submission script for ConvNeXt-L 512x512 model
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
from tqdm import tqdm

# Configuration
IMAGE_SIZE = 512
NUM_CHANNELS = 6
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Paths
DATA_DIR = Path("/kaggle/input/csiro-biomass-2024")
WEIGHTS_PATH = Path("/kaggle/input/convnextl-512-biomass-weights/convnextl_512_best.pth")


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
MEAN = np.array([0.485, 0.456, 0.406, 0.5, 0.5, 0.5])
STD = np.array([0.229, 0.224, 0.225, 0.25, 0.25, 0.25])


class ConvNeXtRegressor(nn.Module):
    """ConvNeXt-L regressor for biomass prediction at 512x512 resolution."""
    def __init__(self, num_outputs=3, in_channels=6):
        super().__init__()

        self.backbone = timm.create_model(
            "convnext_large.fb_in22k_ft_in1k_384",
            pretrained=False,
            num_classes=0,
            in_chans=in_channels
        )

        backbone_dim = self.backbone.num_features  # 1536 for ConvNeXt-L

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


def load_and_preprocess_image(img_path):
    """Load and preprocess image for inference."""
    img = cv2.imread(str(img_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

    img_6ch = compute_vegetation_indices(img)
    img_6ch = (img_6ch - MEAN) / STD
    img_6ch = np.transpose(img_6ch, (2, 0, 1)).astype(np.float32)

    return torch.tensor(img_6ch)


def apply_tta(model, img_tensor):
    """Apply test-time augmentation (8x: flips + rotations)."""
    predictions = []

    for flip_h in [False, True]:
        for flip_v in [False, True]:
            for rot in [0, 1]:  # 0 or 90 degrees
                aug = img_tensor.clone()

                if flip_h:
                    aug = torch.flip(aug, dims=[-1])
                if flip_v:
                    aug = torch.flip(aug, dims=[-2])
                if rot == 1:
                    aug = torch.rot90(aug, k=1, dims=[-2, -1])

                with torch.no_grad():
                    pred = model(aug.unsqueeze(0).to(DEVICE))
                    predictions.append(pred.cpu())

    return torch.stack(predictions).mean(dim=0).squeeze()


def main():
    print(f"Device: {DEVICE}")

    # Load model
    print("Loading ConvNeXt-L 512x512 model...")
    model = ConvNeXtRegressor(num_outputs=3, in_channels=NUM_CHANNELS).to(DEVICE)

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
        img_tensor = load_and_preprocess_image(full_path)

        # TTA prediction
        preds = apply_tta(model, img_tensor)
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
