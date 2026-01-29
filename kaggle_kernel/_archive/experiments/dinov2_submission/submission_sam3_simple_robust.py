"""
SAM3 + Simple Robust Submission
================================
Uses vegetation-index-based masks to approximate SAM3 masks at inference.
Model trained with SAM3 spatial attention + 6ch input + strong regularization.

CV: 0.7127 ± 0.0612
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
DATA_DIR = Path("/kaggle/input/csiro-biomass")
WEIGHTS_DIR = Path("/kaggle/input/sam3-simple-robust-weights")
OUTPUT_DIR = Path("/kaggle/working")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGE_SIZE = 384
BATCH_SIZE = 1  # Safe for memory

TARGET_COLS = ['Dry_Green_g', 'Dry_Dead_g', 'Dry_Clover_g']


def compute_veg_indices(img):
    """Compute vegetation indices from RGB image."""
    img_float = img.astype(np.float32) / 255.0
    R, G, B = img_float[:,:,0], img_float[:,:,1], img_float[:,:,2]
    eps = 1e-6

    exg = np.clip((2*G - R - B + 1) / 2, 0, 1)
    vari = np.clip(((G - R) / (G + R - B + eps) + 1) / 2, 0, 1)
    gli = np.clip(((2*G - R - B) / (2*G + R + B + eps) + 1) / 2, 0, 1)

    return np.stack([img_float[:,:,0], img_float[:,:,1], img_float[:,:,2],
                    exg, vari, gli], axis=-1)


def generate_veg_masks(img):
    """
    Generate approximate SAM3-like masks using vegetation indices.
    Returns 4 masks: grass, clover, dead, plant
    """
    img_float = img.astype(np.float32) / 255.0
    R, G, B = img_float[:,:,0], img_float[:,:,1], img_float[:,:,2]
    eps = 1e-6

    # Vegetation indices
    exg = 2*G - R - B
    vari = (G - R) / (G + R - B + eps)
    gli = (2*G - R - B) / (2*G + R + B + eps)

    # Generate masks based on thresholds
    # Grass: High green vegetation
    grass_mask = (exg > 0.1).astype(np.float32)

    # Clover: Similar to grass but slightly different (use GLI)
    clover_mask = ((gli > 0.1) & (exg > 0.05)).astype(np.float32)

    # Dead: Low green, brownish
    dead_mask = ((exg < 0.05) & (R > G) & (R > B * 0.8)).astype(np.float32)

    # Plant: Any vegetation
    plant_mask = ((exg > 0.0) | (gli > 0.0)).astype(np.float32)

    # Smooth masks slightly
    kernel = np.ones((3, 3), np.float32) / 9
    grass_mask = cv2.filter2D(grass_mask, -1, kernel)
    clover_mask = cv2.filter2D(clover_mask, -1, kernel)
    dead_mask = cv2.filter2D(dead_mask, -1, kernel)
    plant_mask = cv2.filter2D(plant_mask, -1, kernel)

    return np.stack([grass_mask, clover_mask, dead_mask, plant_mask], axis=0)


class SpatialAttentionModule(nn.Module):
    """Use SAM3 masks to create spatial attention."""
    def __init__(self, num_masks=4, feature_size=12):
        super().__init__()
        self.feature_size = feature_size
        self.mask_weights = nn.Parameter(torch.ones(num_masks) / num_masks)

        self.refine = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 1, 1),
            nn.Sigmoid()
        )

    def forward(self, masks):
        weights = F.softmax(self.mask_weights, dim=0)
        combined = (masks * weights.view(1, -1, 1, 1)).sum(dim=1, keepdim=True)
        combined = F.interpolate(combined, size=(self.feature_size, self.feature_size),
                                mode='bilinear', align_corners=False)
        attention = self.refine(combined)
        attention = 0.5 + 0.5 * attention
        return attention


class SAM3SimpleRobust(nn.Module):
    """
    Hybrid model combining:
    - SAM3 spatial attention (or vegetation-index approximation)
    - 6ch input (RGB + vegetation indices)
    - Strong regularization
    """
    def __init__(self, num_outputs=3, in_channels=6):
        super().__init__()

        self.backbone = timm.create_model(
            "convnext_base.fb_in22k_ft_in1k",
            pretrained=False,  # Load from saved weights
            num_classes=0,
            features_only=True,
            out_indices=[3]
        )

        # Modify first conv for 6 channels
        first_conv = None
        for name, module in self.backbone.named_modules():
            if isinstance(module, nn.Conv2d) and module.in_channels == 3:
                first_conv = (name, module)
                break

        if first_conv:
            name, old_conv = first_conv
            new_conv = nn.Conv2d(in_channels, old_conv.out_channels,
                                old_conv.kernel_size, old_conv.stride, old_conv.padding)
            parts = name.split('.')
            parent = self.backbone
            for part in parts[:-1]:
                parent = getattr(parent, part)
            setattr(parent, parts[-1], new_conv)

        self.spatial_attention = SpatialAttentionModule(num_masks=4, feature_size=12)
        self.pool = nn.AdaptiveAvgPool2d(1)

        feat_dim = 1024
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(feat_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_outputs)
        )

    def forward(self, images, masks):
        features = self.backbone(images)[0]
        attention = self.spatial_attention(masks)
        features = features * attention
        pooled = self.pool(features)
        output = self.head(pooled)
        return F.softplus(output)


def load_and_predict(model_path, test_images, test_df):
    """Load model and generate predictions."""
    model = SAM3SimpleRobust(num_outputs=3, in_channels=6).to(DEVICE)

    checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=False)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)

    model.eval()

    MEAN = np.array([0.485, 0.456, 0.406, 0.5, 0.5, 0.5])
    STD = np.array([0.229, 0.224, 0.225, 0.25, 0.25, 0.25])

    predictions = {}

    with torch.no_grad():
        for img_path in tqdm(test_images, desc="Predicting"):
            full_path = DATA_DIR / img_path
            img = cv2.imread(str(full_path))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

            # Generate vegetation-based masks
            masks = generate_veg_masks(img)
            masks = torch.tensor(masks, dtype=torch.float32).unsqueeze(0).to(DEVICE)

            # Prepare 6ch image
            img_6ch = compute_veg_indices(img)
            img_6ch = (img_6ch - MEAN) / STD
            img_6ch = np.transpose(img_6ch, (2, 0, 1)).astype(np.float32)
            img_tensor = torch.tensor(img_6ch).unsqueeze(0).to(DEVICE)

            with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                output = model(img_tensor, masks)

            preds = output.cpu().numpy()[0]

            # Store predictions (3 targets: green, dead, clover)
            green, dead, clover = preds[0], preds[1], preds[2]
            gdm = green + clover
            total = green + dead + clover

            predictions[img_path] = {
                'Dry_Green_g': float(max(0, green)),
                'Dry_Dead_g': float(max(0, dead)),
                'Dry_Clover_g': float(max(0, clover)),
                'GDM_g': float(max(0, gdm)),
                'Dry_Total_g': float(max(0, total))
            }

    del model
    gc.collect()
    torch.cuda.empty_cache()

    return predictions


def main():
    print(f"Device: {DEVICE}")
    print("=" * 60)
    print("SAM3 + Simple Robust Submission")
    print("CV: 0.7127 ± 0.0612")
    print("=" * 60)

    # Load test data
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    test_images = test_df["image_path"].unique().tolist()
    print(f"Test images: {len(test_images)}")

    # Find model files
    model_files = list(WEIGHTS_DIR.glob("sam3_simple_robust_*.pth"))
    print(f"Found {len(model_files)} model files")

    # Use final model or best folds
    final_model = WEIGHTS_DIR / "sam3_simple_robust_final.pth"
    if final_model.exists():
        model_files = [final_model]
        print(f"Using final model: {final_model.name}")
    else:
        # Use fold models
        fold_models = sorted([f for f in model_files if "fold" in f.name])[:3]
        model_files = fold_models
        print(f"Using {len(model_files)} fold models")

    # Collect predictions from all models
    all_predictions = []
    for model_path in model_files:
        print(f"\nLoading {model_path.name}...")
        preds = load_and_predict(model_path, test_images, test_df)
        all_predictions.append(preds)

    # Average predictions
    final_predictions = {}
    for img_path in test_images:
        final_predictions[img_path] = {}
        for target in ['Dry_Green_g', 'Dry_Dead_g', 'Dry_Clover_g', 'GDM_g', 'Dry_Total_g']:
            values = [p[img_path][target] for p in all_predictions]
            final_predictions[img_path][target] = np.mean(values)

    # Create submission
    submission = []
    for _, row in test_df.iterrows():
        sample_id = row["sample_id"]
        img_path = row["image_path"]
        target_name = row["target_name"]
        pred_value = final_predictions[img_path][target_name]
        submission.append({"sample_id": sample_id, "target": pred_value})

    submission_df = pd.DataFrame(submission)
    submission_df.to_csv(OUTPUT_DIR / "submission.csv", index=False)

    print(f"\nSubmission saved to {OUTPUT_DIR / 'submission.csv'}")
    print(f"Submission shape: {submission_df.shape}")
    print(submission_df.head(10))


if __name__ == "__main__":
    main()
