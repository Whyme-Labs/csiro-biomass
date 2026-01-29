"""
DINOv2 Submission Kernel for CSIRO Biomass Competition
=======================================================
Uses DINOv2 patch regression with target normalization.
Only uses best performing folds (0 and 1) for inference.
"""

import os
import sys
import subprocess

IS_KAGGLE = os.path.exists('/kaggle')

if IS_KAGGLE:
    DATA_DIR = '/kaggle/input/csiro-biomass'
    MODEL_WEIGHTS_DIR = '/kaggle/input/dinov2-biomass-weights'
    OUTPUT_DIR = '/kaggle/working'
else:
    DATA_DIR = '/Users/sohweimeng/Documents/projects/biomass-ai/data'
    MODEL_WEIGHTS_DIR = '/Users/sohweimeng/Documents/projects/biomass-ai/kaggle_kernel/kaggle_datasets/dinov2-weights'
    OUTPUT_DIR = '/tmp'

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import gc

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

# Model configuration
IMAGE_SIZE = 518  # DINOv2 optimal size
BATCH_SIZE = 8 if torch.cuda.is_available() else 4
TARGET_COLS = ['Dry_Green_g', 'Dry_Dead_g', 'Dry_Clover_g', 'GDM_g', 'Dry_Total_g']

class TestDataset(Dataset):
    def __init__(self, image_paths, transform=None):
        self.image_paths = image_paths
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = Path(DATA_DIR) / self.image_paths[idx]

        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)

        return image, self.image_paths[idx]

class DINOv2PatchRegressor(nn.Module):
    """
    DINOv2 with spatial attention over patches.
    """
    def __init__(self, num_targets=5, hidden_dim=256, dropout=0.3):
        super().__init__()

        # Load DINOv2 ViT-B/14
        self.backbone = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')

        # Freeze backbone
        for param in self.backbone.parameters():
            param.requires_grad = False

        feature_dim = 768

        # Spatial attention over patches
        self.attention = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

        # MLP head
        self.head = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_targets),
        )

    def forward(self, x):
        with torch.no_grad():
            # Get intermediate layers for patch tokens
            outputs = self.backbone.forward_features(x)
            patch_tokens = outputs['x_norm_patchtokens']  # (B, N, 768)

        # Attention-weighted pooling
        attn_weights = F.softmax(self.attention(patch_tokens), dim=1)  # (B, N, 1)
        pooled = (patch_tokens * attn_weights).sum(dim=1)  # (B, 768)

        return self.head(pooled)


def load_model(checkpoint_path):
    """Load a trained model from checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)

    model = DINOv2PatchRegressor(
        num_targets=5,
        hidden_dim=256,
        dropout=0.4
    )

    model.load_state_dict(checkpoint['model_state'])
    model = model.to(DEVICE)
    model.eval()

    target_mean = checkpoint['target_mean'].to(DEVICE)
    target_std = checkpoint['target_std'].to(DEVICE)

    return model, target_mean, target_std


def main():
    print("=" * 60)
    print("DINOv2 Patch Regression Submission")
    print("=" * 60)

    # Load test data
    test_df = pd.read_csv(Path(DATA_DIR) / "test.csv")
    test_images = test_df["image_path"].unique().tolist()
    print(f"Test images: {len(test_images)}")

    # Transform
    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # Dataset and loader
    test_dataset = TestDataset(test_images, transform=transform)
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE,
        shuffle=False, num_workers=2, pin_memory=True
    )

    # Find available model files
    model_files = sorted(Path(MODEL_WEIGHTS_DIR).glob("dinov2_simple_fold*.pth"))
    print(f"Found {len(model_files)} model files")

    # Only use best folds (0 and 1)
    best_folds = [0, 1]
    model_files = [f for f in model_files if any(f"fold{fold}" in f.name for fold in best_folds)]
    print(f"Using {len(model_files)} best folds: {[f.name for f in model_files]}")

    # Collect predictions from ensemble
    all_predictions = {}

    for model_path in model_files:
        print(f"\nLoading {model_path.name}...")

        model, target_mean, target_std = load_model(model_path)

        with torch.no_grad():
            for images, img_paths in tqdm(test_loader, desc=f"Predicting"):
                images = images.to(DEVICE)

                with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                    outputs = model(images)

                # Denormalize
                outputs = outputs * target_std + target_mean
                outputs = outputs.cpu().numpy()

                # Clip negative predictions
                outputs = np.maximum(outputs, 0)

                for i, img_path in enumerate(img_paths):
                    if img_path not in all_predictions:
                        all_predictions[img_path] = []
                    all_predictions[img_path].append(outputs[i])

        # Cleanup
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\nCollected predictions for {len(all_predictions)} images")

    # Average ensemble predictions
    image_predictions = {}
    for img_path, preds_list in all_predictions.items():
        avg_pred = np.mean(preds_list, axis=0)
        image_predictions[img_path] = {
            col: float(avg_pred[i]) for i, col in enumerate(TARGET_COLS)
        }

    # Create submission
    submission = []
    for _, row in test_df.iterrows():
        sample_id = row["sample_id"]
        img_path = row["image_path"]
        target_name = row["target_name"]

        pred_value = image_predictions[img_path][target_name]
        submission.append({"sample_id": sample_id, "target": pred_value})

    submission_df = pd.DataFrame(submission)
    submission_path = Path(OUTPUT_DIR) / "submission.csv"
    submission_df.to_csv(submission_path, index=False)

    print(f"\nSubmission saved to {submission_path}")
    print(f"Submission shape: {submission_df.shape}")
    print(submission_df.head(10))

    return submission_df


if __name__ == "__main__":
    submission = main()
