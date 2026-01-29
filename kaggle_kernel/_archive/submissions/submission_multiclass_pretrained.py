"""
Inference script for Multi-class Pretrained ConvNeXt model
==========================================================
Uses 5-fold ensemble with ConvNeXt-Base pretrained on multi-class
vegetation segmentation (grass/clover/dead/soil).

CV: 0.7042 ± 0.0771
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

# Paths
DATA_DIR = Path("/kaggle/input/csiro-biomass")
WEIGHTS_DIR = Path("/kaggle/input/multiclass-pretrained-weights")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGE_SIZE = 512  # Match training exactly
BATCH_SIZE = 1    # Safe for 16GB GPU

# =========================================
# Vegetation Indices - SAME AS TRAINING
# =========================================
def compute_veg_indices(img):
    """Compute vegetation indices - MUST match training exactly"""
    img_float = img.astype(np.float32) / 255.0
    R, G, B = img_float[:,:,0], img_float[:,:,1], img_float[:,:,2]
    eps = 1e-6
    exg = np.clip((2*G - R - B + 1) / 2, 0, 1)
    vari = np.clip(((G - R) / (G + R - B + eps) + 1) / 2, 0, 1)
    gli = np.clip(((2*G - R - B) / (2*G + R + B + eps) + 1) / 2, 0, 1)
    return np.stack([R, G, B, exg, vari, gli], axis=-1)

# Normalization - SAME AS TRAINING
MEAN = np.array([0.485, 0.456, 0.406, 0.5, 0.5, 0.5])
STD = np.array([0.229, 0.224, 0.225, 0.25, 0.25, 0.25])

# =========================================
# Model - SAME ARCHITECTURE AS TRAINING
# =========================================
class MulticlassPretrainedModel(nn.Module):
    def __init__(self, encoder_name="convnext_base.fb_in22k_ft_in1k", in_channels=6):
        super().__init__()

        # Encoder with SAME config as training
        self.encoder = timm.create_model(
            encoder_name,
            pretrained=False,  # Load from checkpoint
            features_only=True,
            out_indices=[0, 1, 2, 3],
            in_chans=in_channels
        )

        # Get feature dimension
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, IMAGE_SIZE, IMAGE_SIZE)
            features = self.encoder(dummy)
            feat_dim = features[-1].shape[1]

        # Regression head - SAME architecture as training
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(feat_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 3)  # [Green, Dead, Clover]
        )

    def forward(self, x):
        features = self.encoder(x)
        feat = self.pool(features[-1]).flatten(1)
        out = self.head(feat)
        return F.softplus(out)  # Ensure positive outputs


def load_and_preprocess_image(img_path):
    """Load and preprocess image - MUST match training exactly"""
    img = cv2.imread(str(img_path))
    if img is None:
        raise ValueError(f"Failed to load image: {img_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

    # Compute 6-channel input
    img_6ch = compute_veg_indices(img)
    img_6ch = (img_6ch - MEAN) / STD
    img_6ch = np.transpose(img_6ch, (2, 0, 1)).astype(np.float32)

    return torch.tensor(img_6ch).unsqueeze(0)


def main():
    print("=" * 60)
    print("MULTI-CLASS PRETRAINED INFERENCE")
    print("=" * 60)
    print(f"Device: {DEVICE}")
    print(f"Image size: {IMAGE_SIZE}")

    # Load test data
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    test_images = test_df["image_path"].unique().tolist()
    print(f"Test images: {len(test_images)}")

    # Load all 5 fold models
    models = []
    for fold in range(5):
        print(f"Loading fold {fold}...")
        model = MulticlassPretrainedModel().to(DEVICE)

        # Load weights
        weights_path = WEIGHTS_DIR / f"multiclass_pretrained_fold{fold}.pth"
        state_dict = torch.load(weights_path, map_location=DEVICE)
        model.load_state_dict(state_dict)
        model.eval()
        models.append(model)
    print(f"Loaded {len(models)} models")

    # Predict
    image_predictions = {}

    with torch.no_grad():
        for img_path in tqdm(test_images, desc="Predicting"):
            full_path = DATA_DIR / img_path

            # Load and preprocess
            img_tensor = load_and_preprocess_image(full_path).to(DEVICE)

            # Ensemble prediction
            preds = []
            for model in models:
                pred = model(img_tensor)
                preds.append(pred.cpu().numpy()[0])

            # Average predictions
            avg_pred = np.mean(preds, axis=0)  # [Green, Dead, Clover]

            # Calculate derived targets
            dry_green = avg_pred[0]
            dry_dead = avg_pred[1]
            dry_clover = avg_pred[2]
            dry_grass = max(0, dry_green - dry_clover)  # Grass = Green - Clover
            dry_total = dry_green + dry_dead  # Total = Green + Dead

            # GDM (Green Dry Matter) = same as dry_green
            gdm = dry_green

            # Store predictions
            image_predictions[img_path] = {
                "Dry_Total_g": float(dry_total),
                "GDM_g": float(gdm),
                "Dry_Green_g": float(dry_green),
                "Dry_Dead_g": float(dry_dead),
                "Dry_Clover_g": float(dry_clover),
                "Dry_Grass_g": float(dry_grass),
            }

    # Create submission
    print("\nCreating submission...")
    submission = []
    for _, row in test_df.iterrows():
        sample_id = row["sample_id"]
        img_path = row["image_path"]
        target_name = row["target_name"]

        pred_value = image_predictions[img_path].get(target_name, 0.0)
        submission.append({"sample_id": sample_id, "target": pred_value})

    submission_df = pd.DataFrame(submission)
    submission_df.to_csv("submission.csv", index=False)
    print(f"Saved submission with {len(submission_df)} rows")
    print(submission_df.head())

    # Stats
    print(f"\nPrediction stats:")
    print(f"  Mean target: {submission_df['target'].mean():.4f}")
    print(f"  Std target: {submission_df['target'].std():.4f}")
    print(f"  Min target: {submission_df['target'].min():.4f}")
    print(f"  Max target: {submission_df['target'].max():.4f}")


if __name__ == "__main__":
    main()
