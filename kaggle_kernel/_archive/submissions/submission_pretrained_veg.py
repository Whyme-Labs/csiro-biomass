"""
Biomass Prediction - Pretrained Vegetation Encoder
===================================================
ConvNeXt-Base encoder pretrained on VegAnn + GrassClover vegetation segmentation
then fine-tuned on biomass prediction.

Mean CV R² = 0.63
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

# =========================================
# Configuration
# =========================================
DATA_DIR = Path("/kaggle/input/csiro-biomass")
WEIGHTS_DIR = Path("/kaggle/input/pretrained-veg-weights")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGE_SIZE = 384
NUM_FOLDS = 4  # Using 4 folds (0-3) due to fold 4 upload corruption

print("=" * 60)
print("BIOMASS PREDICTION - PRETRAINED VEGETATION ENCODER")
print("=" * 60)
print(f"Device: {DEVICE}")
print(f"Image size: {IMAGE_SIZE}")

# =========================================
# Vegetation Indices - MUST MATCH TRAINING EXACTLY
# =========================================
def compute_veg_indices(img):
    """
    Compute vegetation indices for 6-channel input.
    CRITICAL: Must match training code exactly!
    """
    img_float = img.astype(np.float32) / 255.0
    R, G, B = img_float[:,:,0], img_float[:,:,1], img_float[:,:,2]
    eps = 1e-6
    exg = np.clip((2*G - R - B + 1) / 2, 0, 1)
    vari = np.clip(((G - R) / (G + R - B + eps) + 1) / 2, 0, 1)
    gli = np.clip(((2*G - R - B) / (2*G + R + B + eps) + 1) / 2, 0, 1)
    return np.stack([R, G, B, exg, vari, gli], axis=-1)

# Normalization - MUST MATCH TRAINING
MEAN = np.array([0.485, 0.456, 0.406, 0.5, 0.5, 0.5])
STD = np.array([0.229, 0.224, 0.225, 0.25, 0.25, 0.25])

def preprocess_image(img_path):
    """Load and preprocess image for inference."""
    img = cv2.imread(str(img_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

    img_6ch = compute_veg_indices(img)
    img_6ch = (img_6ch - MEAN) / STD
    img_6ch = np.transpose(img_6ch, (2, 0, 1)).astype(np.float32)

    return torch.tensor(img_6ch).unsqueeze(0)

# =========================================
# Model - MUST MATCH TRAINING EXACTLY
# =========================================
class PretrainedVegetationModel(nn.Module):
    def __init__(self, encoder_name="convnext_base.fb_in22k_ft_in1k", in_channels=6):
        super().__init__()

        # Create encoder with SAME config as training (features_only=True)
        self.encoder = timm.create_model(
            encoder_name,
            pretrained=False,  # Load from checkpoint
            features_only=True,
            out_indices=[0, 1, 2, 3],  # Same as training
            in_chans=in_channels
        )

        # Get feature dimensions from encoder stages
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, IMAGE_SIZE, IMAGE_SIZE)
            features = self.encoder(dummy)
            feat_dim = features[-1].shape[1]
        print(f"Feature dimension (last stage): {feat_dim}")

        # Global pooling + head - SAME as training
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(feat_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 3)
        )

    def forward(self, x):
        features = self.encoder(x)
        # Use last stage (deepest features)
        feat = self.pool(features[-1]).flatten(1)
        out = self.head(feat)
        return F.softplus(out)  # Ensure positive outputs

# =========================================
# Load Test Data
# =========================================
test_df = pd.read_csv(DATA_DIR / "test.csv")
test_images = test_df["image_path"].unique().tolist()
print(f"\nTest images: {len(test_images)}")

# =========================================
# Inference
# =========================================
# Target mapping: model outputs [Dry_Green, Dry_Dead, Dry_Clover]
# We need to compute Dry_Total = Dry_Green + Dry_Dead + Dry_Clover
# And GDM = Dry_Green + Dry_Clover

image_predictions = {}

for fold in range(NUM_FOLDS):
    print(f"\n--- Fold {fold} ---")

    # Load model
    model = PretrainedVegetationModel().to(DEVICE)

    weights_path = WEIGHTS_DIR / f"pretrained_veg_fold{fold}.pth"
    if weights_path.exists():
        state_dict = torch.load(weights_path, map_location=DEVICE)
        model.load_state_dict(state_dict)
        print(f"Loaded weights from {weights_path}")
    else:
        print(f"WARNING: Weights not found at {weights_path}")
        continue

    model.eval()

    # Inference
    with torch.no_grad():
        for img_path in tqdm(test_images, desc=f"Fold {fold}"):
            full_path = DATA_DIR / img_path

            try:
                x = preprocess_image(full_path).to(DEVICE)
                pred = model(x).cpu().numpy()[0]

                # pred = [Dry_Green, Dry_Dead, Dry_Clover]
                dry_green = float(pred[0])
                dry_dead = float(pred[1])
                dry_clover = float(pred[2])
                dry_total = dry_green + dry_dead + dry_clover
                gdm = dry_green + dry_clover

                if img_path not in image_predictions:
                    image_predictions[img_path] = {
                        "Dry_Green_g": [],
                        "Dry_Dead_g": [],
                        "Dry_Clover_g": [],
                        "Dry_Total_g": [],
                        "GDM_g": [],
                    }

                image_predictions[img_path]["Dry_Green_g"].append(dry_green)
                image_predictions[img_path]["Dry_Dead_g"].append(dry_dead)
                image_predictions[img_path]["Dry_Clover_g"].append(dry_clover)
                image_predictions[img_path]["Dry_Total_g"].append(dry_total)
                image_predictions[img_path]["GDM_g"].append(gdm)

            except Exception as e:
                print(f"Error processing {img_path}: {e}")
                # Use default predictions
                if img_path not in image_predictions:
                    image_predictions[img_path] = {
                        "Dry_Green_g": [],
                        "Dry_Dead_g": [],
                        "Dry_Clover_g": [],
                        "Dry_Total_g": [],
                        "GDM_g": [],
                    }
                for key in image_predictions[img_path]:
                    image_predictions[img_path][key].append(10.0)

    # Clear GPU memory
    del model
    gc.collect()
    torch.cuda.empty_cache()

# =========================================
# Ensemble predictions (mean across folds)
# =========================================
print("\n--- Ensembling predictions ---")
for img_path in image_predictions:
    for key in image_predictions[img_path]:
        values = image_predictions[img_path][key]
        if len(values) > 0:
            image_predictions[img_path][key] = np.mean(values)
        else:
            image_predictions[img_path][key] = 10.0  # Default

# =========================================
# Create Submission
# =========================================
print("\n--- Creating submission ---")
submission = []

for _, row in test_df.iterrows():
    sample_id = row["sample_id"]
    img_path = row["image_path"]
    target_name = row["target_name"]

    if img_path in image_predictions:
        pred_value = image_predictions[img_path].get(target_name, 10.0)
    else:
        pred_value = 10.0

    submission.append({
        "sample_id": sample_id,
        "target": float(pred_value)
    })

submission_df = pd.DataFrame(submission)
submission_df.to_csv("submission.csv", index=False)

print(f"\nSubmission saved: {len(submission_df)} rows")
print(submission_df.head(10))
print("\nDone!")
