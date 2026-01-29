"""
CSIRO Biomass Prediction using Custom U-Net Segmentation.
Uses a pre-trained U-Net model (trained on Grounded SAM labels) to segment
images into grass/clover/dead regions, then predicts biomass from these features.
"""

# Install required packages from local wheels (for offline mode)
import subprocess
import sys
import os

# Try to install from Kaggle dataset with pre-packaged wheels
smp_dataset = "/kaggle/input/pytorch-segmentation-models-lib"
if os.path.exists(smp_dataset):
    wheels = [f for f in os.listdir(smp_dataset) if f.endswith('.whl')]
    for wheel in wheels:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", os.path.join(smp_dataset, wheel)])
else:
    # Fallback: install from PyPI (requires internet)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "segmentation-models-pytorch==0.3.3", "timm==0.9.2"])

import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn
from pathlib import Path
from tqdm import tqdm
import segmentation_models_pytorch as smp
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler

# ===== Configuration =====
DATA_DIR = Path("/kaggle/input/csiro-biomass")
WEIGHTS_DIR = Path("/kaggle/input/csiro-biomass-segmenter-weights")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Device: {DEVICE}")

# ===== Load Segmentation Model =====
print("\n[1/5] Loading segmentation model...")

# Model configuration (must match training)
CONFIG = {
    "image_size": 256,
    "encoder": "efficientnet-b0",
    "n_classes": 3,  # grass, clover, dead
}

# Create model
model = smp.Unet(
    encoder_name=CONFIG["encoder"],
    encoder_weights=None,  # We load our own weights
    in_channels=3,
    classes=CONFIG["n_classes"],
    activation=None,
)

# Load trained weights
checkpoint = torch.load(WEIGHTS_DIR / "segmenter_best.pth", map_location=DEVICE, weights_only=True)
model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(DEVICE)
model.eval()

print(f"Loaded model with Val IoU: {checkpoint.get('val_iou', 'N/A'):.4f}")


# ===== Feature Extraction from Segmentation =====
def segment_image(image_path, model, device, image_size=256):
    """Segment an image and return the 3-channel mask."""
    # Load and preprocess
    img = cv2.imread(str(image_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    orig_h, orig_w = img.shape[:2]

    # Resize for model
    img_resized = cv2.resize(img, (image_size, image_size))

    # Normalize (ImageNet stats)
    img_norm = img_resized.astype(np.float32) / 255.0
    img_norm = (img_norm - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]

    # To tensor [C, H, W]
    img_tensor = torch.from_numpy(img_norm).permute(2, 0, 1).unsqueeze(0).float().to(device)

    # Inference
    with torch.no_grad():
        logits = model(img_tensor)
        probs = torch.sigmoid(logits)

    # Get mask [3, H, W] -> [H, W, 3]
    mask = probs[0].cpu().numpy().transpose(1, 2, 0)

    # Resize back to original size
    mask = cv2.resize(mask, (orig_w, orig_h))

    return img, mask


def extract_features(image, mask, threshold=0.5):
    """Extract features from segmented image."""
    h, w = mask.shape[:2]
    total_pixels = h * w

    # Binary masks for each class
    grass_mask = (mask[:, :, 0] > threshold).astype(np.uint8)
    clover_mask = (mask[:, :, 1] > threshold).astype(np.uint8)
    dead_mask = (mask[:, :, 2] > threshold).astype(np.uint8)

    # Area ratios
    grass_ratio = grass_mask.sum() / total_pixels
    clover_ratio = clover_mask.sum() / total_pixels
    dead_ratio = dead_mask.sum() / total_pixels

    # Total vegetation coverage
    any_veg = ((grass_mask | clover_mask | dead_mask) > 0).sum() / total_pixels

    # Convert to HSV for color features
    img_hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype(np.float32)

    features = {
        # Area ratios
        "grass_ratio": grass_ratio,
        "clover_ratio": clover_ratio,
        "dead_ratio": dead_ratio,
        "veg_ratio": any_veg,

        # Soft area (using probability sum instead of binary)
        "grass_prob_sum": mask[:, :, 0].sum() / total_pixels,
        "clover_prob_sum": mask[:, :, 1].sum() / total_pixels,
        "dead_prob_sum": mask[:, :, 2].sum() / total_pixels,

        # Ratios between classes
        "grass_to_clover": grass_ratio / (clover_ratio + 1e-6),
        "grass_to_dead": grass_ratio / (dead_ratio + 1e-6),
        "clover_to_dead": clover_ratio / (dead_ratio + 1e-6),
        "live_to_dead": (grass_ratio + clover_ratio) / (dead_ratio + 1e-6),
    }

    # Color features for each segment
    for seg_name, seg_mask in [("grass", grass_mask), ("clover", clover_mask), ("dead", dead_mask)]:
        if seg_mask.sum() > 100:  # Only if enough pixels
            seg_pixels = image[seg_mask > 0]
            seg_hsv = img_hsv[seg_mask > 0]

            # RGB mean
            features[f"{seg_name}_r_mean"] = seg_pixels[:, 0].mean() / 255.0
            features[f"{seg_name}_g_mean"] = seg_pixels[:, 1].mean() / 255.0
            features[f"{seg_name}_b_mean"] = seg_pixels[:, 2].mean() / 255.0

            # HSV mean
            features[f"{seg_name}_h_mean"] = seg_hsv[:, 0].mean() / 180.0
            features[f"{seg_name}_s_mean"] = seg_hsv[:, 1].mean() / 255.0
            features[f"{seg_name}_v_mean"] = seg_hsv[:, 2].mean() / 255.0

            # Green index (greenness)
            features[f"{seg_name}_green_idx"] = (
                2 * seg_pixels[:, 1].mean() - seg_pixels[:, 0].mean() - seg_pixels[:, 2].mean()
            ) / 255.0
        else:
            for suffix in ["r_mean", "g_mean", "b_mean", "h_mean", "s_mean", "v_mean", "green_idx"]:
                features[f"{seg_name}_{suffix}"] = 0.0

    # Global image features
    features["img_mean_h"] = img_hsv[:, :, 0].mean() / 180.0
    features["img_mean_s"] = img_hsv[:, :, 1].mean() / 255.0
    features["img_mean_v"] = img_hsv[:, :, 2].mean() / 255.0
    features["img_std_v"] = img_hsv[:, :, 2].std() / 255.0

    # Texture features (gradient magnitude)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    gradient_mag = np.sqrt(gx**2 + gy**2)
    features["img_gradient_mean"] = gradient_mag.mean() / 255.0
    features["img_gradient_std"] = gradient_mag.std() / 255.0

    return features


# ===== Load Data =====
print("\n[2/5] Loading data...")
train_df = pd.read_csv(DATA_DIR / "train.csv")
sample_submission = pd.read_csv(DATA_DIR / "sample_submission.csv")

# Get unique images and base IDs
train_df["base_id"] = train_df["sample_id"].str.split("__").str[0]
unique_train = train_df.drop_duplicates(subset=["base_id"]).reset_index(drop=True)

sample_submission["base_id"] = sample_submission["sample_id"].str.split("__").str[0]
unique_test = sample_submission.drop_duplicates(subset=["base_id"]).reset_index(drop=True)

print(f"Training images: {len(unique_train)}")
print(f"Test images: {len(unique_test)}")


# ===== Extract Features =====
print("\n[3/5] Extracting features from training images...")
train_features = []
train_labels = []

for idx, row in tqdm(unique_train.iterrows(), total=len(unique_train)):
    img_path = DATA_DIR / row["image_path"]
    base_id = row["base_id"]

    # Segment and extract features
    image, mask = segment_image(img_path, model, DEVICE, CONFIG["image_size"])
    feat = extract_features(image, mask)
    feat["base_id"] = base_id
    train_features.append(feat)

    # Get labels for this image
    img_labels = train_df[train_df["base_id"] == base_id]
    labels = {}
    for _, label_row in img_labels.iterrows():
        target_type = label_row["sample_id"].split("__")[1]
        labels[target_type] = label_row["target"]
    train_labels.append(labels)

train_feat_df = pd.DataFrame(train_features)
train_labels_df = pd.DataFrame(train_labels)

print("\n[4/5] Extracting features from test images...")
test_features = []

for idx, row in tqdm(unique_test.iterrows(), total=len(unique_test)):
    img_path = DATA_DIR / "test" / f"{row['base_id']}.jpg"

    if not img_path.exists():
        # Try alternative naming
        img_path = DATA_DIR / "test" / f"{row['base_id']}.jpeg"

    # Segment and extract features
    image, mask = segment_image(img_path, model, DEVICE, CONFIG["image_size"])
    feat = extract_features(image, mask)
    feat["base_id"] = row["base_id"]
    test_features.append(feat)

test_feat_df = pd.DataFrame(test_features)


# ===== Train Regression Model =====
print("\n[5/5] Training regression model...")

# Prepare features
feature_cols = [c for c in train_feat_df.columns if c != "base_id"]
X_train = train_feat_df[feature_cols].values
X_test = test_feat_df[feature_cols].values

# Standardize
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Target columns
target_cols = ["Dry_Green_g", "Dry_Clover_g", "Dry_Dead_g"]

# Handle missing values in labels
train_labels_df = train_labels_df.fillna(0)
y_train = train_labels_df[target_cols].values

# Train separate models for each target with ensemble
predictions = {}

for i, target in enumerate(target_cols):
    y = y_train[:, i]

    # Ensemble of GradientBoosting and RandomForest
    gb = GradientBoostingRegressor(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        min_samples_leaf=5,
        subsample=0.8,
        random_state=42
    )
    rf = RandomForestRegressor(
        n_estimators=200,
        max_depth=6,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    )

    gb.fit(X_train_scaled, y)
    rf.fit(X_train_scaled, y)

    # Average predictions
    pred_gb = gb.predict(X_test_scaled)
    pred_rf = rf.predict(X_test_scaled)
    pred = (pred_gb + pred_rf) / 2

    # Clip negative values
    pred = np.clip(pred, 0, None)
    predictions[target] = pred

    print(f"  {target}: GB={gb.score(X_train_scaled, y):.4f}, RF={rf.score(X_train_scaled, y):.4f}")


# ===== Generate Submission =====
print("\n[6/6] Generating submission...")

# Create submission DataFrame
submission_data = []

for idx, row in test_feat_df.iterrows():
    base_id = row["base_id"]

    green_g = predictions["Dry_Green_g"][idx]
    clover_g = predictions["Dry_Clover_g"][idx]
    dead_g = predictions["Dry_Dead_g"][idx]

    # Derived targets
    total_g = green_g + dead_g + clover_g
    gdm_g = green_g  # GDM = Green Dry Matter

    submission_data.extend([
        {"sample_id": f"{base_id}__Dry_Clover_g", "target": clover_g},
        {"sample_id": f"{base_id}__Dry_Dead_g", "target": dead_g},
        {"sample_id": f"{base_id}__Dry_Green_g", "target": green_g},
        {"sample_id": f"{base_id}__Dry_Total_g", "target": total_g},
        {"sample_id": f"{base_id}__GDM_g", "target": gdm_g},
    ])

submission = pd.DataFrame(submission_data)
submission = submission.set_index("sample_id").loc[sample_submission["sample_id"]].reset_index()

submission.to_csv("submission.csv", index=False)
print(f"\nSubmission saved! Shape: {submission.shape}")
print(submission.head(10))

# Statistics
print("\nPrediction Statistics:")
print(f"  Green: mean={predictions['Dry_Green_g'].mean():.2f}, std={predictions['Dry_Green_g'].std():.2f}")
print(f"  Clover: mean={predictions['Dry_Clover_g'].mean():.2f}, std={predictions['Dry_Clover_g'].std():.2f}")
print(f"  Dead: mean={predictions['Dry_Dead_g'].mean():.2f}, std={predictions['Dry_Dead_g'].std():.2f}")
