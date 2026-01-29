"""
CSIRO Biomass Prediction - Segmentation-Based Approach
Uses color-based segmentation + trained regression models
"""

import numpy as np
import pandas as pd
import cv2
import joblib
from pathlib import Path
from tqdm import tqdm

print("Starting segmentation-based inference...")

# Paths
KAGGLE_INPUT = Path("/kaggle/input")
COMPETITION_DATA = KAGGLE_INPUT / "csiro-biomass"
MODEL_WEIGHTS = KAGGLE_INPUT / "csiro-biomass-segment-models"

TARGET_NAMES = ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g", "GDM_g", "Dry_Total_g"]

# Load trained models
print("Loading trained models...")
scaler = joblib.load(MODEL_WEIGHTS / "segment_scaler.pkl")
models = {
    "Dry_Green_g": joblib.load(MODEL_WEIGHTS / "segment_model_Dry_Green_g.pkl"),
    "Dry_Dead_g": joblib.load(MODEL_WEIGHTS / "segment_model_Dry_Dead_g.pkl"),
    "Dry_Clover_g": joblib.load(MODEL_WEIGHTS / "segment_model_Dry_Clover_g.pkl"),
}
print("Models loaded!")


def extract_color_features(img_path):
    """Extract color-based segmentation features from image."""
    img = cv2.imread(str(img_path))
    if img is None:
        raise ValueError(f"Failed to load image: {img_path}")

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    h, s, v = img_hsv[:,:,0], img_hsv[:,:,1], img_hsv[:,:,2]
    total_pixels = img.shape[0] * img.shape[1]

    # Green vegetation mask (grass + clover)
    green_mask = ((h >= 35) & (h <= 85) & (s > 40) & (v > 30))

    # Dead/brown vegetation mask
    brown_mask = ((h >= 10) & (h <= 35) & (s > 20) & (v > 30))

    # Clover detection (broader leaves = larger connected components with specific green)
    # Clover tends to be darker green with more uniform texture
    dark_green_mask = ((h >= 40) & (h <= 75) & (s > 50) & (v > 40) & (v < 180))

    # Calculate ratios
    grass_ratio = green_mask.sum() / total_pixels
    dead_ratio = brown_mask.sum() / total_pixels
    clover_ratio = dark_green_mask.sum() / total_pixels

    # Color features
    grass_mean_g = img_rgb[green_mask, 1].mean() if green_mask.sum() > 100 else 128
    dead_mean_r = img_rgb[brown_mask, 0].mean() if brown_mask.sum() > 100 else 128
    clover_mean_g = img_rgb[dark_green_mask, 1].mean() if dark_green_mask.sum() > 100 else 128

    # Texture features (std deviation in masked regions)
    grass_texture_std = img_gray[green_mask].std() if green_mask.sum() > 100 else 30
    clover_texture_std = img_gray[dark_green_mask].std() if dark_green_mask.sum() > 100 else 30

    # Segment counts (approximation using connected components)
    n_grass = 1 if grass_ratio > 0.1 else 0
    n_clover = 1 if clover_ratio > 0.05 else 0
    n_dead = 1 if dead_ratio > 0.1 else 0

    return {
        "grass_area_ratio": grass_ratio,
        "clover_area_ratio": clover_ratio,
        "dead_area_ratio": dead_ratio,
        "grass_mean_g": grass_mean_g,
        "clover_mean_g": clover_mean_g,
        "dead_mean_r": dead_mean_r,
        "grass_texture_std": grass_texture_std,
        "clover_texture_std": clover_texture_std,
        "n_grass_segments": n_grass,
        "n_clover_segments": n_clover,
        "n_dead_segments": n_dead,
        "Pre_GSHH_NDVI": 0.657,  # Training mean (not in test)
        "Height_Ave_cm": 7.6,    # Training mean (not in test)
    }


# Load test data
print("Loading test data...")
test_df = pd.read_csv(COMPETITION_DATA / "test.csv")
unique_images = test_df.drop_duplicates(subset=["image_path"]).reset_index(drop=True)
print(f"Test images: {len(unique_images)}")

# Extract features for all test images
print("Extracting features...")
all_features = []

for idx, row in tqdm(unique_images.iterrows(), total=len(unique_images)):
    img_path = COMPETITION_DATA / row["image_path"]
    features = extract_color_features(img_path)
    features["image_path"] = row["image_path"]
    all_features.append(features)

features_df = pd.DataFrame(all_features)

# Feature columns (must match training order)
feature_cols = [
    "grass_area_ratio", "clover_area_ratio", "dead_area_ratio",
    "grass_mean_g", "clover_mean_g", "dead_mean_r",
    "grass_texture_std", "clover_texture_std",
    "n_grass_segments", "n_clover_segments", "n_dead_segments",
    "Pre_GSHH_NDVI", "Height_Ave_cm",
]

X = features_df[feature_cols].values
X_scaled = scaler.transform(X)

# Make predictions
print("Making predictions...")
pred_green = np.expm1(models["Dry_Green_g"].predict(X_scaled))
pred_dead = np.expm1(models["Dry_Dead_g"].predict(X_scaled))
pred_clover = np.expm1(models["Dry_Clover_g"].predict(X_scaled))
pred_gdm = pred_green + pred_clover
pred_total = pred_green + pred_dead + pred_clover

# Clip negative predictions
pred_green = np.clip(pred_green, 0, None)
pred_dead = np.clip(pred_dead, 0, None)
pred_clover = np.clip(pred_clover, 0, None)
pred_gdm = np.clip(pred_gdm, 0, None)
pred_total = np.clip(pred_total, 0, None)

# Create image to prediction mapping
image_to_pred = {}
for idx, row in features_df.iterrows():
    image_to_pred[row["image_path"]] = {
        "Dry_Green_g": pred_green[idx],
        "Dry_Dead_g": pred_dead[idx],
        "Dry_Clover_g": pred_clover[idx],
        "GDM_g": pred_gdm[idx],
        "Dry_Total_g": pred_total[idx],
    }

# Build submission
print("Creating submission...")
submission_rows = []
for _, row in test_df.iterrows():
    pred = image_to_pred[row["image_path"]]
    submission_rows.append({
        "sample_id": row["sample_id"],
        "target": pred[row["target_name"]],
    })

submission = pd.DataFrame(submission_rows)
submission.to_csv("submission.csv", index=False)

print(f"\nSubmission saved: {len(submission)} rows")
print("\nPrediction statistics:")
for name in TARGET_NAMES:
    vals = [image_to_pred[ip][name] for ip in image_to_pred]
    print(f"  {name}: mean={np.mean(vals):.2f}, std={np.std(vals):.2f}")

print("\nDone!")
