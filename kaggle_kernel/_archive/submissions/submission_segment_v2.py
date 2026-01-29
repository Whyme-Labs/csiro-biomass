"""
CSIRO Biomass Prediction - Color-Based Segmentation
Self-contained: trains models and predicts in one run
"""

import numpy as np
import pandas as pd
import cv2
from pathlib import Path
from tqdm import tqdm
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold

print("=" * 60)
print("CSIRO Biomass - Color Segmentation Approach")
print("=" * 60)

# Paths
KAGGLE_INPUT = Path("/kaggle/input")
COMPETITION_DATA = KAGGLE_INPUT / "csiro-biomass"

TARGET_NAMES = ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g", "GDM_g", "Dry_Total_g"]
PRIMITIVE_TARGETS = ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g"]


def extract_color_features(img_path):
    """Extract color-based segmentation features from image."""
    img = cv2.imread(str(img_path))
    if img is None:
        return None

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    h, s, v = img_hsv[:,:,0], img_hsv[:,:,1], img_hsv[:,:,2]
    total_pixels = img.shape[0] * img.shape[1]

    # Green vegetation mask
    green_mask = ((h >= 35) & (h <= 85) & (s > 40) & (v > 30))
    # Dead/brown vegetation mask
    brown_mask = ((h >= 10) & (h <= 35) & (s > 20) & (v > 30))
    # Darker green (clover tends to be darker)
    dark_green_mask = ((h >= 40) & (h <= 75) & (s > 50) & (v > 40) & (v < 180))

    # Calculate ratios
    grass_ratio = green_mask.sum() / total_pixels
    dead_ratio = brown_mask.sum() / total_pixels
    clover_ratio = dark_green_mask.sum() / total_pixels

    # Color features with fallbacks
    grass_mean_g = img_rgb[green_mask, 1].mean() if green_mask.sum() > 100 else 128
    dead_mean_r = img_rgb[brown_mask, 0].mean() if brown_mask.sum() > 100 else 128
    clover_mean_g = img_rgb[dark_green_mask, 1].mean() if dark_green_mask.sum() > 100 else 128

    # Texture features
    grass_texture_std = img_gray[green_mask].std() if green_mask.sum() > 100 else 30
    clover_texture_std = img_gray[dark_green_mask].std() if dark_green_mask.sum() > 100 else 30

    # Segment counts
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
    }


# ============================================
# TRAINING
# ============================================
print("\n[1/4] Loading training data...")
train_df = pd.read_csv(COMPETITION_DATA / "train.csv")
train_df["base_id"] = train_df["sample_id"].str.split("__").str[0]

meta_cols = ["image_path", "Pre_GSHH_NDVI", "Height_Ave_cm"]
meta_df = train_df.groupby("base_id")[meta_cols].first().reset_index()
target_df = train_df.pivot(index="base_id", columns="target_name", values="target").reset_index()
train_data = meta_df.merge(target_df, on="base_id")
print(f"Training samples: {len(train_data)}")

print("\n[2/4] Extracting training features...")
train_features = []
for idx, row in tqdm(train_data.iterrows(), total=len(train_data)):
    img_path = COMPETITION_DATA / row["image_path"]
    features = extract_color_features(img_path)
    if features:
        features["base_id"] = row["base_id"]
        features["Pre_GSHH_NDVI"] = row["Pre_GSHH_NDVI"]
        features["Height_Ave_cm"] = row["Height_Ave_cm"]
        train_features.append(features)

train_features_df = pd.DataFrame(train_features)
train_data_full = train_features_df.merge(
    train_data[["base_id"] + PRIMITIVE_TARGETS], on="base_id"
)

feature_cols = [
    "grass_area_ratio", "clover_area_ratio", "dead_area_ratio",
    "grass_mean_g", "clover_mean_g", "dead_mean_r",
    "grass_texture_std", "clover_texture_std",
    "n_grass_segments", "n_clover_segments", "n_dead_segments",
    "Pre_GSHH_NDVI", "Height_Ave_cm",
]

X_train = train_data_full[feature_cols].values
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

print("\n[3/4] Training models...")
models = {}
for target in PRIMITIVE_TARGETS:
    y = train_data_full[target].values
    y_log = np.log1p(y)

    # Use GradientBoosting for all (more stable)
    model = GradientBoostingRegressor(n_estimators=100, max_depth=4, random_state=42)
    model.fit(X_train_scaled, y_log)
    models[target] = model
    print(f"  Trained {target}")

# ============================================
# INFERENCE
# ============================================
print("\n[4/4] Running inference on test set...")
test_df = pd.read_csv(COMPETITION_DATA / "test.csv")
unique_images = test_df.drop_duplicates(subset=["image_path"]).reset_index(drop=True)
print(f"Test images: {len(unique_images)}")

# Get mean metadata values from training
mean_ndvi = train_data["Pre_GSHH_NDVI"].mean()
mean_height = train_data["Height_Ave_cm"].mean()

test_features = []
for idx, row in tqdm(unique_images.iterrows(), total=len(unique_images)):
    img_path = COMPETITION_DATA / row["image_path"]
    features = extract_color_features(img_path)
    if features is None:
        features = {
            "grass_area_ratio": 0.5, "clover_area_ratio": 0.1, "dead_area_ratio": 0.2,
            "grass_mean_g": 128, "clover_mean_g": 128, "dead_mean_r": 128,
            "grass_texture_std": 30, "clover_texture_std": 30,
            "n_grass_segments": 1, "n_clover_segments": 0, "n_dead_segments": 0,
        }
    features["image_path"] = row["image_path"]
    features["Pre_GSHH_NDVI"] = mean_ndvi
    features["Height_Ave_cm"] = mean_height
    test_features.append(features)

test_features_df = pd.DataFrame(test_features)
X_test = test_features_df[feature_cols].values
X_test_scaled = scaler.transform(X_test)

# Predictions
pred_green = np.expm1(np.clip(models["Dry_Green_g"].predict(X_test_scaled), 0, 10))
pred_dead = np.expm1(np.clip(models["Dry_Dead_g"].predict(X_test_scaled), 0, 10))
pred_clover = np.expm1(np.clip(models["Dry_Clover_g"].predict(X_test_scaled), 0, 10))
pred_gdm = pred_green + pred_clover
pred_total = pred_green + pred_dead + pred_clover

# Ensure non-negative
pred_green = np.clip(pred_green, 0, None)
pred_dead = np.clip(pred_dead, 0, None)
pred_clover = np.clip(pred_clover, 0, None)
pred_gdm = np.clip(pred_gdm, 0, None)
pred_total = np.clip(pred_total, 0, None)

# Create image to prediction mapping
image_to_pred = {}
for idx, row in test_features_df.iterrows():
    image_to_pred[row["image_path"]] = {
        "Dry_Green_g": pred_green[idx],
        "Dry_Dead_g": pred_dead[idx],
        "Dry_Clover_g": pred_clover[idx],
        "GDM_g": pred_gdm[idx],
        "Dry_Total_g": pred_total[idx],
    }

# Build submission
print("\nCreating submission...")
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

print("\n" + "=" * 60)
print("DONE!")
print("=" * 60)
