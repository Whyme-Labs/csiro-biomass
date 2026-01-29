"""
Frozen Features Biomass Prediction
===================================
Uses frozen DINOv2-Base as feature extractor + XGBoost regressor
This approach prevents overfitting by NOT fine-tuning the backbone.
"""

import torch
import timm
import cv2
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
import pickle

# Paths
DATA_DIR = Path("/kaggle/input/csiro-biomass")
WEIGHTS_DIR = Path("/kaggle/input/frozen-features-biomass-weights")
OUTPUT_DIR = Path("/kaggle/working")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGE_SIZE = 518  # DINOv2 native size

print("=" * 60)
print("FROZEN FEATURES BIOMASS PREDICTION")
print("=" * 60)
print(f"Device: {DEVICE}")

# Load saved models
print("\nLoading saved models...")
with open(WEIGHTS_DIR / "frozen_features_models.pkl", "rb") as f:
    save_dict = pickle.load(f)

models = save_dict["models"]
scaler = save_dict["scaler"]
approach = save_dict["approach"]
print(f"Approach: {approach}")
print(f"Models loaded: {list(models.keys())}")

# Load DINOv2 as frozen feature extractor (from local weights, no internet needed)
print("\nLoading DINOv2-Base as frozen feature extractor...")
backbone = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=False, num_classes=0)
# Load weights from dataset
weights_path = WEIGHTS_DIR / "dinov2_base_weights.pth"
state_dict = torch.load(weights_path, map_location=DEVICE, weights_only=True)
backbone.load_state_dict(state_dict)
backbone = backbone.to(DEVICE)
backbone.eval()

# Freeze all parameters
for param in backbone.parameters():
    param.requires_grad = False

feat_dim = 768  # DINOv2-Base feature dimension
print(f"Feature dimension: {feat_dim}")


def process_image(img_path):
    """Process image for DINOv2 feature extraction."""
    img = cv2.imread(str(img_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
    img = img.astype(np.float32) / 255.0
    # ImageNet normalization
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = (img - mean) / std
    img = np.transpose(img, (2, 0, 1)).astype(np.float32)
    return torch.tensor(img)


def extract_features_with_tta(img_path, backbone):
    """Extract features with test-time augmentation (8x)."""
    img = cv2.imread(str(img_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

    features_list = []

    # 8 TTA augmentations: original + 3 rotations + flipped versions
    augmented_images = [
        img,  # Original
        np.rot90(img, 1),  # 90 degrees
        np.rot90(img, 2),  # 180 degrees
        np.rot90(img, 3),  # 270 degrees
        np.fliplr(img),  # Horizontal flip
        np.rot90(np.fliplr(img), 1),  # Flip + 90
        np.rot90(np.fliplr(img), 2),  # Flip + 180
        np.rot90(np.fliplr(img), 3),  # Flip + 270
    ]

    with torch.no_grad():
        for aug_img in augmented_images:
            aug_img = aug_img.copy().astype(np.float32) / 255.0
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            aug_img = (aug_img - mean) / std
            aug_img = np.transpose(aug_img, (2, 0, 1)).astype(np.float32)
            img_tensor = torch.tensor(aug_img).unsqueeze(0).to(DEVICE)
            features = backbone(img_tensor).cpu().numpy()[0]
            features_list.append(features)

    # Average features across all augmentations
    return np.mean(features_list, axis=0)


# Load test data
test_df = pd.read_csv(DATA_DIR / "test.csv")
print(f"\nLoaded {len(test_df)} test samples")

# Get unique test images
unique_images = test_df["image_path"].unique()
print(f"Unique test images: {len(unique_images)}")

# Extract features for all test images
print("\nExtracting features from test images with TTA...")
image_features = {}

with torch.no_grad():
    for img_path in tqdm(unique_images, desc="Feature extraction"):
        full_path = DATA_DIR / img_path
        features = extract_features_with_tta(full_path, backbone)
        image_features[img_path] = features

# Convert to array for prediction
X_test = np.array([image_features[img] for img in unique_images])
print(f"Test features shape: {X_test.shape}")

# Scale features (using the scaler from training)
if approach == "ridge":
    X_test_scaled = scaler.transform(X_test)
else:
    X_test_scaled = X_test  # XGBoost doesn't need scaling

# Predict for each target
target_names = ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g"]
predictions = {}

print("\nMaking predictions...")
for name in target_names:
    if approach == "ridge":
        pred = models[name].predict(X_test_scaled)
    else:
        pred = models[name].predict(X_test)
    # Clip negative predictions to 0 (biomass can't be negative)
    pred = np.clip(pred, 0, None)
    predictions[name] = dict(zip(unique_images, pred))
    print(f"  {name}: min={pred.min():.2f}, max={pred.max():.2f}, mean={pred.mean():.2f}")

# Calculate derived targets
print("\nCalculating derived targets...")
for img_path in unique_images:
    green = predictions["Dry_Green_g"][img_path]
    dead = predictions["Dry_Dead_g"][img_path]
    clover = predictions["Dry_Clover_g"][img_path]

    predictions.setdefault("GDM_g", {})[img_path] = green + clover
    predictions.setdefault("Dry_Total_g", {})[img_path] = green + dead + clover

# Create submission
print("\nCreating submission...")
submission = []

for _, row in test_df.iterrows():
    sample_id = row["sample_id"]
    img_path = row["image_path"]
    target_name = row["target_name"]

    pred_value = predictions[target_name][img_path]
    submission.append({
        "sample_id": sample_id,
        "target": pred_value
    })

submission_df = pd.DataFrame(submission)
submission_df.to_csv(OUTPUT_DIR / "submission.csv", index=False)

print(f"\nSubmission saved: {len(submission_df)} rows")
print(submission_df.head(10))

# Summary statistics
print("\n" + "=" * 60)
print("PREDICTION SUMMARY")
print("=" * 60)
for target in ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g", "GDM_g", "Dry_Total_g"]:
    values = list(predictions[target].values())
    print(f"{target}: min={min(values):.2f}, max={max(values):.2f}, mean={np.mean(values):.2f}")
