"""
DINOv2 + Ridge Regression - Kaggle Inference
=============================================
Extracts DINOv2 embeddings and applies Ridge regression.
Optionally blends with SAM3 predictions.
"""
import os
import sys

IS_KAGGLE = os.path.exists('/kaggle')

if IS_KAGGLE:
    DATA_DIR = '/kaggle/input/csiro-biomass'
    RIDGE_MODELS_DIR = '/kaggle/input/dinov2-ridge-models'
    DINOV2_WEIGHTS = '/kaggle/input/dinov2-vitb14-weights/dinov2_vitb14_timm.pth'
    OUTPUT_DIR = '/kaggle/working'
else:
    # Local testing
    DATA_DIR = '/Users/sohweimeng/Documents/projects/biomass-ai/kaggle_kernel'
    RIDGE_MODELS_DIR = '/tmp/dinov2_ridge_models'
    DINOV2_WEIGHTS = '/tmp/dinov2_weights/dinov2_vitb14_timm.pth'
    OUTPUT_DIR = '/tmp/dinov2_output'
    os.makedirs(OUTPUT_DIR, exist_ok=True)

import torch
import timm
import numpy as np
import pandas as pd
import cv2
from pathlib import Path
from tqdm import tqdm
import pickle

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGE_SIZE = 518  # DINOv2 optimal size (14x37 patches)
TARGET_NAMES = ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g", "GDM_g", "Dry_Total_g"]

print(f"Device: {DEVICE}")

# ImageNet normalization for DINOv2
MEAN = np.array([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1)
STD = np.array([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1)


def preprocess_image(img_path):
    """Load and preprocess image for DINOv2."""
    img = cv2.imread(str(img_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))[np.newaxis, ...]  # [1, 3, H, W]
    img = (img - MEAN) / STD
    img = torch.tensor(img, dtype=torch.float32)
    return img


def main():
    print("=" * 60)
    print("DINOv2 + Ridge Regression - Inference")
    print("=" * 60)

    # Load DINOv2 model (from local timm weights, no internet required)
    print("\nLoading DINOv2...")
    model = timm.create_model('vit_base_patch14_reg4_dinov2.lvd142m', pretrained=False, num_classes=0)
    state_dict = torch.load(DINOV2_WEIGHTS, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state_dict)
    model = model.to(DEVICE)
    model.eval()
    print("DINOv2 loaded!")

    # Load Ridge models
    print("\nLoading Ridge models...")
    ridge_models = []
    for fold in range(5):
        model_path = Path(RIDGE_MODELS_DIR) / f"ridge_fold{fold}.pkl"
        if model_path.exists():
            with open(model_path, "rb") as f:
                ridge_models.append(pickle.load(f))
            print(f"  Loaded fold {fold}")
        else:
            print(f"  Warning: {model_path} not found")

    # Also load full data model as backup
    fulldata_path = Path(RIDGE_MODELS_DIR) / "ridge_fulldata.pkl"
    if fulldata_path.exists():
        with open(fulldata_path, "rb") as f:
            ridge_fulldata = pickle.load(f)
        print("  Loaded fulldata model")
    else:
        ridge_fulldata = None

    print(f"Loaded {len(ridge_models)} fold models")

    # Load test data
    print("\nLoading test data...")
    test_df = pd.read_csv(Path(DATA_DIR) / "test.csv")
    unique_images = test_df["image_path"].unique().tolist()
    print(f"Unique test images: {len(unique_images)}")

    # Target name to index mapping
    target_to_idx = {name: i for i, name in enumerate(TARGET_NAMES)}

    # Generate predictions
    print("\nGenerating predictions...")
    image_predictions = {}

    for img_rel_path in tqdm(unique_images):
        img_path = Path(DATA_DIR) / img_rel_path

        # Preprocess image
        img_tensor = preprocess_image(img_path).to(DEVICE)

        # Extract DINOv2 embedding
        with torch.no_grad():
            embedding = model(img_tensor).cpu().numpy()  # [1, 768]

        # Ensemble prediction from Ridge models
        if len(ridge_models) > 0:
            fold_preds = []
            for ridge in ridge_models:
                pred_log = ridge.predict(embedding)[0]  # [5]
                pred = np.expm1(pred_log)
                fold_preds.append(pred)

            # Average ensemble in LOG space
            log_preds = [np.log1p(np.clip(p, 0, None)) for p in fold_preds]
            avg_log = np.mean(log_preds, axis=0)
            avg_pred = np.expm1(avg_log)
        elif ridge_fulldata is not None:
            # Use fulldata model
            pred_log = ridge_fulldata.predict(embedding)[0]
            avg_pred = np.expm1(pred_log)
        else:
            raise RuntimeError("No Ridge models found!")

        # Ensure non-negative
        avg_pred = np.clip(avg_pred, 0, None)

        # Apply constraints
        avg_pred[3] = avg_pred[0] + avg_pred[2]  # GDM = Green + Clover
        avg_pred[4] = avg_pred[0] + avg_pred[1] + avg_pred[2]  # Total = Green + Dead + Clover

        image_predictions[img_rel_path] = avg_pred

        # Clear GPU cache periodically
        if DEVICE == "cuda" and len(image_predictions) % 50 == 0:
            torch.cuda.empty_cache()

    # Create submission
    print("\nCreating submission...")
    submission_rows = []

    for _, row in test_df.iterrows():
        sample_id = row["sample_id"]
        img_path = row["image_path"]
        target_name = row["target_name"]

        pred_idx = target_to_idx[target_name]
        pred_value = float(image_predictions[img_path][pred_idx])

        submission_rows.append({
            "sample_id": sample_id,
            "target": pred_value
        })

    submission_df = pd.DataFrame(submission_rows)
    submission_path = Path(OUTPUT_DIR) / "submission.csv"
    submission_df.to_csv(submission_path, index=False)
    print(f"Saved submission to {submission_path}")
    print(f"Submission shape: {submission_df.shape}")

    # Summary statistics
    print("\nPrediction statistics:")
    all_preds = np.array(list(image_predictions.values()))
    for name in TARGET_NAMES:
        idx = target_to_idx[name]
        vals = all_preds[:, idx]
        print(f"  {name}: mean={vals.mean():.2f}, std={vals.std():.2f}, min={vals.min():.2f}, max={vals.max():.2f}")

    print("\nDone!")
    return submission_df


if __name__ == "__main__":
    import traceback
    try:
        submission = main()
    except Exception as e:
        print(f"\n{'=' * 60}")
        print(f"ERROR: {e}")
        print(f"{'=' * 60}")
        traceback.print_exc()
        raise
