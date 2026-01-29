"""
SAM3 Spatial Attention + Proper Height Modulation - Kaggle Inference
=====================================================================
Model trained with target-specific height modulation.

Required Kaggle datasets:
1. sam3-weights: SAM3 model weights
2. sam3-height-proper-weights: Trained model weights
3. transformers-dev-wheel: Custom transformers wheel with SAM3 support
"""

import os
import sys
import subprocess

# === KAGGLE SETUP ===
IS_KAGGLE = os.path.exists('/kaggle')

if IS_KAGGLE:
    # Install to /tmp to avoid conflicts and keep out of output
    CUSTOM_LIB = '/tmp/custom_lib'
    WHEEL_DIR = '/kaggle/input/transformers-dev-wheel'
    os.makedirs(CUSTOM_LIB, exist_ok=True)

    # Install all dependencies in order
    wheels_to_install = [
        'typing_extensions-4.15.0-py3-none-any.whl',
        'packaging-25.0-py3-none-any.whl',
        'filelock-3.20.2-py3-none-any.whl',
        'fsspec-2025.12.0-py3-none-any.whl',
        'tqdm-4.67.1-py3-none-any.whl',
        'requests-2.32.5-py3-none-any.whl',
        'safetensors-0.7.0-cp38-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl',
        'huggingface_hub-1.2.3-py3-none-any.whl',
        'transformers-5.0.0.dev0-py3-none-any.whl',
    ]

    for wheel in wheels_to_install:
        wheel_path = f'{WHEEL_DIR}/{wheel}'
        if os.path.exists(wheel_path):
            subprocess.run([sys.executable, '-m', 'pip', 'install', wheel_path, '--target', CUSTOM_LIB, '--no-deps', '-q'], check=True)
            print(f"Installed {wheel.split('-')[0]}")

    # Add custom location to the FRONT of sys.path so it takes priority
    sys.path.insert(0, CUSTOM_LIB)

    DATA_DIR = '/kaggle/input/csiro-biomass'
    SAM3_WEIGHTS = '/kaggle/input/sam3-weights'
    MODEL_WEIGHTS_DIR = '/kaggle/input/sam3-height-proper-weights'
    OUTPUT_DIR = '/kaggle/working'
else:
    DATA_DIR = '/tmp/data'
    SAM3_WEIGHTS = '/tmp/sam3_weights'
    MODEL_WEIGHTS_DIR = '/tmp/sam3_height_proper_weights'
    OUTPUT_DIR = '/tmp'

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import cv2
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
from PIL import Image

# Import transformers (must be installed)
print("Importing transformers...")
print(f"sys.path[0]: {sys.path[0]}")
try:
    from transformers import Sam3Processor, Sam3Model
    print("Successfully imported Sam3Processor and Sam3Model")
except ImportError as e:
    print(f"Failed to import: {e}")
    import transformers
    print(f"Transformers version: {transformers.__version__}")
    print(f"Transformers location: {transformers.__file__}")
    raise

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGE_SIZE = 384
print(f"Device: {DEVICE}")


# === MODEL DEFINITION ===
class SpatialAttentionModule(nn.Module):
    """Same as v12 - proven to work"""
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


class SAM3HeightModulatedModel(nn.Module):
    """
    Same architecture as training:
    - ConvNeXt backbone with SAM3 spatial attention
    - Height predictor from detached features
    - Target-specific height modulation
    """
    def __init__(self):
        super().__init__()

        # Same backbone as training
        self.backbone = timm.create_model(
            "convnext_base.fb_in22k_ft_in1k",
            pretrained=False,  # Load weights from checkpoint
            num_classes=0,
            features_only=True,
            out_indices=[3]
        )

        self.spatial_attention = SpatialAttentionModule(num_masks=4, feature_size=12)
        self.pool = nn.AdaptiveAvgPool2d(1)

        feat_dim = 1024

        # Height predictor
        self.height_predictor = nn.Sequential(
            nn.Linear(feat_dim, 256),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )

        # Base prediction head - SAME as training
        self.base_head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(feat_dim, 512),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Linear(128, 5)
        )

        # Target-specific height modulation
        self.height_scale = nn.Linear(1, 5, bias=False)

    def forward(self, images, masks):
        # Backbone features with spatial attention
        features = self.backbone(images)[0]  # (B, 1024, 12, 12)
        attention = self.spatial_attention(masks)  # (B, 1, 12, 12)
        features = features * attention
        pooled = self.pool(features).flatten(1)  # (B, 1024)

        # Predict height (at inference, always use predicted)
        with torch.no_grad():
            height_pred = self.height_predictor(pooled.detach())  # (B, 1)

        # Base output
        base_output = self.base_head(pooled)  # (B, 5)

        # Height modulation
        height_contrib = self.height_scale(height_pred)  # (B, 5)
        output = base_output + height_contrib

        return output


# === SAM3 MASK GENERATION ===
CONCEPT_PROMPTS = {
    "grass": "green grass",
    "clover": "clover plant",
    "dead": "dead brown vegetation",
    "plant": "plant vegetation"
}


def get_sam3_masks(image_np, sam3_model, sam3_processor, device):
    """Get SAM3 segmentation masks for an image."""
    pil_image = Image.fromarray(image_np)
    masks_dict = {}

    for category, prompt in CONCEPT_PROMPTS.items():
        try:
            inputs = sam3_processor(images=pil_image, text=prompt, return_tensors="pt").to(device)

            with torch.no_grad():
                outputs = sam3_model(**inputs)

            results = sam3_processor.post_process_instance_segmentation(
                outputs,
                threshold=0.3,
                mask_threshold=0.5,
                target_sizes=[(IMAGE_SIZE, IMAGE_SIZE)]
            )[0]

            if len(results["masks"]) > 0:
                combined_mask = results["masks"].any(dim=0).float().cpu().numpy()
            else:
                combined_mask = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)

            masks_dict[category] = combined_mask

        except Exception as e:
            print(f"Error with prompt '{prompt}': {e}")
            masks_dict[category] = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)

    return masks_dict


# === PREPROCESSING ===
MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])


def preprocess_image(img_path):
    """Load and preprocess image."""
    img = cv2.imread(str(img_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

    img_normalized = img.astype(np.float32) / 255.0
    img_normalized = (img_normalized - MEAN) / STD
    img_tensor = torch.tensor(np.transpose(img_normalized, (2, 0, 1)).astype(np.float32))

    return img, img_tensor


def main():
    print("="*60)
    print("SAM3 Spatial Attention + Proper Height Modulation")
    print("="*60)

    # Load SAM3
    print("\nLoading SAM3 model...")
    sam3_model = Sam3Model.from_pretrained(SAM3_WEIGHTS).to(DEVICE)
    sam3_processor = Sam3Processor.from_pretrained(SAM3_WEIGHTS)
    sam3_model.eval()
    print("SAM3 loaded!")

    # Load trained models (ensemble of 5 folds)
    print("\nLoading trained models...")
    models = []
    for fold in range(5):
        model = SAM3HeightModulatedModel()
        weight_path = Path(MODEL_WEIGHTS_DIR) / f"sam3_height_proper_fold{fold}.pth"
        if weight_path.exists():
            state_dict = torch.load(weight_path, map_location=DEVICE)
            model.load_state_dict(state_dict)
            model = model.to(DEVICE)
            model.eval()
            models.append(model)
            print(f"  Loaded fold {fold}")
        else:
            print(f"  Warning: {weight_path} not found")

    print(f"Loaded {len(models)} models for ensemble")

    # Load test data from test.csv
    print("\nLoading test data...")
    test_df = pd.read_csv(Path(DATA_DIR) / "test.csv")
    print(f"Test samples: {len(test_df)}")

    # Get unique images
    unique_images = test_df["image_path"].unique().tolist()
    print(f"Unique test images: {len(unique_images)}")

    # Target name to prediction index mapping
    target_to_idx = {
        "Dry_Green_g": 0,
        "Dry_Dead_g": 1,
        "Dry_Clover_g": 2,
        "GDM_g": 3,
        "Dry_Total_g": 4
    }

    # Generate predictions for each unique image
    print("\nGenerating predictions...")
    image_predictions = {}

    for img_rel_path in tqdm(unique_images):
        img_path = Path(DATA_DIR) / img_rel_path

        # Load and preprocess image
        img_rgb, img_tensor = preprocess_image(img_path)

        # Generate SAM3 masks
        masks = get_sam3_masks(img_rgb, sam3_model, sam3_processor, DEVICE)
        masks_stacked = np.stack([
            masks['grass'],
            masks['clover'],
            masks['dead'],
            masks['plant']
        ], axis=0).astype(np.float32)
        masks_tensor = torch.tensor(masks_stacked)

        # Ensemble prediction
        img_batch = img_tensor.unsqueeze(0).to(DEVICE)
        masks_batch = masks_tensor.unsqueeze(0).to(DEVICE)

        fold_preds = []
        with torch.no_grad():
            for model in models:
                pred = model(img_batch, masks_batch).cpu().numpy()[0]
                fold_preds.append(pred)

        # Average ensemble
        avg_pred = np.mean(fold_preds, axis=0)
        avg_pred = np.clip(avg_pred, 0, None)  # Ensure non-negative

        # Enforce constraints from ground truth:
        # Indices: Green=0, Dead=1, Clover=2, GDM=3, Total=4
        # 1. GDM = Green + Clover (100% accurate in training data)
        avg_pred[3] = avg_pred[0] + avg_pred[2]
        # 2. Total = Green + Dead + Clover (99.7% accurate)
        avg_pred[4] = avg_pred[0] + avg_pred[1] + avg_pred[2]

        image_predictions[img_rel_path] = avg_pred

        # Clear cache periodically
        if len(image_predictions) % 50 == 0:
            torch.cuda.empty_cache()

    # Create submission by iterating over test_df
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
    for name, idx in target_to_idx.items():
        vals = all_preds[:, idx]
        print(f"  {name}: mean={vals.mean():.2f}, std={vals.std():.2f}, min={vals.min():.2f}, max={vals.max():.2f}")

    print("\nDone!")
    return submission_df


if __name__ == "__main__":
    import traceback
    try:
        submission = main()
    except Exception as e:
        print(f"\n{'='*60}")
        print(f"ERROR: {e}")
        print(f"{'='*60}")
        traceback.print_exc()
        raise
