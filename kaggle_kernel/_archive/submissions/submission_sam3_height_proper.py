"""
SAM3 Spatial Attention + Proper Height Modulation - Kaggle Inference
=====================================================================
Model trained with target-specific height modulation:
- Height scales learned per-target (Green: +0.55, Dead: ~0, Clover: -0.37, GDM: +0.53, Total: +0.33)
- Height predictor uses detached features (no gradient interference)
- Same spatial attention as v12

CV: 0.6879 ± 0.0426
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
from PIL import Image


# ==================== CONFIGURATION ====================
DATA_DIR = Path("/kaggle/input/biomass-estimation-dataset")
WEIGHTS_DIR = Path("/kaggle/input/sam3-height-proper-weights")
SAM3_WEIGHTS = Path("/kaggle/input/sam3-weights")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGE_SIZE = 384

print(f"Device: {DEVICE}")
print(f"PyTorch version: {torch.__version__}")


# ==================== SAM3 SETUP ====================
print("\n=== Loading SAM3 Model ===")
from transformers import Sam3Processor, Sam3Model

sam3_model = Sam3Model.from_pretrained(str(SAM3_WEIGHTS)).to(DEVICE)
sam3_processor = Sam3Processor.from_pretrained(str(SAM3_WEIGHTS))
sam3_model.eval()
print("SAM3 loaded!")

CONCEPT_PROMPTS = {
    "grass": "green grass",
    "clover": "clover plant",
    "dead": "dead brown vegetation",
    "plant": "plant vegetation"
}


def get_sam3_masks(image_np):
    """Get SAM3 segmentation masks for vegetation concepts."""
    pil_image = Image.fromarray(image_np)
    masks_dict = {}

    for category, prompt in CONCEPT_PROMPTS.items():
        try:
            inputs = sam3_processor(images=pil_image, text=prompt, return_tensors="pt").to(DEVICE)
            with torch.no_grad():
                outputs = sam3_model(**inputs)

            results = sam3_processor.post_process_instance_segmentation(
                outputs, threshold=0.3, mask_threshold=0.5,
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


# ==================== MODEL DEFINITION ====================
class SpatialAttentionModule(nn.Module):
    """Same as v12"""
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


# ==================== PREPROCESSING ====================
MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])


def load_image_and_masks(img_path):
    """Load and preprocess image with SAM3 masks."""
    img = cv2.imread(str(img_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

    # Get SAM3 masks
    masks = get_sam3_masks(img)
    stacked = np.stack([
        masks['grass'], masks['clover'], masks['dead'], masks['plant']
    ], axis=0).astype(np.float32)

    # Normalize image
    img = img.astype(np.float32) / 255.0
    img = (img - MEAN) / STD
    img = np.transpose(img, (2, 0, 1)).astype(np.float32)

    return torch.tensor(img), torch.tensor(stacked)


# ==================== MAIN INFERENCE ====================
def main():
    print("="*60)
    print("SAM3 Spatial Attention + Proper Height Modulation")
    print("="*60)

    # Load test data
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    test_images = test_df["image_path"].unique().tolist()
    print(f"Test images: {len(test_images)}")

    # Load model weights (5-fold ensemble)
    models = []
    for fold in range(5):
        weight_path = WEIGHTS_DIR / f"sam3_height_proper_fold{fold}.pth"
        if weight_path.exists():
            model = SAM3HeightModulatedModel().to(DEVICE)
            model.load_state_dict(torch.load(weight_path, map_location=DEVICE))
            model.eval()
            models.append(model)
            print(f"Loaded fold {fold} weights")
        else:
            print(f"Warning: Missing weights for fold {fold}")

    print(f"Loaded {len(models)} models for ensemble")

    # Generate predictions
    image_predictions = {}

    for img_path in tqdm(test_images, desc="Predicting"):
        full_path = DATA_DIR / img_path
        img, masks = load_image_and_masks(full_path)
        img = img.unsqueeze(0).to(DEVICE)
        masks = masks.unsqueeze(0).to(DEVICE)

        # Ensemble prediction
        preds = []
        for model in models:
            with torch.no_grad():
                output = model(img, masks)
                output = F.relu(output).cpu().numpy()
            preds.append(output[0])

        # Average ensemble
        pred = np.mean(preds, axis=0)

        image_predictions[img_path] = {
            "Dry_Green_g": float(pred[0]),
            "Dry_Dead_g": float(pred[1]),
            "Dry_Clover_g": float(pred[2]),
            "GDM_g": float(pred[3]),
            "Dry_Total_g": float(pred[4])
        }

        # Clear cache periodically
        if len(image_predictions) % 50 == 0:
            torch.cuda.empty_cache()

    # Create submission
    print("\n=== Creating Submission ===")
    submission = []
    for _, row in test_df.iterrows():
        sample_id = row["sample_id"]
        img_path = row["image_path"]
        target_name = row["target_name"]

        pred_value = image_predictions[img_path][target_name]
        submission.append({
            "sample_id": sample_id,
            "target": pred_value
        })

    submission_df = pd.DataFrame(submission)
    submission_df.to_csv("submission.csv", index=False)
    print(f"Submission saved: {len(submission_df)} rows")
    print(submission_df.head(10))


if __name__ == "__main__":
    main()
