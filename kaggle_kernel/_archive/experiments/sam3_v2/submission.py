"""
SAM3 v2 Kaggle Submission Script
================================
CV: 0.7225, Expected LB: ~0.60+
"""
# Install custom transformers with SAM3 support FIRST
import subprocess
import sys
import glob

wheel_dir = "/kaggle/input/transformers-dev-wheel"
wheel_files = glob.glob(f"{wheel_dir}/*.whl")
print(f"Found wheel files: {wheel_files}")

# Install dependencies first, then transformers
# Order matters: huggingface_hub (new version) -> other deps -> transformers
install_order = [
    "huggingface_hub-1.",  # Newer version required by transformers 5.0
    "tokenizers",
    "safetensors",
    "transformers-5.",  # The actual SAM3 transformers
]

for pattern in install_order:
    matching = [w for w in wheel_files if pattern in w]
    if matching:
        wheel_path = matching[0]
        print(f"Installing {wheel_path}")
        subprocess.check_call([sys.executable, "-m", "pip", "install", wheel_path, "-q", "--no-deps"])

import os
import gc
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import cv2
import pandas as pd
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm

# === Configuration ===
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGE_SIZE = 384
N_FOLDS = 5

# === Paths ===
DATA_DIR = Path("/kaggle/input/csiro-biomass")
WEIGHTS_DIR = Path("/kaggle/input/sam3-v2-weights")
SAM3_WEIGHTS = Path("/kaggle/input/sam3-weights")

# === Model Definition (must match training exactly) ===
class MaskConditionedPooling(nn.Module):
    def __init__(self, num_masks=4):
        super().__init__()
        self.num_masks = num_masks

    def forward(self, features, masks):
        B, C, H, W = features.shape
        masks_resized = F.interpolate(masks, size=(H, W), mode='bilinear', align_corners=False)

        feat_global = features.mean(dim=[2, 3])

        mask_feats = []
        mask_areas = []
        for k in range(self.num_masks):
            mask_k = masks_resized[:, k:k+1, :, :]
            masked = features * mask_k
            mask_sum = mask_k.sum(dim=[2, 3]) + 1e-8
            feat_k = masked.sum(dim=[2, 3]) / mask_sum
            mask_feats.append(feat_k)
            area_k = mask_k.mean(dim=[2, 3])
            mask_areas.append(area_k)

        all_feats = [feat_global] + mask_feats + mask_areas
        return torch.cat(all_feats, dim=1)


class HierarchicalSigmoidHead(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, 3)
        )

    def forward(self, x):
        raw = self.fc(x)
        t_raw, r_raw, c_raw = raw[:, 0], raw[:, 1], raw[:, 2]

        total = F.softplus(t_raw)
        gdm = total * torch.sigmoid(r_raw)
        clover = gdm * torch.sigmoid(c_raw)
        green = gdm - clover
        dead = total - gdm

        return torch.stack([green, dead, clover, gdm, total], dim=1)


class SAM3v2Model(nn.Module):
    def __init__(self):
        super().__init__()

        self.backbone = timm.create_model(
            "convnext_base.fb_in22k_ft_in1k",
            pretrained=False,
            num_classes=0,
            features_only=True,
            out_indices=[3]
        )

        self.mask_pool = MaskConditionedPooling(num_masks=4)
        feat_dim = 1024 * 5 + 4
        self.head = HierarchicalSigmoidHead(feat_dim)

    def forward(self, images, masks):
        features = self.backbone(images)[0]
        pooled = self.mask_pool(features, masks)
        output = self.head(pooled)
        return output


# === Load SAM3 for mask generation ===
print("Loading SAM3 model...")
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


def get_sam3_masks_soft(image_np):
    """Get SAM3 masks using SOFT aggregation."""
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
                soft_mask = results["masks"].float().mean(dim=0).cpu().numpy()
            else:
                soft_mask = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)

            masks_dict[category] = soft_mask

        except Exception as e:
            print(f"Error with prompt '{prompt}': {e}")
            masks_dict[category] = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)

    return masks_dict


# === Image preprocessing ===
MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])


def preprocess_image(img_path):
    """Load and preprocess image and generate masks."""
    img = cv2.imread(str(img_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

    # Generate SAM3 masks
    masks_dict = get_sam3_masks_soft(img)
    masks = np.stack([
        masks_dict['grass'], masks_dict['clover'],
        masks_dict['dead'], masks_dict['plant']
    ], axis=0).astype(np.float32)

    # Normalize image
    img = img.astype(np.float32) / 255.0
    img = (img - MEAN) / STD
    img = np.transpose(img, (2, 0, 1)).astype(np.float32)

    return img, masks


# === Load models ===
print("\nLoading trained models...")
models = []
for fold in range(N_FOLDS):
    model = SAM3v2Model().to(DEVICE)
    weight_path = WEIGHTS_DIR / f"sam3_v2_fold{fold}.pth"
    model.load_state_dict(torch.load(weight_path, map_location=DEVICE))
    model.eval()
    models.append(model)
    print(f"  Loaded fold {fold}")

# Free SAM3 to save memory during inference
del sam3_model
gc.collect()
torch.cuda.empty_cache()

# === Load test data ===
print("\nLoading test data...")
test_df = pd.read_csv(DATA_DIR / "test.csv")
test_images = test_df["image_path"].unique().tolist()
print(f"Test images: {len(test_images)}")

# === Generate masks for all test images ===
print("\nGenerating SAM3 masks for test images...")
sam3_model = Sam3Model.from_pretrained(str(SAM3_WEIGHTS)).to(DEVICE)
sam3_model.eval()

masks_cache = {}
for i, img_path in enumerate(tqdm(test_images)):
    full_path = DATA_DIR / img_path
    img = cv2.imread(str(full_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

    masks_dict = get_sam3_masks_soft(img)
    masks = np.stack([
        masks_dict['grass'], masks_dict['clover'],
        masks_dict['dead'], masks_dict['plant']
    ], axis=0).astype(np.float32)
    masks_cache[img_path] = masks

    if (i + 1) % 50 == 0:
        torch.cuda.empty_cache()

del sam3_model
gc.collect()
torch.cuda.empty_cache()

# === Inference ===
print("\nRunning inference...")
image_predictions = {}

for img_path in tqdm(test_images):
    full_path = DATA_DIR / img_path

    # Load image
    img = cv2.imread(str(full_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
    img = img.astype(np.float32) / 255.0
    img = (img - MEAN) / STD
    img = np.transpose(img, (2, 0, 1)).astype(np.float32)

    # Get cached masks
    masks = masks_cache[img_path]

    # Convert to tensors
    img_tensor = torch.from_numpy(img).unsqueeze(0).to(DEVICE)
    masks_tensor = torch.from_numpy(masks).unsqueeze(0).to(DEVICE)

    # Ensemble predictions
    fold_preds = []
    with torch.no_grad():
        for model in models:
            pred = model(img_tensor, masks_tensor)
            fold_preds.append(pred.cpu().numpy())

    # Average across folds
    pred_avg = np.mean(fold_preds, axis=0)[0]  # (5,)

    # Store predictions: [Green, Dead, Clover, GDM, Total]
    image_predictions[img_path] = {
        "Dry_Green_g": float(pred_avg[0]),
        "Dry_Dead_g": float(pred_avg[1]),
        "Dry_Clover_g": float(pred_avg[2]),
        "GDM_g": float(pred_avg[3]),
        "Dry_Total_g": float(pred_avg[4]),
    }

# === Create submission ===
print("\nCreating submission...")
submission = []
for _, row in test_df.iterrows():
    sample_id = row["sample_id"]
    img_path = row["image_path"]
    target_name = row["target_name"]
    pred_value = image_predictions[img_path][target_name]
    submission.append({"sample_id": sample_id, "target": pred_value})

submission_df = pd.DataFrame(submission)
submission_df.to_csv("submission.csv", index=False)
print(f"Submission saved: {len(submission_df)} rows")
print(submission_df.head())
