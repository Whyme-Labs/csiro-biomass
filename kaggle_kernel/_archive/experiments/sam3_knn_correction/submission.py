"""
SAM3 + kNN Residual Correction - Kaggle Inference
==================================================
Uses SAM3 attention model predictions and corrects them using
kNN residual correction based on DINOv2 embeddings.
"""
import os
import sys
import subprocess

IS_KAGGLE = os.path.exists('/kaggle')

if IS_KAGGLE:
    # Install transformers for SAM3
    CUSTOM_LIB = '/tmp/custom_lib'
    WHEEL_DIR = '/kaggle/input/transformers-dev-wheel'
    os.makedirs(CUSTOM_LIB, exist_ok=True)

    wheels_to_install = [
        'typing_extensions-4.15.0-py3-none-any.whl',
        'packaging-25.0-py3-none-any.whl',
        'filelock-3.20.2-py3-none-any.whl',
        'fsspec-2025.12.0-py3-none-any.whl',
        'tqdm-4.67.1-py3-none-any.whl',
        'requests-2.32.5-py3-none-any.whl',
        'safetensors-0.7.0-cp38-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl',
        'huggingface_hub-1.2.3-py3-none-any.whl',
        'tokenizers-0.22.0-cp39-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl',
        'transformers-5.0.0.dev0-py3-none-any.whl',
    ]

    for wheel in wheels_to_install:
        wheel_path = f'{WHEEL_DIR}/{wheel}'
        if os.path.exists(wheel_path):
            subprocess.run([sys.executable, '-m', 'pip', 'install', wheel_path, '--target', CUSTOM_LIB, '--no-deps', '-q'], check=True)
            print(f"Installed {wheel.split('-')[0]}")

    sys.path.insert(0, CUSTOM_LIB)

    DATA_DIR = '/kaggle/input/csiro-biomass'
    SAM3_WEIGHTS = '/kaggle/input/sam3-weights'
    SAM3_MODEL_WEIGHTS_DIR = '/kaggle/input/sam3-fulldata-weights-v2'
    KNN_DATA_DIR = '/kaggle/input/knn-correction-data'
    DINOV2_WEIGHTS = '/kaggle/input/dinov2-vitb14-weights/dinov2_vitb14_timm.pth'
    OUTPUT_DIR = '/kaggle/working'
else:
    DATA_DIR = '/Users/sohweimeng/Documents/projects/biomass-ai/kaggle_kernel'
    SAM3_WEIGHTS = '/Users/sohweimeng/Documents/projects/biomass-ai/kaggle_kernel/sam3_weights'
    SAM3_MODEL_WEIGHTS_DIR = '/Users/sohweimeng/Documents/projects/biomass-ai/kaggle_kernel/sam3_attention_models'
    KNN_DATA_DIR = '/tmp/knn_data'
    DINOV2_WEIGHTS = '/tmp/dinov2_weights/dinov2_vitb14_timm.pth'
    OUTPUT_DIR = '/tmp/knn_output'
    os.makedirs(OUTPUT_DIR, exist_ok=True)

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import numpy as np
import pandas as pd
import cv2
from pathlib import Path
from tqdm import tqdm
from PIL import Image
from sklearn.neighbors import NearestNeighbors

# Import SAM3
from transformers import Sam3Processor, Sam3Model

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGE_SIZE = 384  # For SAM3 and ConvNeXt
DINOV2_SIZE = 518  # For DINOv2
TARGET_NAMES = ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g", "GDM_g", "Dry_Total_g"]

# kNN parameters
K_NEIGHBORS = 50
SHRINKAGE = 0.7  # Shrink residual correction to avoid overcorrection

print(f"Device: {DEVICE}")
print(f"kNN params: k={K_NEIGHBORS}, shrinkage={SHRINKAGE}")

# ImageNet normalization
MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])

CONCEPT_PROMPTS = {
    "grass": "green grass",
    "clover": "clover plant",
    "dead": "dead brown vegetation",
    "plant": "plant vegetation"
}


# === SAM3 Attention Model ===
class SpatialAttentionModule(nn.Module):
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


class SAM3AttentionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model(
            "convnext_base.fb_in22k_ft_in1k",
            pretrained=False,
            num_classes=0,
            features_only=True,
            out_indices=[3]
        )
        self.spatial_attention = SpatialAttentionModule(num_masks=4, feature_size=12)
        self.pool = nn.AdaptiveAvgPool2d(1)
        feat_dim = 1024
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(feat_dim, 512),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Linear(128, 5)
        )

    def forward(self, images, masks):
        features = self.backbone(images)[0]
        attention = self.spatial_attention(masks)
        features = features * attention
        pooled = self.pool(features)
        output = self.head(pooled)
        return output


def get_sam3_masks(image_np, sam3_model, sam3_processor, device):
    """Get SAM3 segmentation masks."""
    pil_image = Image.fromarray(image_np)
    masks_dict = {}

    for category, prompt in CONCEPT_PROMPTS.items():
        try:
            inputs = sam3_processor(images=pil_image, text=prompt, return_tensors="pt").to(device)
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
            masks_dict[category] = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)

    return masks_dict


def preprocess_for_convnext(img_path):
    """Preprocess image for ConvNeXt."""
    img = cv2.imread(str(img_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

    img_normalized = img.astype(np.float32) / 255.0
    img_normalized = (img_normalized - MEAN) / STD
    img_tensor = torch.tensor(np.transpose(img_normalized, (2, 0, 1)).astype(np.float32))

    return img, img_tensor


def preprocess_for_dinov2(img_path):
    """Preprocess image for DINOv2."""
    img = cv2.imread(str(img_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (DINOV2_SIZE, DINOV2_SIZE))
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2, 0, 1))[np.newaxis, ...]
    img = (img - MEAN.reshape(1, 3, 1, 1)) / STD.reshape(1, 3, 1, 1)
    img = torch.tensor(img, dtype=torch.float32)
    return img


def main():
    print("=" * 60)
    print("SAM3 + kNN Residual Correction - Inference")
    print("=" * 60)

    # === Load DINOv2 ===
    print("\nLoading DINOv2...")
    dinov2_model = timm.create_model(
        'vit_base_patch14_reg4_dinov2.lvd142m',
        pretrained=False,
        num_classes=0
    )
    state_dict = torch.load(DINOV2_WEIGHTS, map_location=DEVICE, weights_only=True)
    dinov2_model.load_state_dict(state_dict)
    dinov2_model = dinov2_model.to(DEVICE)
    dinov2_model.eval()
    print("DINOv2 loaded!")

    # === Load SAM3 ===
    print("\nLoading SAM3...")
    sam3_model = Sam3Model.from_pretrained(SAM3_WEIGHTS).to(DEVICE)
    sam3_processor = Sam3Processor.from_pretrained(SAM3_WEIGHTS)
    sam3_model.eval()
    print("SAM3 loaded!")

    # === Load SAM3 Attention models ===
    print("\nLoading SAM3 Attention models...")
    sam3_attention_models = []
    for fold in range(5):
        model = SAM3AttentionModel()
        weight_path = Path(SAM3_MODEL_WEIGHTS_DIR) / f"sam3_attention_fulldata_fold{fold}.pth"
        if weight_path.exists():
            model_state = torch.load(weight_path, map_location=DEVICE)
            model.load_state_dict(model_state)
            model = model.to(DEVICE)
            model.eval()
            sam3_attention_models.append(model)
            print(f"  Loaded fold {fold}")
    print(f"Loaded {len(sam3_attention_models)} SAM3 Attention models")

    # === Load kNN correction data (OOF residuals) ===
    print("\nLoading kNN correction data (OOF residuals)...")
    knn_data = np.load(Path(KNN_DATA_DIR) / "knn_oof_corrections.npz", allow_pickle=True)
    train_emb_matrix = knn_data['train_emb_matrix']  # Shape: (357, 768)
    train_res_matrix = knn_data['train_res_matrix']  # Shape: (357, 5) - OOF residuals
    train_paths = knn_data['train_paths']
    print(f"Loaded {len(train_paths)} train embeddings with OOF residuals")

    # Print residual stats
    print("OOF Residual stats (log1p space):")
    for i, name in enumerate(TARGET_NAMES):
        res = train_res_matrix[:, i]
        print(f"  {name}: mean={res.mean():.4f}, std={res.std():.4f}")

    # Normalize embeddings for cosine similarity
    train_emb_norm = train_emb_matrix / (np.linalg.norm(train_emb_matrix, axis=1, keepdims=True) + 1e-8)

    nn_index = NearestNeighbors(n_neighbors=K_NEIGHBORS, metric='cosine')
    nn_index.fit(train_emb_norm)
    print("kNN index built!")

    # Load test data
    print("\nLoading test data...")
    test_df = pd.read_csv(Path(DATA_DIR) / "test.csv")
    unique_images = test_df["image_path"].unique().tolist()
    print(f"Unique test images: {len(unique_images)}")

    target_to_idx = {name: i for i, name in enumerate(TARGET_NAMES)}

    # Generate predictions
    print("\nGenerating predictions...")
    image_predictions = {}

    for img_rel_path in tqdm(unique_images):
        img_path = Path(DATA_DIR) / img_rel_path

        # === Get SAM3 Attention prediction ===
        img_rgb, img_tensor = preprocess_for_convnext(img_path)
        masks = get_sam3_masks(img_rgb, sam3_model, sam3_processor, DEVICE)
        masks_stacked = np.stack([masks['grass'], masks['clover'], masks['dead'], masks['plant']], axis=0)
        masks_tensor = torch.tensor(masks_stacked, dtype=torch.float32)

        img_batch = img_tensor.unsqueeze(0).to(DEVICE)
        masks_batch = masks_tensor.unsqueeze(0).to(DEVICE)

        sam3_preds = []
        with torch.no_grad():
            for model in sam3_attention_models:
                pred = model(img_batch, masks_batch).cpu().numpy()[0]
                sam3_preds.append(pred)

        # Average in log space
        sam3_log = [np.log1p(np.clip(p, 0, None)) for p in sam3_preds]
        sam3_avg_log = np.mean(sam3_log, axis=0)
        sam3_pred = np.expm1(sam3_avg_log)

        # === Get DINOv2 embedding for kNN ===
        dinov2_input = preprocess_for_dinov2(img_path).to(DEVICE)
        with torch.no_grad():
            test_emb = dinov2_model(dinov2_input).cpu().numpy()[0]

        # Normalize for cosine similarity
        test_emb_norm = test_emb / (np.linalg.norm(test_emb) + 1e-8)

        # Find nearest neighbors
        distances, indices = nn_index.kneighbors([test_emb_norm])

        # Compute weighted average residual
        weights = 1.0 / (distances[0] + 1e-8)
        weights = weights / weights.sum()

        weighted_residual = np.zeros(5)
        for i, idx in enumerate(indices[0]):
            weighted_residual += weights[i] * train_res_matrix[idx]

        # Apply shrinkage
        correction = weighted_residual * SHRINKAGE

        # === Apply kNN correction ===
        sam3_log_pred = np.log1p(np.clip(sam3_pred, 0, None))
        corrected_log = sam3_log_pred + correction
        corrected_pred = np.expm1(corrected_log)

        # Apply constraints
        corrected_pred = np.clip(corrected_pred, 0, None)
        corrected_pred[3] = corrected_pred[0] + corrected_pred[2]  # GDM = Green + Clover
        corrected_pred[4] = corrected_pred[0] + corrected_pred[1] + corrected_pred[2]  # Total

        image_predictions[img_rel_path] = corrected_pred

        # Clear cache
        if len(image_predictions) % 20 == 0:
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

        submission_rows.append({"sample_id": sample_id, "target": pred_value})

    submission_df = pd.DataFrame(submission_rows)
    submission_path = Path(OUTPUT_DIR) / "submission.csv"
    submission_df.to_csv(submission_path, index=False)
    print(f"Saved submission to {submission_path}")
    print(f"Submission shape: {submission_df.shape}")

    # Summary
    print("\nPrediction statistics:")
    all_preds = np.array(list(image_predictions.values()))
    for name in TARGET_NAMES:
        idx = target_to_idx[name]
        vals = all_preds[:, idx]
        print(f"  {name}: mean={vals.mean():.2f}, std={vals.std():.2f}")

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
