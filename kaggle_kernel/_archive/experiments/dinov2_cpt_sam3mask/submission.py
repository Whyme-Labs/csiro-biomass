"""
DINOv2 CPT + SAM3 Background Removal - Kaggle Inference Script
===============================================================
Matches the training pipeline exactly for inference.

Pipeline:
1. SAM3 extracts vegetation mask (removes soil/background noise)
2. Apply mask to image (soft masking - dim background to 30%)
3. DINOv2 (CPT'd) processes masked left/right crops
4. Regression head predicts biomass (Green, Dead, Clover)
5. Derive Total and GDM from predictions

Required Kaggle datasets:
1. sam3-weights: SAM3 model weights
2. dinov2-cpt-sam3mask-weights: Trained model weights
3. dinov2-large-pretrained: DINOv2 backbone
4. transformers-dev-wheel: Custom transformers wheel with SAM3 support
"""

import os
import sys
import subprocess

# === KAGGLE SETUP - Install custom transformers with SAM3 support ===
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

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import cv2
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
from PIL import Image
import gc
import warnings
warnings.filterwarnings("ignore")

# Import transformers (must be installed with SAM3 support)
print("Importing transformers...")
try:
    from transformers import Dinov2Model, Sam3Model, Sam3Processor
    print("Successfully imported Dinov2Model, Sam3Model, and Sam3Processor")
except ImportError as e:
    print(f"Failed to import: {e}")
    import transformers
    print(f"Transformers version: {transformers.__version__}")
    print(f"Transformers location: {transformers.__file__}")
    raise

# =========================================
# Configuration - MUST MATCH TRAINING
# =========================================
CONFIG = {
    "img_size": 448,
    "batch_size": 4,  # Lower for T4 GPU
    "n_targets": 3,
    "n_folds": 5,
}

# =========================================
# Paths
# =========================================
DATA_DIR = Path("/kaggle/input/csiro-biomass")
SAM3_WEIGHTS = Path("/kaggle/input/sam3-weights")  # SAM3 weights
MODEL_WEIGHTS = Path("/kaggle/input/dinov2-cpt-sam3mask-weights")  # Trained weights
DINOV2_PATH = Path("/kaggle/input/dinov2-large-pretrained")  # Local DINOv2 model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")


# =========================================
# Model Architecture - EXACT MATCH TO TRAINING
# =========================================
class DINOv2TwoStream(nn.Module):
    """
    DINOv2 2-stream model with masked input.
    Uses CPT'd backbone if available.
    """
    def __init__(
        self,
        n_targets=3,
        model_name="facebook/dinov2-large",
        cpt_weights_path=None,
        freeze_backbone=True,
        hidden_dim=512,
        dropout=0.3,
    ):
        super().__init__()

        # Load DINOv2 from local path (Kaggle dataset) or fallback to model_name
        if DINOV2_PATH.exists():
            print(f"Loading DINOv2 from local path: {DINOV2_PATH}")
            self.backbone = Dinov2Model.from_pretrained(str(DINOV2_PATH))
        else:
            print(f"Loading DINOv2 from {model_name}...")
            self.backbone = Dinov2Model.from_pretrained(model_name)
        self.embed_dim = self.backbone.config.hidden_size

        # Freeze backbone (always for inference)
        for param in self.backbone.parameters():
            param.requires_grad = False

        # Pooled dim: CLS + avg + max = 3 * embed_dim
        pooled_dim = self.embed_dim * 3

        # Regression head (processes both streams)
        self.regressor = nn.Sequential(
            nn.LayerNorm(pooled_dim * 2),  # 2 streams
            nn.Dropout(dropout),
            nn.Linear(pooled_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim, n_targets),
        )

    def _pool_tokens(self, outputs):
        """Pool DINOv2 outputs: CLS + avg + max"""
        last_hidden = outputs.last_hidden_state
        cls = last_hidden[:, 0]
        patches = last_hidden[:, 1:]

        avg_pool = patches.mean(dim=1)
        max_pool = patches.max(dim=1)[0]

        return torch.cat([cls, avg_pool, max_pool], dim=1)

    def forward(self, x_left, x_right):
        # Process both streams
        with torch.no_grad():
            out_left = self.backbone(pixel_values=x_left)
            out_right = self.backbone(pixel_values=x_right)

        emb_left = self._pool_tokens(out_left)
        emb_right = self._pool_tokens(out_right)

        combined = torch.cat([emb_left, emb_right], dim=1)
        out = self.regressor(combined)

        return F.softplus(out)  # Ensure positive


# =========================================
# Dataset - EXACT MATCH TO TRAINING
# =========================================
class TestDataset(Dataset):
    def __init__(self, image_paths, masks_cache, data_dir, img_size=448):
        self.image_paths = image_paths
        self.masks_cache = masks_cache
        self.data_dir = Path(data_dir)
        self.img_size = img_size

    def __len__(self):
        return len(self.image_paths)

    def split_into_squares(self, img, mask):
        """Split image and mask into left/right squares - MUST MATCH TRAINING"""
        H, W = img.shape[:2]

        if W >= H:
            left_img = img[:, :H, :]
            right_img = img[:, W-H:, :]
            left_mask = mask[:H, :H]
            right_mask = mask[:H, W-H:]
        else:
            left_img = img[:W, :, :]
            right_img = img[H-W:, :, :]
            left_mask = mask[:W, :W]
            right_mask = mask[H-W:, :W]

        return left_img, right_img, left_mask, right_mask

    def apply_mask(self, img, mask):
        """Apply vegetation mask to image - MUST MATCH TRAINING"""
        # Expand mask to 3 channels
        mask_3ch = np.expand_dims(mask, axis=-1)
        # Soft masking: keep vegetation, dim background
        masked = img * mask_3ch + img * (1 - mask_3ch) * 0.3
        return masked.astype(np.uint8)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]

        # Load image
        full_path = self.data_dir / img_path
        img = cv2.imread(str(full_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Get cached vegetation mask
        veg_mask = self.masks_cache.get(img_path)
        if veg_mask is None:
            # Fallback to ExG-based mask
            img_float = img.astype(np.float32) / 255.0
            R, G, B = img_float[:,:,0], img_float[:,:,1], img_float[:,:,2]
            veg_mask = (2*G - R - B > 0.1).astype(np.float32)

        # Split into left/right squares
        left_img, right_img, left_mask, right_mask = self.split_into_squares(img, veg_mask)

        # Apply vegetation mask (remove background)
        left_masked = self.apply_mask(left_img, left_mask)
        right_masked = self.apply_mask(right_img, right_mask)

        # Resize
        left_masked = cv2.resize(left_masked, (self.img_size, self.img_size))
        right_masked = cv2.resize(right_masked, (self.img_size, self.img_size))

        # Normalize for DINOv2 - MUST MATCH TRAINING
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        left_norm = (left_masked.astype(np.float32) / 255.0 - mean) / std
        right_norm = (right_masked.astype(np.float32) / 255.0 - mean) / std

        # To tensors
        left_tensor = torch.tensor(left_norm.transpose(2, 0, 1), dtype=torch.float32)
        right_tensor = torch.tensor(right_norm.transpose(2, 0, 1), dtype=torch.float32)

        return left_tensor, right_tensor


# =========================================
# SAM3 Vegetation Mask Extraction - MUST MATCH TRAINING
# =========================================
def get_vegetation_mask(sam3_model, sam3_processor, image_np, device):
    """
    Use SAM3 to extract vegetation mask.
    Returns binary mask: 1 = vegetation, 0 = background/soil
    MUST MATCH TRAINING EXACTLY
    """
    pil_image = Image.fromarray(image_np)
    H, W = image_np.shape[:2]

    try:
        # Use "plant vegetation" prompt for general vegetation
        inputs = sam3_processor(
            images=pil_image,
            text="plant vegetation grass",
            return_tensors="pt"
        ).to(device)

        with torch.no_grad():
            outputs = sam3_model(**inputs)

        results = sam3_processor.post_process_instance_segmentation(
            outputs,
            threshold=0.3,
            mask_threshold=0.5,
            target_sizes=[(H, W)]
        )[0]

        if len(results["masks"]) > 0:
            # Combine all vegetation masks
            mask = results["masks"].any(dim=0).float().cpu().numpy()
        else:
            # Fallback: use ExG-based mask
            img_float = image_np.astype(np.float32) / 255.0
            R, G, B = img_float[:,:,0], img_float[:,:,1], img_float[:,:,2]
            exg = 2*G - R - B
            mask = (exg > 0.1).astype(np.float32)

    except Exception as e:
        print(f"SAM3 error: {e}, using ExG fallback")
        img_float = image_np.astype(np.float32) / 255.0
        R, G, B = img_float[:,:,0], img_float[:,:,1], img_float[:,:,2]
        exg = 2*G - R - B
        mask = (exg > 0.1).astype(np.float32)

    return mask


# =========================================
# Main Inference
# =========================================
def main():
    print("=" * 60)
    print("DINOv2 CPT + SAM3 BACKGROUND REMOVAL - INFERENCE")
    print("=" * 60)

    # Load test data
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    test_images = test_df["image_path"].unique().tolist()
    print(f"Test images: {len(test_images)}")

    # =========================================
    # Step 1: Pre-compute SAM3 Vegetation Masks
    # =========================================
    print("\n=== Loading SAM3 for mask extraction ===")

    sam3_model = Sam3Model.from_pretrained(str(SAM3_WEIGHTS)).to(device)
    sam3_processor = Sam3Processor.from_pretrained(str(SAM3_WEIGHTS))
    sam3_model.eval()
    print("SAM3 loaded!")

    print("\n=== Pre-computing vegetation masks ===")
    masks_cache = {}

    for i, img_path in enumerate(tqdm(test_images)):
        full_path = DATA_DIR / img_path

        img = cv2.imread(str(full_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Get vegetation mask using SAM3
        veg_mask = get_vegetation_mask(sam3_model, sam3_processor, img, device)
        masks_cache[img_path] = veg_mask

        # Clear GPU memory periodically
        if (i + 1) % 20 == 0:
            torch.cuda.empty_cache()

    print(f"Cached {len(masks_cache)} vegetation masks")

    # Free SAM3 model
    del sam3_model, sam3_processor
    gc.collect()
    torch.cuda.empty_cache()
    print("SAM3 model freed")

    # =========================================
    # Step 2: Load models and run inference
    # =========================================
    test_dataset = TestDataset(
        test_images, masks_cache, DATA_DIR,
        img_size=CONFIG["img_size"]
    )
    test_loader = DataLoader(
        test_dataset, batch_size=CONFIG["batch_size"],
        shuffle=False, num_workers=2, pin_memory=True
    )

    # Ensemble predictions from all folds
    all_preds = []

    for fold in range(CONFIG["n_folds"]):
        print(f"\n=== Loading Fold {fold} model ===")

        # Create model
        model = DINOv2TwoStream(
            n_targets=CONFIG["n_targets"],
            model_name="facebook/dinov2-large",
            hidden_dim=512,
            dropout=0.3,
        ).to(device)

        # Load weights
        weights_path = MODEL_WEIGHTS / f"dinov2_cpt_sam3mask_fold{fold}.pth"
        if weights_path.exists():
            try:
                state_dict = torch.load(weights_path, map_location=device)
                model.load_state_dict(state_dict)
                print(f"Loaded weights from {weights_path}")
            except Exception as e:
                print(f"WARNING: Failed to load weights from {weights_path}: {e}")
                del model
                gc.collect()
                torch.cuda.empty_cache()
                continue
        else:
            print(f"WARNING: Weights not found at {weights_path}")
            del model
            gc.collect()
            torch.cuda.empty_cache()
            continue

        model.eval()

        # Run inference
        fold_preds = []
        with torch.no_grad():
            for left_batch, right_batch in tqdm(test_loader, desc=f"Fold {fold}"):
                left_batch = left_batch.to(device)
                right_batch = right_batch.to(device)

                outputs = model(left_batch, right_batch)
                fold_preds.append(outputs.cpu().numpy())

        fold_preds = np.concatenate(fold_preds, axis=0)
        all_preds.append(fold_preds)

        # Free GPU memory
        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Average predictions across folds
    if len(all_preds) > 0:
        avg_preds = np.mean(all_preds, axis=0)
    else:
        raise ValueError("No models loaded!")

    # =========================================
    # Step 3: Create submission
    # =========================================
    print("\n=== Creating submission ===")

    # Map predictions to image paths
    # Predictions: [Green, Dead, Clover] for each image
    image_predictions = {}
    for i, img_path in enumerate(test_images):
        pred_green = float(avg_preds[i, 0])
        pred_dead = float(avg_preds[i, 1])
        pred_clover = float(avg_preds[i, 2])

        # Derive Total and GDM
        pred_total = pred_green + pred_dead + pred_clover
        pred_gdm = pred_green + pred_clover

        image_predictions[img_path] = {
            "Dry_Green_g": pred_green,
            "Dry_Dead_g": pred_dead,
            "Dry_Clover_g": pred_clover,
            "Dry_Total_g": pred_total,
            "GDM_g": pred_gdm,
        }

    # Build submission - ITERATE OVER test_df, USE sample_id DIRECTLY
    submission = []
    for _, row in test_df.iterrows():
        sample_id = row["sample_id"]
        img_path = row["image_path"]
        target_name = row["target_name"]

        pred_value = image_predictions[img_path][target_name]
        submission.append({"sample_id": sample_id, "target": pred_value})

    submission_df = pd.DataFrame(submission)
    submission_df.to_csv("submission.csv", index=False)

    print(f"\nSubmission saved: {len(submission_df)} rows")
    print(submission_df.head(10))

    return submission_df


if __name__ == "__main__":
    main()
