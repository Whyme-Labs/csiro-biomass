"""
SAM3 Spatial Attention + DA3 Depth Inference
=============================================
Uses:
- SAM3 model for semantic segmentation masks (grass, clover, dead, plant)
- DA3 depth as 7th input channel
- Spatial feature multiplication fusion
- 7ch input: RGB + ExG + VARI + GLI + Depth
"""
import os
import sys
import subprocess

# ==================== SETUP DA3 ====================
DA3_PKG = '/kaggle/input/da3-full-package'
DA3_CODE = f"{DA3_PKG}/da3_code"
DA3_WEIGHTS = f"{DA3_PKG}/da3_weights"
DA3_DEPS = f"{DA3_PKG}/deps"

# Install DA3 dependencies
if os.path.exists(DA3_DEPS):
    deps = os.listdir(DA3_DEPS)
    print(f"DA3 deps contents: {deps}")
    for dep in deps:
        if dep.endswith('.whl'):
            dep_path = f"{DA3_DEPS}/{dep}"
            subprocess.run([sys.executable, '-m', 'pip', 'install', dep_path, '-q', '--no-deps'], check=False)
            print(f"Installed: {dep}")

# Add DA3 code to path
DA3_SRC = f"{DA3_PKG}/da3_code/src"
if os.path.exists(DA3_SRC):
    sys.path.insert(0, DA3_SRC)
    print(f"Added to path: {DA3_SRC}")

# Mock unavailable modules
from unittest.mock import MagicMock
mock_modules = ['pycolmap', 'gsplat', 'evo', 'evo.core', 'evo.core.trajectory']
for mod in mock_modules:
    sys.modules[mod] = MagicMock()

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
import pandas as pd
import timm
import gc
from pathlib import Path
from PIL import Image
from tqdm import tqdm

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

# Load DA3 model
print("Loading Depth Anything 3...")
from depth_anything_3.api import DepthAnything3
if os.path.exists(DA3_WEIGHTS):
    print(f"Loading DA3 from: {DA3_WEIGHTS}")
    da3_model = DepthAnything3.from_pretrained(DA3_WEIGHTS)
else:
    print(f"Loading DA3 from: {DA3_PKG}")
    da3_model = DepthAnything3.from_pretrained(DA3_PKG)
da3_model = da3_model.to(device=DEVICE)
da3_model.eval()
for param in da3_model.parameters():
    param.requires_grad = False
print("DA3 loaded successfully!")

# ==================== SETUP TRANSFORMERS FOR SAM3 ====================
CUSTOM_LIB = '/tmp/custom_libs'
os.makedirs(CUSTOM_LIB, exist_ok=True)

WHEEL_DIR = '/kaggle/input/transformers-dev-wheel'
wheels = [
    'huggingface_hub-1.2.3-py3-none-any.whl',
    'safetensors-0.7.0-cp38-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl',
    'transformers-5.0.0.dev0-py3-none-any.whl',
]
for wheel in wheels:
    wheel_path = f'{WHEEL_DIR}/{wheel}'
    if os.path.exists(wheel_path):
        subprocess.run([sys.executable, '-m', 'pip', 'install', wheel_path,
                       '--target', CUSTOM_LIB, '--no-deps', '-q', '--ignore-installed'], check=True)
print("Installed transformers dev to custom location")

sys.path.insert(0, CUSTOM_LIB)

# Clear cached transformers modules
mods_to_remove = [k for k in list(sys.modules.keys()) if 'transformers' in k or 'huggingface_hub' in k]
for mod in mods_to_remove:
    del sys.modules[mod]

import transformers
from transformers import Sam3Processor, Sam3Model
print(f"Transformers version: {transformers.__version__}")

# ==================== CONSTANTS ====================
DATA_DIR = Path("/kaggle/input/csiro-biomass")
WEIGHTS_DIR = Path("/kaggle/input/sam3-da3-spatial-weights")
SAM3_WEIGHTS_DIR = Path("/kaggle/input/sam3-weights")
IMAGE_SIZE = 384

TARGET_COLS = ['Dry_Green_g', 'Dry_Dead_g', 'Dry_Clover_g']
ALL_TARGETS = ['Dry_Green_g', 'Dry_Dead_g', 'Dry_Clover_g', 'Dry_Total_g', 'GDM_g']

MEAN = np.array([0.485, 0.456, 0.406, 0.5, 0.5, 0.5, 0.5])
STD = np.array([0.229, 0.224, 0.225, 0.25, 0.25, 0.25, 0.25])

CONCEPT_PROMPTS = {
    "grass": "green grass",
    "clover": "clover plant",
    "dead": "dead brown vegetation",
    "plant": "plant vegetation"
}


# ==================== SAM3 MASK EXTRACTION ====================
def load_sam3_model():
    """Load SAM3 model from HuggingFace weights."""
    sam3_model = Sam3Model.from_pretrained(str(SAM3_WEIGHTS_DIR)).to(DEVICE)
    sam3_processor = Sam3Processor.from_pretrained(str(SAM3_WEIGHTS_DIR))
    sam3_model.eval()
    for param in sam3_model.parameters():
        param.requires_grad = False
    print("SAM3 loaded!")
    return sam3_model, sam3_processor


def get_sam3_masks(sam3_model, sam3_processor, image_np):
    """Get SAM3 segmentation masks for vegetation concepts - MATCHES TRAINING!"""
    pil_image = Image.fromarray(image_np)  # RGB input
    masks_dict = {}

    for category, prompt in CONCEPT_PROMPTS.items():
        try:
            inputs = sam3_processor(images=pil_image, text=prompt, return_tensors="pt").to(DEVICE)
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
            masks_dict[category] = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)

    # Stack in same order as training: grass, clover, dead, plant
    return np.stack([
        masks_dict['grass'], masks_dict['clover'], masks_dict['dead'], masks_dict['plant']
    ], axis=0).astype(np.float32)


# ==================== DEPTH EXTRACTION ====================
def get_depth_map(image_np):
    """Get depth map using DA3."""
    pil_image = Image.fromarray(image_np)  # RGB input

    with torch.no_grad():
        prediction = da3_model.inference([pil_image])
        depth = prediction.depth[0]
        if isinstance(depth, torch.Tensor):
            depth = depth.cpu().numpy()

        depth = cv2.resize(depth, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
        depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)

    return depth.astype(np.float32)


# ==================== VEGETATION INDICES ====================
def compute_veg_indices(img):
    """Compute vegetation indices from RGB image."""
    img_float = img.astype(np.float32) / 255.0
    R, G, B = img_float[:,:,0], img_float[:,:,1], img_float[:,:,2]
    eps = 1e-6

    exg = np.clip((2*G - R - B + 1) / 2, 0, 1)
    vari = np.clip(((G - R) / (G + R - B + eps) + 1) / 2, 0, 1)
    gli = np.clip(((2*G - R - B) / (2*G + R + B + eps) + 1) / 2, 0, 1)

    return exg, vari, gli


# ==================== MODEL DEFINITION ====================
class SpatialAttentionModule(nn.Module):
    """Use masks to create spatial attention."""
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


class SAM3DA3SpatialModel(nn.Module):
    """
    Combines:
    - Spatial attention (feature multiplication)
    - 7ch input: RGB + ExG + VARI + GLI + Depth
    - ConvNeXt-Base with spatial features
    """
    def __init__(self, num_outputs=3, in_channels=7):
        super().__init__()

        # ConvNeXt-Base with spatial features
        self.backbone = timm.create_model(
            "convnext_base.fb_in22k_ft_in1k",
            pretrained=False,
            num_classes=0,
            features_only=True,
            out_indices=[3]
        )

        # Modify first conv for 7 channels
        first_conv = None
        for name, module in self.backbone.named_modules():
            if isinstance(module, nn.Conv2d) and module.in_channels == 3:
                first_conv = (name, module)
                break

        if first_conv:
            name, old_conv = first_conv
            new_conv = nn.Conv2d(in_channels, old_conv.out_channels,
                                old_conv.kernel_size, old_conv.stride, old_conv.padding)
            parts = name.split('.')
            parent = self.backbone
            for part in parts[:-1]:
                parent = getattr(parent, part)
            setattr(parent, parts[-1], new_conv)

        self.spatial_attention = SpatialAttentionModule(num_masks=4, feature_size=12)
        self.pool = nn.AdaptiveAvgPool2d(1)

        feat_dim = 1024
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(feat_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_outputs)
        )

    def forward(self, images, masks):
        features = self.backbone(images)[0]  # (B, 1024, 12, 12)
        attention = self.spatial_attention(masks)  # (B, 1, 12, 12)
        features = features * attention  # Feature multiplication
        pooled = self.pool(features)
        output = self.head(pooled)
        return F.softplus(output)


# ==================== MAIN INFERENCE ====================
def main():
    global da3_model

    print("\n" + "=" * 60)
    print("SAM3 SPATIAL + DA3 DEPTH INFERENCE")
    print("=" * 60)

    # Load test data
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    test_images = test_df["image_path"].unique().tolist()
    print(f"Test images: {len(test_images)}")

    # Load SAM3
    print("\n=== Loading SAM3 ===")
    sam3_model, sam3_processor = load_sam3_model()

    # Pre-compute features
    print("\n=== Pre-computing Features ===")
    depth_cache = {}
    masks_cache = {}

    for img_path in tqdm(test_images, desc="Extracting features"):
        full_path = DATA_DIR / img_path
        img = cv2.imread(str(full_path))
        if img is None:
            print(f"Warning: Could not load {img_path}")
            depth_cache[img_path] = np.zeros((IMAGE_SIZE, IMAGE_SIZE))
            masks_cache[img_path] = np.zeros((4, IMAGE_SIZE, IMAGE_SIZE))
            continue

        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        try:
            # DA3 depth
            depth_cache[img_path] = get_depth_map(img_rgb)
            # SAM3 masks (real SAM3, not approximation!)
            masks_cache[img_path] = get_sam3_masks(sam3_model, sam3_processor, img_rgb)
        except Exception as e:
            print(f"Error extracting features for {img_path}: {e}")
            depth_cache[img_path] = np.zeros((IMAGE_SIZE, IMAGE_SIZE))
            masks_cache[img_path] = np.zeros((4, IMAGE_SIZE, IMAGE_SIZE))

    # Debug: Print feature statistics
    sample_depths = list(depth_cache.values())[:3]
    sample_masks = list(masks_cache.values())[:3]
    print(f"\n=== Feature Statistics ===")
    for i, (d, m) in enumerate(zip(sample_depths, sample_masks)):
        print(f"Image {i}: depth min={d.min():.4f} max={d.max():.4f} | masks sum={m.sum():.1f}")

    # Free foundation models
    del sam3_model, sam3_processor, da3_model
    gc.collect()
    torch.cuda.empty_cache()
    print("Foundation models freed!")

    # Load fusion model
    print("\n=== Loading Fusion Model ===")
    model = SAM3DA3SpatialModel(num_outputs=3, in_channels=7).to(DEVICE)

    checkpoint = torch.load(WEIGHTS_DIR / "sam3_da3_spatial_final.pth", map_location=DEVICE, weights_only=False)
    load_result = model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    if load_result.missing_keys:
        print(f"WARNING: Missing keys: {load_result.missing_keys}")
    if load_result.unexpected_keys:
        print(f"WARNING: Unexpected keys: {load_result.unexpected_keys}")
    if not load_result.missing_keys and not load_result.unexpected_keys:
        print("All weights loaded correctly!")

    if "cv_mean" in checkpoint:
        print(f"Model CV score: {checkpoint['cv_mean']:.4f} +/- {checkpoint.get('cv_std', 0):.4f}")

    model.eval()
    print("Fusion model loaded!")

    # Run inference
    print("\n=== Running Inference ===")
    image_predictions = {}

    with torch.no_grad():
        for img_path in tqdm(test_images, desc="Predicting"):
            full_path = DATA_DIR / img_path
            img = cv2.imread(str(full_path))
            if img is None:
                image_predictions[img_path] = {t: 0.0 for t in ALL_TARGETS}
                continue

            img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            # Get cached features
            depth = depth_cache[img_path]
            masks = masks_cache[img_path]

            # Vegetation indices
            exg, vari, gli = compute_veg_indices(img_rgb)

            # Build 7-channel input
            img_normalized = img_rgb.astype(np.float32) / 255.0
            x = np.stack([
                img_normalized[:,:,0], img_normalized[:,:,1], img_normalized[:,:,2],
                exg, vari, gli, depth
            ], axis=0)

            # Normalize
            for c in range(7):
                x[c] = (x[c] - MEAN[c]) / STD[c]

            # Predict
            x_tensor = torch.from_numpy(x).float().unsqueeze(0).to(DEVICE)
            masks_tensor = torch.from_numpy(masks).float().unsqueeze(0).to(DEVICE)

            try:
                outputs = model(x_tensor, masks_tensor)
                preds = outputs.cpu().numpy()[0]

                preds = np.maximum(preds, 0)
                preds = np.nan_to_num(preds, nan=0.0, posinf=1000.0, neginf=0.0)

                pred_dict = {
                    'Dry_Green_g': float(preds[0]),
                    'Dry_Dead_g': float(preds[1]),
                    'Dry_Clover_g': float(preds[2]),
                }
                pred_dict['Dry_Total_g'] = pred_dict['Dry_Green_g'] + pred_dict['Dry_Dead_g'] + pred_dict['Dry_Clover_g']
                pred_dict['GDM_g'] = pred_dict['Dry_Total_g']

                image_predictions[img_path] = pred_dict
            except Exception as e:
                print(f"Error predicting {img_path}: {e}")
                image_predictions[img_path] = {t: 0.0 for t in ALL_TARGETS}

    # Create submission
    print("\n=== Creating Submission ===")
    submission = []
    for _, row in test_df.iterrows():
        sample_id = row["sample_id"]
        img_path = row["image_path"]
        target_name = row["target_name"]
        pred_value = image_predictions[img_path][target_name]
        submission.append({"sample_id": sample_id, "target": pred_value})

    submission_df = pd.DataFrame(submission)

    if submission_df['target'].isna().any():
        print("Warning: NaN values found, replacing with 0")
        submission_df['target'] = submission_df['target'].fillna(0.0)

    submission_df['target'] = submission_df['target'].clip(lower=0.0)
    submission_df.to_csv("submission.csv", index=False)

    print(f"\nSubmission saved: {len(submission_df)} rows")
    print(f"Target stats: min={submission_df['target'].min():.2f}, max={submission_df['target'].max():.2f}, mean={submission_df['target'].mean():.2f}")
    print(submission_df.head(10))
    print("\nDone!")


if __name__ == "__main__":
    main()
