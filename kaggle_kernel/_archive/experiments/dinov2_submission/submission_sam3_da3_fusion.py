"""
Kaggle Submission: SAM3 + DA3 Fusion Model
Uses SAM3 encoder features + Depth Anything 3 + Vegetation Indices
Trained on Modal, inference on Kaggle

Required datasets:
- whymelabs/sam3-weights (SAM3 model)
- whymelabs/da3-full-package (Depth Anything 3 - MUST match training!)
- whymelabs/sam3-da3-fusion-model (trained weights)
- whymelabs/transformers-dev-wheel (transformers dev for Sam3)
"""
import os
import sys
import subprocess

# ==================== SETUP DA3 PATH ====================
# DA3 package needs to be in sys.path
DA3_PKG = '/kaggle/input/da3-full-package'
DA3_CODE = f"{DA3_PKG}/da3_code"
DA3_SRC = f"{DA3_CODE}/src"  # depth_anything_3 module is in src/
DA3_WEIGHTS = f"{DA3_PKG}/da3_weights"
DA3_DEPS = f"{DA3_PKG}/deps"

# Install dependencies from wheels (addict, etc.)
if os.path.exists(DA3_DEPS):
    print(f"DA3 deps contents: {os.listdir(DA3_DEPS)}")
    for f in os.listdir(DA3_DEPS):
        if f.endswith('.whl'):
            whl_path = f"{DA3_DEPS}/{f}"
            result = subprocess.run([sys.executable, '-m', 'pip', 'install', whl_path, '-q', '--no-deps'],
                                   capture_output=True, text=True)
            print(f"Installed: {f}")

# Add da3_code/src to path (contains depth_anything_3 module)
if os.path.exists(DA3_SRC):
    sys.path.insert(0, DA3_SRC)
    print(f"Added to path: {DA3_SRC}")

# Mock unavailable modules that DA3 tries to import (not needed for inference)
from unittest.mock import MagicMock
mock_modules = ['pycolmap', 'gsplat', 'evo', 'evo.core', 'evo.core.trajectory']
for mod in mock_modules:
    sys.modules[mod] = MagicMock()

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import gc
import timm
from pathlib import Path
from PIL import Image
from tqdm import tqdm

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")

# Load DA3 model - MUST match training! NO FALLBACK!
print("Loading Depth Anything 3...")
from depth_anything_3.api import DepthAnything3
# Try weights dir first, then package root - TRAINING uses "depth-anything/da3mono-large"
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
# Debug: Print model info
if hasattr(da3_model, 'config'):
    print(f"DA3 config: {da3_model.config}")
print("DA3 loaded successfully!")

# ==================== INSTALL TRANSFORMERS DEV FOR SAM3 ====================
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

# Kaggle paths
DATA_DIR = Path("/kaggle/input/csiro-biomass")
SAM3_WEIGHTS_DIR = Path("/kaggle/input/sam3-weights")
FUSION_MODEL_DIR = Path("/kaggle/input/sam3-da3-fusion-model")
IMAGE_SIZE = 384  # Must match training

# Target columns
TARGET_COLS = ['Dry_Green_g', 'Dry_Dead_g', 'Dry_Clover_g']
ALL_TARGETS = ['Dry_Green_g', 'Dry_Dead_g', 'Dry_Clover_g', 'Dry_Total_g', 'GDM_g']

# Normalization (must match training)
MEAN = np.array([0.485, 0.456, 0.406, 0.5, 0.5, 0.5, 0.5])
STD = np.array([0.229, 0.224, 0.225, 0.25, 0.25, 0.25, 0.25])

print(f"Device: {DEVICE}")


# ==================== SAM3 FEATURE EXTRACTION ====================

def load_sam3_model():
    """Load SAM3 model from HuggingFace weights."""
    sam3_model = Sam3Model.from_pretrained(str(SAM3_WEIGHTS_DIR)).to(DEVICE)
    sam3_processor = Sam3Processor.from_pretrained(str(SAM3_WEIGHTS_DIR))
    sam3_model.eval()
    for param in sam3_model.parameters():
        param.requires_grad = False
    print("SAM3 loaded!")
    return sam3_model, sam3_processor


def get_sam3_features(sam3_model, sam3_processor, image_np, sam3_feat_dim=1280):
    """Extract SAM3 encoder features - MUST MATCH TRAINING EXACTLY!"""
    # Training passes RGB image directly (already converted before calling)
    # image_np here is BGR, so we convert to RGB
    pil_image = Image.fromarray(cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB))

    inputs = sam3_processor(images=pil_image, text="vegetation", return_tensors="pt").to(DEVICE)

    with torch.no_grad():
        features = None
        # MATCH TRAINING: get raw features first, pool later
        if hasattr(sam3_model, 'get_image_embeddings'):
            features = sam3_model.get_image_embeddings(inputs['pixel_values'])
        elif hasattr(sam3_model, 'vision_encoder'):
            outputs = sam3_model.vision_encoder(inputs['pixel_values'])
            if hasattr(outputs, 'last_hidden_state'):
                features = outputs.last_hidden_state  # NO .mean() here! Match training!
            elif isinstance(outputs, tuple):
                features = outputs[0]  # NO .mean() here! Match training!
            else:
                features = outputs
        else:
            # Fallback: run full forward and extract image embeddings
            outputs = sam3_model(**inputs, output_hidden_states=True)
            if hasattr(outputs, 'vision_hidden_states') and outputs.vision_hidden_states:
                features = outputs.vision_hidden_states[-1]  # NO .mean() here!
            elif hasattr(outputs, 'hidden_states') and outputs.hidden_states:
                features = outputs.hidden_states[-1]  # NO .mean() here!
            else:
                features = None

        if features is not None:
            # Pool to fixed size feature vector - EXACTLY as training does
            if features.dim() == 4:  # B, C, H, W
                features = F.adaptive_avg_pool2d(features, (1, 1)).squeeze(-1).squeeze(-1)
            elif features.dim() == 3:  # B, N, C
                features = features.mean(dim=1)  # Global average pooling

    return features.cpu().numpy()[0] if features is not None else np.zeros(sam3_feat_dim)


# ==================== DEPTH ANYTHING 3 ====================

def get_depth_map(image_np):
    """Get depth map using DA3 - MATCHES TRAINING EXACTLY!"""
    # Training: pil_image = Image.fromarray(image_np) where image_np is RGB
    # image_np here is RGB (already converted before calling)
    pil_image = Image.fromarray(image_np)

    with torch.no_grad():
        prediction = da3_model.inference([pil_image])
        depth = prediction.depth[0]
        if isinstance(depth, torch.Tensor):
            depth = depth.cpu().numpy()

        # MUST MATCH TRAINING ORDER: resize first, then normalize
        depth = cv2.resize(depth, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
        depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)

    return depth.astype(np.float32)


# ==================== VEGETATION INDICES ====================

def calculate_veg_indices(img_rgb):
    """Calculate vegetation indices from RGB image - MUST MATCH TRAINING!"""
    img_float = img_rgb.astype(np.float32) / 255.0
    R, G, B = img_float[:, :, 0], img_float[:, :, 1], img_float[:, :, 2]
    eps = 1e-6

    exg = np.clip((2*G - R - B + 1) / 2, 0, 1)
    vari = np.clip(((G - R) / (G + R - B + eps) + 1) / 2, 0, 1)
    gli = np.clip(((2*G - R - B) / (2*G + R + B + eps) + 1) / 2, 0, 1)

    return exg, vari, gli


# ==================== MODEL DEFINITION ====================

class SAM3DA3FusionModel(nn.Module):
    """
    Fusion model combining:
    - ConvNeXt-Base backbone for 7-channel input (RGB + VegIndices + Depth)
    - SAM3 encoder features (global semantic understanding)
    - Cross-attention fusion
    """
    def __init__(self, sam3_feat_dim=1280, num_outputs=3):  # Match training default
        super().__init__()

        # ConvNeXt-Base backbone - MUST match training EXACTLY!
        # Training: creates with 3 channels then manually modifies to 7
        # DO NOT use in_chans=7 - it creates different layer structure!
        self.backbone = timm.create_model(
            "convnext_base.fb_in22k_ft_in1k",
            pretrained=False,  # Will load our trained weights
            num_classes=0,
            global_pool="avg"
        )

        # Manually modify first conv for 7 channels - EXACTLY as training does
        first_conv = None
        for name, module in self.backbone.named_modules():
            if isinstance(module, nn.Conv2d) and module.in_channels == 3:
                first_conv = (name, module)
                break

        if first_conv:
            name, old_conv = first_conv
            new_conv = nn.Conv2d(7, old_conv.out_channels,
                                old_conv.kernel_size, old_conv.stride, old_conv.padding)
            # Don't need to initialize weights - will be loaded from checkpoint
            parts = name.split('.')
            parent = self.backbone
            for part in parts[:-1]:
                parent = getattr(parent, part)
            setattr(parent, parts[-1], new_conv)

        backbone_dim = 1024  # ConvNeXt-Base

        # SAM3 feature projection (must match training)
        self.sam3_proj = nn.Sequential(
            nn.Linear(sam3_feat_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.3)
        )

        # Cross-attention: ConvNeXt attends to SAM3
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=backbone_dim,
            num_heads=8,
            dropout=0.1,
            batch_first=True
        )

        # Project SAM3 features to backbone dimension for attention
        self.sam3_to_backbone = nn.Linear(512, backbone_dim)

        # Fusion MLP (must match training)
        self.fusion = nn.Sequential(
            nn.Linear(backbone_dim + 512, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.4)
        )

        # Output head (must match training)
        self.head = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_outputs)
        )

    def forward(self, x_7ch, sam3_feat):
        # ConvNeXt backbone
        backbone_feat = self.backbone(x_7ch)  # [B, 1024]

        # SAM3 feature projection
        sam3_proj = self.sam3_proj(sam3_feat)  # [B, 512]

        # Cross-attention: backbone queries, SAM3 provides key/value
        backbone_q = backbone_feat.unsqueeze(1)  # [B, 1, 1024]
        sam3_kv = self.sam3_to_backbone(sam3_proj).unsqueeze(1)  # [B, 1, 1024]

        attended, _ = self.cross_attn(backbone_q, sam3_kv, sam3_kv)
        attended = attended.squeeze(1)  # [B, 1024]

        # Residual connection - MUST MATCH TRAINING (full residual, not 0.1!)
        backbone_feat = backbone_feat + attended

        # Fuse backbone and SAM3 features
        fused = torch.cat([backbone_feat, sam3_proj], dim=1)
        fused = self.fusion(fused)

        # CRITICAL: Training uses softplus for positive outputs!
        return F.softplus(self.head(fused))


# ==================== MAIN INFERENCE ====================

def main():
    global da3_model  # Needed to delete global variable

    print("\n" + "=" * 60)
    print("SAM3 + DA3 FUSION INFERENCE")
    print("=" * 60)

    # Load test data
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    test_images = test_df["image_path"].unique().tolist()
    print(f"Test images: {len(test_images)}")

    # Load SAM3
    print("\n=== Loading Models ===")
    sam3_model, sam3_processor = load_sam3_model()

    # Get SAM3 feature dimension from checkpoint
    checkpoint = torch.load(FUSION_MODEL_DIR / "sam3_da3_fusion_final.pth", map_location=DEVICE)
    sam3_feat_dim = checkpoint.get("sam3_feat_dim", 1280)  # Match training default
    print(f"SAM3 feature dim: {sam3_feat_dim}")

    # Pre-compute features for all test images
    print("\n=== Pre-computing Features ===")
    sam3_cache = {}
    depth_cache = {}

    for img_path in tqdm(test_images, desc="Extracting features"):
        full_path = DATA_DIR / img_path
        img = cv2.imread(str(full_path))
        if img is None:
            print(f"Warning: Could not load {img_path}")
            sam3_cache[img_path] = np.zeros(sam3_feat_dim)
            depth_cache[img_path] = np.zeros((IMAGE_SIZE, IMAGE_SIZE))
            continue

        try:
            # SAM3 features (on 1024x1024, BGR input - function converts to RGB)
            img_1024 = cv2.resize(img, (1024, 1024))
            sam3_cache[img_path] = get_sam3_features(sam3_model, sam3_processor, img_1024, sam3_feat_dim)

            # Depth map - MUST resize to IMAGE_SIZE first, convert to RGB (training does this)
            img_resized = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
            img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
            depth_cache[img_path] = get_depth_map(img_rgb)
        except Exception as e:
            print(f"Error extracting features for {img_path}: {e}")
            sam3_cache[img_path] = np.zeros(sam3_feat_dim)
            depth_cache[img_path] = np.zeros((IMAGE_SIZE, IMAGE_SIZE))

    # Debug: Print feature statistics
    sample_depths = list(depth_cache.values())[:5]
    sample_sam3 = list(sam3_cache.values())[:5]
    print(f"\n=== Feature Statistics (first 5 images) ===")
    for i, (d, s) in enumerate(zip(sample_depths, sample_sam3)):
        print(f"Image {i}: depth min={d.min():.4f} max={d.max():.4f} mean={d.mean():.4f} | sam3 min={s.min():.4f} max={s.max():.4f} mean={s.mean():.4f}")

    # Free foundation models
    del sam3_model, sam3_processor, da3_model
    gc.collect()
    torch.cuda.empty_cache()
    print("Foundation models freed!")

    # Load fusion model
    print("\n=== Loading Fusion Model ===")
    model = SAM3DA3FusionModel(sam3_feat_dim=sam3_feat_dim, num_outputs=3).to(DEVICE)
    # Debug: Check for weight mismatches
    load_result = model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    if load_result.missing_keys:
        print(f"WARNING: Missing keys: {load_result.missing_keys}")
    if load_result.unexpected_keys:
        print(f"WARNING: Unexpected keys: {load_result.unexpected_keys}")
    if not load_result.missing_keys and not load_result.unexpected_keys:
        print("All weights loaded correctly!")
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
            sam3_feat = sam3_cache[img_path]

            # Vegetation indices (on RGB image)
            exg, vari, gli = calculate_veg_indices(img_rgb)

            # Build 7-channel input - ORDER MUST MATCH TRAINING!
            # Training order: RGB (0-2), ExG (3), VARI (4), GLI (5), Depth (6)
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
            sam3_tensor = torch.from_numpy(sam3_feat).float().unsqueeze(0).to(DEVICE)

            try:
                outputs = model(x_tensor, sam3_tensor)
                preds = outputs.cpu().numpy()[0]

                # Ensure non-negative and handle NaN/Inf
                preds = np.maximum(preds, 0)
                preds = np.nan_to_num(preds, nan=0.0, posinf=1000.0, neginf=0.0)

                # Store predictions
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

    # Final validation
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
