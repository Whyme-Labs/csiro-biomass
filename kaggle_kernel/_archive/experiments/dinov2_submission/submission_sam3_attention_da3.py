"""
SAM3 Spatial Attention + DA3 Depth Inference
=============================================
EXACTLY same architecture as training:
- 4-channel input (RGB + DA3 Depth)
- Same head: 512->128->5, GELU, NO softplus
- Same spatial attention module
- 5 direct outputs: Green, Dead, Clover, GDM, Total
"""
import os
import sys
import subprocess

# === KAGGLE SETUP ===
IS_KAGGLE = os.path.exists('/kaggle')

if IS_KAGGLE:
    # Install to /tmp to avoid conflicts and keep out of output
    CUSTOM_LIB = '/tmp/custom_lib'
    os.makedirs(CUSTOM_LIB, exist_ok=True)

    # Install transformers wheel dependencies
    WHEEL_DIR = '/kaggle/input/transformers-dev-wheel'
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

    # Install DA3 dependencies
    DA3_DEPS = '/kaggle/input/da3-full-package/deps'
    da3_wheels = [
        'einops-0.8.1-py3-none-any.whl',
        'addict-2.4.0-py3-none-any.whl',
        'plyfile-1.1.3-py3-none-any.whl',
        'trimesh-4.10.1-py3-none-any.whl',
    ]
    for wheel in da3_wheels:
        wheel_path = f'{DA3_DEPS}/{wheel}'
        if os.path.exists(wheel_path):
            subprocess.run([sys.executable, '-m', 'pip', 'install', wheel_path, '--target', CUSTOM_LIB, '--no-deps', '-q'], check=True)
            print(f"Installed {wheel.split('-')[0]}")

    # Add custom location to the FRONT of sys.path so it takes priority
    sys.path.insert(0, CUSTOM_LIB)

    # Add DA3 code path
    sys.path.insert(0, '/kaggle/input/da3-full-package/da3_code/src')

    # Set environment
    os.environ["HF_HOME"] = "/kaggle/input/sam3-weights"
    os.environ["TRANSFORMERS_CACHE"] = "/kaggle/input/sam3-weights"

    DATA_DIR = '/kaggle/input/csiro-biomass'
    WEIGHTS_DIR = '/kaggle/input/sam3-attention-da3-models'
    SAM3_WEIGHTS = '/kaggle/input/sam3-weights'
else:
    DATA_DIR = '/Users/sohweimeng/Documents/projects/biomass-ai/kaggle_kernel'
    WEIGHTS_DIR = '/tmp/sam3_attention_da3_weights'
    SAM3_WEIGHTS = '/Users/sohweimeng/Documents/projects/biomass-ai/kaggle_kernel/sam3_weights'

# Create dummy modules to avoid missing dependencies BEFORE importing DA3
import types

# Dummy export module (needs pycolmap)
dummy_export = types.ModuleType('depth_anything_3.utils.export')
dummy_export.export = lambda *args, **kwargs: None
sys.modules['depth_anything_3.utils.export'] = dummy_export

# Dummy evo package (needed by pose_align)
class DummyPosePath3D:
    def __init__(self, *args, **kwargs): pass

dummy_evo = types.ModuleType('evo')
dummy_evo.__path__ = []
dummy_evo_core = types.ModuleType('evo.core')
dummy_evo_core.__path__ = []
dummy_evo_trajectory = types.ModuleType('evo.core.trajectory')
dummy_evo_trajectory.PosePath3D = DummyPosePath3D
dummy_evo_lie = types.ModuleType('evo.core.lie_algebra')
dummy_evo_lie.se3 = lambda *args, **kwargs: None

sys.modules['evo'] = dummy_evo
sys.modules['evo.core'] = dummy_evo_core
sys.modules['evo.core.trajectory'] = dummy_evo_trajectory
sys.modules['evo.core.lie_algebra'] = dummy_evo_lie

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import gc

DATA_DIR = Path(DATA_DIR)
WEIGHTS_DIR = Path(WEIGHTS_DIR)
SAM3_WEIGHTS = Path(SAM3_WEIGHTS)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGE_SIZE = 384

print(f"Device: {DEVICE}")
print(f"Data dir: {DATA_DIR}")

# ==================== LOAD SAM3 ====================
print("Loading SAM 3 model...")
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

sam3_model = Sam3Model.from_pretrained(str(SAM3_WEIGHTS)).to(DEVICE)
sam3_processor = Sam3Processor.from_pretrained(str(SAM3_WEIGHTS))
sam3_model.eval()
for param in sam3_model.parameters():
    param.requires_grad = False
print("SAM 3 loaded!")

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

    return masks_dict

# ==================== LOAD DA3 ====================
print("\n=== Loading Depth Anything 3 ===")
from depth_anything_3.api import DepthAnything3

# Load from local dataset weights instead of HuggingFace
DA3_WEIGHTS_PATH = "/kaggle/input/da3-full-package/da3_weights"
da3_model = DepthAnything3.from_pretrained(DA3_WEIGHTS_PATH)
da3_model = da3_model.to(device=DEVICE)
da3_model.eval()
for param in da3_model.parameters():
    param.requires_grad = False
print("DA3 loaded!")

def get_depth_map(image_np):
    """Get depth map from DA3 - EXACTLY same as training."""
    pil_image = Image.fromarray(image_np)
    with torch.no_grad():
        prediction = da3_model.inference([pil_image])
        depth = prediction.depth[0]
        if isinstance(depth, torch.Tensor):
            depth = depth.cpu().numpy()
        depth = cv2.resize(depth, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
        depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
    return depth.astype(np.float32)

# ==================== MODEL DEFINITION (EXACTLY SAME AS TRAINING) ====================
class SpatialAttentionModule(nn.Module):
    """EXACTLY same as training"""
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


class SAM3AttentionDA3Model(nn.Module):
    """
    EXACTLY same as training:
    - 4-channel input (RGB + Depth)
    - Head: 512->128->5, GELU
    - NO softplus (raw output)
    """
    def __init__(self):
        super().__init__()

        # ConvNeXt backbone
        self.backbone = timm.create_model(
            "convnext_base.fb_in22k_ft_in1k",
            pretrained=False,
            num_classes=0,
            features_only=True,
            out_indices=[3]
        )

        # Modify first conv for 4 channels (RGB + Depth)
        first_conv = None
        for name, module in self.backbone.named_modules():
            if isinstance(module, nn.Conv2d) and module.in_channels == 3:
                first_conv = (name, module)
                break

        if first_conv:
            name, old_conv = first_conv
            new_conv = nn.Conv2d(4, old_conv.out_channels,
                                old_conv.kernel_size, old_conv.stride, old_conv.padding)
            parts = name.split('.')
            parent = self.backbone
            for part in parts[:-1]:
                parent = getattr(parent, part)
            setattr(parent, parts[-1], new_conv)

        # EXACTLY same as training
        self.spatial_attention = SpatialAttentionModule(num_masks=4, feature_size=12)
        self.pool = nn.AdaptiveAvgPool2d(1)

        # EXACTLY same head as training: 512->128->5, GELU, NO softplus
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
        features = self.backbone(images)[0]  # (B, 1024, 12, 12)
        attention = self.spatial_attention(masks)  # (B, 1, 12, 12)
        features = features * attention
        pooled = self.pool(features)
        output = self.head(pooled)
        return output  # NO softplus!

# ==================== PREPROCESSING (EXACTLY SAME AS TRAINING) ====================
MEAN_RGB = np.array([0.485, 0.456, 0.406])
STD_RGB = np.array([0.229, 0.224, 0.225])

def preprocess_image(image_np, depth):
    """Preprocess 4-channel image - EXACTLY same as training."""
    # Normalize RGB (same as training)
    img = image_np.astype(np.float32) / 255.0
    img = (img - MEAN_RGB) / STD_RGB

    # Depth already normalized to [0, 1], add channel dim
    depth = depth[np.newaxis, :, :]  # (1, H, W)

    # Stack RGB + Depth = 4 channels
    img_4ch = np.concatenate([np.transpose(img, (2, 0, 1)), depth], axis=0).astype(np.float32)

    return torch.tensor(img_4ch)

# ==================== LOAD MODELS ====================
print("\n=== Loading trained models ===")
models = []
for fold in range(5):
    model = SAM3AttentionDA3Model()
    weight_path = WEIGHTS_DIR / f"sam3_attention_da3_fold{fold}.pth"
    state_dict = torch.load(weight_path, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model = model.to(DEVICE)
    model.eval()
    models.append(model)
    print(f"  Loaded fold {fold}")

# ==================== INFERENCE ====================
print("\n=== Running inference ===")
test_df = pd.read_csv(DATA_DIR / "test.csv")
unique_images = test_df["image_path"].unique().tolist()
print(f"Test images: {len(unique_images)}")

# Pre-compute masks and depth for test images
print("Pre-computing SAM3 masks and DA3 depth...")
masks_cache = {}
depth_cache = {}

for img_path in tqdm(unique_images):
    full_path = DATA_DIR / img_path
    img = cv2.imread(str(full_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

    # SAM3 masks
    masks = get_sam3_masks(img)
    stacked = np.stack([
        masks['grass'], masks['clover'], masks['dead'], masks['plant']
    ], axis=0).astype(np.float32)
    masks_cache[img_path] = stacked

    # DA3 depth
    depth_cache[img_path] = get_depth_map(img)

# Free foundation models
del sam3_model, sam3_processor, da3_model
gc.collect()
torch.cuda.empty_cache()
print("Foundation models freed!")

# Run inference with ensemble
image_predictions = {}

with torch.no_grad():
    for img_path in tqdm(unique_images, desc="Predicting"):
        full_path = DATA_DIR / img_path
        img = cv2.imread(str(full_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

        # Get cached features
        masks = masks_cache[img_path]
        depth = depth_cache[img_path]

        # Preprocess
        img_tensor = preprocess_image(img, depth).unsqueeze(0).to(DEVICE)
        masks_tensor = torch.tensor(masks).unsqueeze(0).to(DEVICE)

        # Ensemble predictions from all 5 folds
        fold_preds = []
        for model in models:
            pred = model(img_tensor, masks_tensor).cpu().numpy()[0]
            fold_preds.append(pred)

        # Average predictions
        avg_pred = np.mean(fold_preds, axis=0)
        avg_pred = np.clip(avg_pred, 0, None)  # Ensure non-negative

        # Store: [Green, Dead, Clover, GDM, Total]
        image_predictions[img_path] = {
            "Dry_Green_g": float(avg_pred[0]),
            "Dry_Dead_g": float(avg_pred[1]),
            "Dry_Clover_g": float(avg_pred[2]),
            "GDM_g": float(avg_pred[3]),
            "Dry_Total_g": float(avg_pred[4]),
        }

# ==================== CREATE SUBMISSION ====================
print("\n=== Creating submission ===")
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
print(submission_df.head(20))
