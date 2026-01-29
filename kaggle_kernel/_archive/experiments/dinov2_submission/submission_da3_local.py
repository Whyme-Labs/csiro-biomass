"""
Kaggle Submission: DA3 Depth + Vegetation Indices + RGB
Uses local DA3 package (bundled in dataset) for offline inference
"""

import subprocess
import sys

# Dataset paths
DA3_PACKAGE = "/kaggle/input/da3-full-package"

# Install missing DA3 dependencies from bundled wheels (offline)
print("Installing DA3 dependencies from bundled wheels...")
import glob
DEPS_DIR = f"{DA3_PACKAGE}/deps"
wheels = glob.glob(f"{DEPS_DIR}/*.whl")
for whl in wheels:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", whl], check=False)
print(f"Installed {len(wheels)} packages from bundled wheels!")

# Mock missing modules before importing DA3 (we don't need export utilities)
from types import ModuleType
mock_mods = ['pycolmap', 'gsplat', 'gsplat.rendering', 'gsplat.project_gaussians',
             'gsplat.cuda_lib', 'open3d', 'evo', 'evo.core', 'evo.core.trajectory',
             'evo.tools', 'evo.tools.file_interface', 'gradio']
for mock_mod in mock_mods:
    if mock_mod not in sys.modules:
        m = ModuleType(mock_mod)
        # Add placeholder class for PosePath3D
        if mock_mod == 'evo.core.trajectory':
            m.PosePath3D = type('PosePath3D', (), {})
        sys.modules[mock_mod] = m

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

# Add DA3 code to path
sys.path.insert(0, f"{DA3_PACKAGE}/da3_code/src")

# Kaggle paths
DATA_DIR = Path("/kaggle/input/csiro-biomass")
WEIGHTS_DIR = Path(DA3_PACKAGE)
DA3_WEIGHTS = Path(f"{DA3_PACKAGE}/da3_weights")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGE_SIZE = 384  # MUST match training exactly!

# Normalization constants - MUST match training!
MEAN = np.array([0.485, 0.456, 0.406, 0.5, 0.5, 0.5, 0.5])
STD = np.array([0.229, 0.224, 0.225, 0.25, 0.25, 0.25, 0.25])

# Target columns
TARGET_COLS = ['Dry_Green_g', 'Dry_Dead_g', 'Dry_Clover_g']
ALL_TARGETS = ['Dry_Green_g', 'Dry_Dead_g', 'Dry_Clover_g', 'Dry_Total_g', 'GDM_g']

print(f"Device: {DEVICE}")
print(f"Loading Depth Anything 3 from local package...")

# Import and load DA3
from depth_anything_3.api import DepthAnything3
da3_model = DepthAnything3.from_pretrained(str(DA3_WEIGHTS))
da3_model = da3_model.to(device=DEVICE)
da3_model.eval()
print("DA3 model loaded!")


def get_depth_map(image_np):
    """Get depth estimation from DA3 - MUST MATCH TRAINING."""
    pil_image = Image.fromarray(image_np)

    with torch.no_grad():
        prediction = da3_model.inference([pil_image])
        depth = prediction.depth[0]

        if isinstance(depth, torch.Tensor):
            depth = depth.cpu().numpy()

        # Resize to IMAGE_SIZE
        depth = cv2.resize(depth, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)

        # Normalize to [0, 1]
        depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)

    return depth.astype(np.float32)


def compute_veg_indices(image_np):
    """Compute vegetation indices - MUST MATCH TRAINING EXACTLY."""
    img_float = image_np.astype(np.float32) / 255.0
    R = img_float[:, :, 0]
    G = img_float[:, :, 1]
    B = img_float[:, :, 2]
    eps = 1e-6

    # ExG - Excess Green
    exg = np.clip((2*G - R - B + 1) / 2, 0, 1)

    # VARI - Visible Atmospherically Resistant Index
    vari = np.clip(((G - R) / (G + R - B + eps) + 1) / 2, 0, 1)

    # GLI - Green Leaf Index
    gli = np.clip(((2*G - R - B) / (2*G + R + B + eps) + 1) / 2, 0, 1)

    return np.stack([exg, vari, gli], axis=-1)


def load_and_preprocess(image_path):
    """Load image and compute all 7 channels."""
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Failed to load: {image_path}")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

    # Get depth and vegetation indices
    depth_map = get_depth_map(img)
    veg_indices = compute_veg_indices(img)

    # Combine: RGB (3) + VegIdx (3) + Depth (1) = 7 channels
    rgb = img.astype(np.float32) / 255.0
    combined = np.concatenate([rgb, veg_indices, depth_map[:, :, None]], axis=-1)

    # Apply normalization - MUST match training!
    combined = (combined - MEAN) / STD

    # To tensor [C, H, W]
    tensor = torch.from_numpy(combined).permute(2, 0, 1).float()

    return tensor


class DepthBiomassModel(nn.Module):
    """ConvNeXt-Base with 7-channel input - MUST MATCH TRAINING."""

    def __init__(self, num_targets=3, in_channels=7):
        super().__init__()

        self.backbone = timm.create_model(
            "convnext_base.fb_in22k_ft_in1k",
            pretrained=False,
            num_classes=0,
            global_pool="avg"
        )

        # Dynamically find and modify first Conv2d for 7 channels
        first_conv = None
        for name, module in self.backbone.named_modules():
            if isinstance(module, nn.Conv2d) and module.in_channels == 3:
                first_conv = (name, module)
                break

        if first_conv:
            name, old_conv = first_conv
            new_conv = nn.Conv2d(in_channels, old_conv.out_channels,
                                old_conv.kernel_size, old_conv.stride, old_conv.padding)
            nn.init.zeros_(new_conv.weight)
            if old_conv.bias is not None:
                new_conv.bias = nn.Parameter(old_conv.bias.clone())

            parts = name.split('.')
            parent = self.backbone
            for part in parts[:-1]:
                parent = getattr(parent, part)
            setattr(parent, parts[-1], new_conv)

        feat_dim = 1024  # ConvNeXt-Base
        self.head = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(feat_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_targets)
        )

    def forward(self, x):
        features = self.backbone(x)
        output = self.head(features)
        return F.softplus(output)  # MUST match training!


def main():
    print("\n=== Loading Test Data ===")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    print(f"Test samples: {len(test_df)}")

    test_images = test_df["image_path"].unique().tolist()
    print(f"Unique test images: {len(test_images)}")

    # Load model
    print("\n=== Loading Model ===")
    model = DepthBiomassModel(num_targets=3, in_channels=7)
    checkpoint = torch.load(WEIGHTS_DIR / "depth_biomass_final.pth", map_location=DEVICE, weights_only=False)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        weights = checkpoint["model_state_dict"]
    else:
        weights = checkpoint
    model.load_state_dict(weights)
    model = model.to(DEVICE)
    model.eval()
    print("Model loaded!")

    # Generate predictions
    print("\n=== Generating Predictions ===")
    image_predictions = {}

    for img_path in tqdm(test_images, desc="Predicting"):
        full_path = DATA_DIR / img_path

        try:
            tensor = load_and_preprocess(full_path)
            tensor = tensor.unsqueeze(0).to(DEVICE)

            with torch.no_grad():
                pred = model(tensor).cpu().numpy()[0]

            pred = np.maximum(pred, 0)

            pred_green = pred[0]
            pred_dead = pred[1]
            pred_clover = pred[2]
            pred_total = pred_green + pred_dead + pred_clover
            pred_gdm = pred_green + pred_clover

            image_predictions[img_path] = {
                'Dry_Green_g': float(pred_green),
                'Dry_Dead_g': float(pred_dead),
                'Dry_Clover_g': float(pred_clover),
                'Dry_Total_g': float(pred_total),
                'GDM_g': float(pred_gdm),
            }

        except Exception as e:
            print(f"Error processing {img_path}: {e}")
            image_predictions[img_path] = {t: 40.0 for t in ALL_TARGETS}

    # Create submission
    print("\n=== Creating Submission ===")
    submission = []
    for _, row in test_df.iterrows():
        sample_id = row["sample_id"]
        img_path = row["image_path"]
        target_name = row["target_name"]

        pred_value = image_predictions.get(img_path, {}).get(target_name, 40.0)
        submission.append({"sample_id": sample_id, "target": pred_value})

    submission_df = pd.DataFrame(submission)
    submission_df.to_csv("submission.csv", index=False)

    print(f"\nSubmission saved: {len(submission_df)} rows")
    print(submission_df.head(10))

    print("\n=== Prediction Summary ===")
    for target in ALL_TARGETS:
        vals = [v[target] for v in image_predictions.values()]
        print(f"{target}: mean={np.mean(vals):.2f}, std={np.std(vals):.2f}")


if __name__ == "__main__":
    main()
