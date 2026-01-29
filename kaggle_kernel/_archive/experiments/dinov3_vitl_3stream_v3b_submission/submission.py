"""
DINOv3 ViT-L 3-Stream V3b Enhanced - Kaggle Submission
=======================================================
Frozen backbone + Enhanced head with:
- Learnable layer weighting for intermediate layers [5, 11, 17, 23]
- Spatial self-attention on patch tokens
- Deeper projection head

CV: 0.7756
"""

import os
import sys
import subprocess

# Install custom transformers wheel for DINOv3 support (MUST be before importing transformers!)
IS_KAGGLE = os.path.exists("/kaggle")
if IS_KAGGLE:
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
        'tokenizers-0.22.0-cp39-abi3-manylinux_2_17_x86_64.manylinux2014_x86_64.whl',
        'transformers-5.0.0.dev0-py3-none-any.whl',
    ]

    for wheel in wheels_to_install:
        wheel_path = f'{WHEEL_DIR}/{wheel}'
        if os.path.exists(wheel_path):
            subprocess.run([sys.executable, '-m', 'pip', 'install', wheel_path,
                          '--target', CUSTOM_LIB, '--no-deps', '-q'], check=True)
            print(f"Installed {wheel.split('-')[0]}")

    # Add custom location to the FRONT of sys.path so it takes priority
    sys.path.insert(0, CUSTOM_LIB)

# Set offline mode for HuggingFace
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
import gc
import warnings
warnings.filterwarnings("ignore")

# Paths
DATA_DIR = Path("/kaggle/input/csiro-biomass")
WEIGHTS_DIR = Path("/kaggle/input/dinov3-vitl-3stream-v3b-weights")

# DINOv3 model path (uploaded as dataset)
KAGGLE_MODEL_PATH = "/kaggle/input/dinov3-vitl16-model"

# CONFIG - must match training exactly
CONFIG = {
    "img_size": 576,
    "n_targets": 3,
    "hidden_dim": 512,
    "proj_dim": 256,
    "intermediate_dim": 1024,
    "patch_hidden": 128,
    "dropout": 0.1,
    "token_dropout": 0.3,
    "model_name": KAGGLE_MODEL_PATH,  # Use Kaggle Models path for offline mode
    "num_register_tokens": 4,
    "intermediate_layers": [5, 11, 17, 23],
    "num_attn_heads": 4,
    "attn_dropout": 0.1,
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# Print versions for debugging
import transformers
print(f"Transformers version: {transformers.__version__}")
print(f"PyTorch version: {torch.__version__}")

# Debug: list all inputs
print("\n=== DEBUG: Available inputs ===")
input_dir = Path("/kaggle/input")
if input_dir.exists():
    for item in sorted(input_dir.iterdir()):
        print(f"  {item.name}/")
        if item.is_dir():
            for subitem in sorted(list(item.iterdir())[:10]):
                print(f"    {subitem.name}")
print("=== END DEBUG ===\n")


class DINOv3EnhancedHead(nn.Module):
    """
    DINOv3 ViT-L 3-stream with FROZEN backbone and enhanced head.
    Architecture must match training exactly.
    """
    def __init__(self, model_name, n_targets=3, hidden_dim=512, proj_dim=256,
                 intermediate_dim=1024, patch_hidden=128, dropout=0.1,
                 token_dropout=0.3, num_register_tokens=4,
                 intermediate_layers=[5, 11, 17, 23],
                 num_attn_heads=4, attn_dropout=0.1):
        super().__init__()

        from transformers import AutoModel
        print(f"Loading DINOv3 from {model_name}...")

        # Load DINOv3 from local files
        self.backbone = AutoModel.from_pretrained(
            model_name,
            torch_dtype=torch.float32,
            output_hidden_states=True,
            local_files_only=True,
        )
        self.embed_dim = self.backbone.config.hidden_size
        self.n_targets = n_targets
        self.token_dropout = token_dropout
        self.num_register_tokens = num_register_tokens
        self.tokens_to_skip = 1 + num_register_tokens
        self.intermediate_layers = intermediate_layers
        self.num_layers = len(intermediate_layers)

        print(f"DINOv3 embed_dim: {self.embed_dim}")
        print(f"Intermediate layers: {intermediate_layers}")

        # FREEZE entire backbone
        for param in self.backbone.parameters():
            param.requires_grad = False

        # ============================================
        # LEARNABLE LAYER WEIGHTING
        # ============================================
        self.layer_weights = nn.Parameter(torch.ones(self.num_layers) / self.num_layers)

        # ============================================
        # DEEPER PROJECTION HEAD
        # ============================================
        self.deep_proj = nn.Sequential(
            nn.LayerNorm(self.embed_dim),
            nn.Linear(self.embed_dim, intermediate_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(intermediate_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, proj_dim),
        )

        # ============================================
        # SPATIAL SELF-ATTENTION
        # ============================================
        self.spatial_attn = nn.MultiheadAttention(
            embed_dim=proj_dim,
            num_heads=num_attn_heads,
            dropout=attn_dropout,
            batch_first=True
        )
        self.attn_norm = nn.LayerNorm(proj_dim)

        # ============================================
        # DENSITY HEAD
        # ============================================
        self.density_head = nn.Sequential(
            nn.Linear(proj_dim, patch_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(patch_hidden, n_targets),
            nn.Softplus()
        )

        # Pooled dim: CLS + avg + saliency = 3 * proj_dim
        pooled_dim = proj_dim * 3

        # ============================================
        # HETEROSCEDASTIC HEADS
        # ============================================
        self.mean_head = nn.Sequential(
            nn.Linear(pooled_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_targets)
        )

        self.logvar_head = nn.Sequential(
            nn.Linear(pooled_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_targets)
        )

    def _extract_features(self, pixel_values, debug=False):
        """Extract features with learnable layer weighting and spatial attention."""
        outputs = self.backbone(pixel_values=pixel_values, output_hidden_states=True)
        hidden_states = outputs.hidden_states

        if debug:
            print(f"  hidden_states type: {type(hidden_states)}")
            print(f"  hidden_states length: {len(hidden_states)}")
            print(f"  hidden_states[0] shape: {hidden_states[0].shape}")
            print(f"  Expected: 1 CLS + {self.num_register_tokens} registers + patches")
            print(f"  Accessing layers: {self.intermediate_layers} -> indices {[l+1 for l in self.intermediate_layers]}")

        # LEARNABLE LAYER WEIGHTING
        weights = F.softmax(self.layer_weights, dim=0)

        weighted_features = None
        for i, layer_idx in enumerate(self.intermediate_layers):
            layer_output = hidden_states[layer_idx + 1]  # +1 because [0] is embeddings
            if weighted_features is None:
                weighted_features = weights[i] * layer_output
            else:
                weighted_features = weighted_features + weights[i] * layer_output

        # Extract CLS and patches
        cls_token = weighted_features[:, 0]
        patch_tokens = weighted_features[:, self.tokens_to_skip:]

        # DEEP PROJECTION
        patch_proj = self.deep_proj(patch_tokens)
        cls_proj = self.deep_proj(cls_token)

        # SPATIAL SELF-ATTENTION
        attended_patches, _ = self.spatial_attn(patch_proj, patch_proj, patch_proj)
        patch_proj = self.attn_norm(patch_proj + attended_patches)

        # SALIENCY-BASED POOLING
        patch_norms = patch_proj.norm(dim=-1)
        patch_norms = patch_norms.clamp_min(1e-9)
        saliency_weights = patch_norms / patch_norms.sum(dim=-1, keepdim=True)

        avg_pool = patch_proj.mean(dim=1)
        saliency_pool = torch.einsum('bn,bnd->bd', saliency_weights, patch_proj)

        pooled = torch.cat([cls_proj, avg_pool, saliency_pool], dim=1)

        return pooled, patch_proj, saliency_weights

    def forward(self, left_img, center_img, right_img, training=False, debug=False):
        """Forward pass for left, center, and right crops."""
        # Extract features for all three crops
        pooled_left, patches_left, saliency_left = self._extract_features(left_img, debug=debug)
        pooled_center, patches_center, saliency_center = self._extract_features(center_img)
        pooled_right, patches_right, saliency_right = self._extract_features(right_img)

        # Per-patch density predictions
        density_left = self.density_head(patches_left)
        density_center = self.density_head(patches_center)
        density_right = self.density_head(patches_right)

        # No token dropout during inference
        sal_left = saliency_left
        sal_center = saliency_center
        sal_right = saliency_right

        # Patch predictions
        patch_pred_left = torch.einsum('bn,bnt->bt', sal_left, density_left)
        patch_pred_center = torch.einsum('bn,bnt->bt', sal_center, density_center)
        patch_pred_right = torch.einsum('bn,bnt->bt', sal_right, density_right)

        # Heteroscedastic predictions
        mu_left = self.mean_head(pooled_left)
        mu_center = self.mean_head(pooled_center)
        mu_right = self.mean_head(pooled_right)

        logvar_left = torch.clamp(self.logvar_head(pooled_left), -6, 3)
        logvar_center = torch.clamp(self.logvar_head(pooled_center), -6, 3)
        logvar_right = torch.clamp(self.logvar_head(pooled_right), -6, 3)

        # Variance-weighted fusion
        w_left = torch.exp(-logvar_left)
        w_center = torch.exp(-logvar_center)
        w_right = torch.exp(-logvar_right)
        w_sum = w_left + w_center + w_right + 1e-6

        mu_fused = (w_left * mu_left + w_center * mu_center + w_right * mu_right) / w_sum
        patch_pred_fused = (w_left * patch_pred_left + w_center * patch_pred_center + w_right * patch_pred_right) / w_sum

        final_pred = (mu_fused + patch_pred_fused) / 2

        return final_pred


def preprocess_image(img_path, img_size=576):
    """Load and preprocess image into 3 crops."""
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
    H, W = img.shape[:2]

    # 3-stream cropping
    if W >= 2 * H:
        crop_size = H
        left_crop = img[:, :crop_size, :]
        center_start = (W - crop_size) // 2
        center_crop = img[:, center_start:center_start + crop_size, :]
        right_crop = img[:, W - crop_size:, :]
    else:
        left_crop = img
        center_crop = img
        right_crop = img

    def process_crop(crop):
        crop = cv2.resize(crop, (img_size, img_size))
        crop = (crop.astype(np.float32) / 255.0 - mean) / std
        crop = torch.from_numpy(crop).permute(2, 0, 1).float()
        return crop

    return process_crop(left_crop), process_crop(center_crop), process_crop(right_crop)


def main():
    print("=" * 60)
    print("DINOv3 ViT-L 3-Stream V3b ENHANCED Submission")
    print("=" * 60)
    print(f"Image size: {CONFIG['img_size']}")
    print(f"Intermediate layers: {CONFIG['intermediate_layers']}")

    # Load test data
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    test_images = test_df["image_path"].unique().tolist()
    print(f"Test images: {len(test_images)}")

    # Target mapping
    target_cols = ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]
    target_to_idx = {t: i for i, t in enumerate(target_cols)}

    # Collect predictions from all folds
    all_predictions = {img: [] for img in test_images}

    n_folds = 5
    for fold in range(n_folds):
        print(f"\n{'='*40}")
        print(f"FOLD {fold}")
        print(f"{'='*40}")

        # Load model
        model = DINOv3EnhancedHead(
            model_name=CONFIG["model_name"],
            n_targets=CONFIG["n_targets"],
            hidden_dim=CONFIG["hidden_dim"],
            proj_dim=CONFIG["proj_dim"],
            intermediate_dim=CONFIG["intermediate_dim"],
            patch_hidden=CONFIG["patch_hidden"],
            dropout=CONFIG["dropout"],
            token_dropout=CONFIG["token_dropout"],
            num_register_tokens=CONFIG["num_register_tokens"],
            intermediate_layers=CONFIG["intermediate_layers"],
            num_attn_heads=CONFIG["num_attn_heads"],
            attn_dropout=CONFIG["attn_dropout"],
        )

        # Load weights
        weights_path = WEIGHTS_DIR / f"dinov3_vitl_3stream_v3b_enhanced_fold{fold}.pth"
        state_dict = torch.load(weights_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state_dict)
        print(f"Loaded weights from {weights_path}")

        # Print learned layer weights
        layer_weights = F.softmax(model.layer_weights, dim=0).detach().numpy()
        print(f"Learned layer weights: {layer_weights}")

        model = model.to(device)
        model.eval()

        # Inference
        first_image = True
        with torch.no_grad():
            for img_path in tqdm(test_images, desc=f"Fold {fold}"):
                left, center, right = preprocess_image(DATA_DIR / img_path, CONFIG["img_size"])

                left = left.unsqueeze(0).to(device)
                center = center.unsqueeze(0).to(device)
                right = right.unsqueeze(0).to(device)

                # Debug first image of fold 0
                do_debug = first_image and fold == 0
                pred = model(left, center, right, training=False, debug=do_debug)
                pred = pred.cpu().numpy()[0]

                # CLIP to non-negative (like training evaluation does!)
                pred = np.clip(pred, 0, None)

                if do_debug:
                    print(f"  First image predictions: {pred}")
                    first_image = False

                all_predictions[img_path].append(pred)

        # Clear GPU memory
        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Average predictions across folds
    print("\nAveraging predictions across folds...")
    image_predictions = {}
    neg_count = 0
    for img_path in test_images:
        preds = np.array(all_predictions[img_path])  # Shape: (n_folds, 3)
        avg_pred = preds.mean(axis=0)

        # Check if any predictions are negative (before clipping which was done per-fold)
        if np.any(avg_pred < 0):
            neg_count += 1

        image_predictions[img_path] = {
            "Dry_Clover_g": float(max(0, avg_pred[0])),  # Extra safety clip
            "Dry_Dead_g": float(max(0, avg_pred[1])),
            "Dry_Green_g": float(max(0, avg_pred[2])),
            "Dry_Total_g": float(max(0, avg_pred[0]) + max(0, avg_pred[1]) + max(0, avg_pred[2])),
            "GDM_g": float(max(0, avg_pred[0]) + max(0, avg_pred[2])),  # Clover + Green
        }

    print(f"Images with any negative prediction (before clip): {neg_count}/{len(test_images)}")

    # Create submission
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
    print(submission_df.head(10))

    # Statistics
    print("\nPrediction statistics:")
    for col in ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g", "Dry_Total_g", "GDM_g"]:
        vals = [image_predictions[img][col] for img in test_images]
        print(f"  {col}: mean={np.mean(vals):.2f}, std={np.std(vals):.2f}, min={np.min(vals):.2f}, max={np.max(vals):.2f}")


if __name__ == "__main__":
    main()
