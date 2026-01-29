"""
DINOv3 V5 Full-Data + Head-Only TTT
===================================
- Single model trained on full data (no validation split)
- TTT adapts ONLY the final head layers (very fast!)
- Backbone stays frozen during TTT (no 304M param gradients)

This should be much faster than previous TTT that adapted LayerNorm.
"""

import os
import sys
import subprocess

# ============================================================================
# Install DINOv3 dependencies
# ============================================================================
IS_KAGGLE = os.path.exists("/kaggle")
if IS_KAGGLE:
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
            subprocess.run([sys.executable, '-m', 'pip', 'install', wheel_path,
                          '--target', CUSTOM_LIB, '--no-deps', '-q'], check=True)

    sys.path.insert(0, CUSTOM_LIB)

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
import copy
import warnings
warnings.filterwarnings("ignore")

# ============================================================================
# PATHS & CONFIG
# ============================================================================
DATA_DIR = Path("/kaggle/input/csiro-biomass")
WEIGHTS_DIR = Path("/kaggle/input/dinov3-v5-fulldata-weights")
DINOV3_MODEL_PATH = "/kaggle/input/dinov3-vitl16-model"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# Model config
CONFIG = {
    "img_size": 576,
    "n_targets": 3,
    "hidden_dim": 512,
    "proj_dim": 256,
    "dropout": 0.1,
    "model_name": DINOV3_MODEL_PATH,
    "num_register_tokens": 4,
    "num_query_tokens": 4,
    "num_attn_heads": 4,
    "attn_dropout": 0.1,
    "gate_temp": 1.0,
}

# TTT config - HEAD ONLY adaptation (much faster!)
TTT_CONFIG = {
    "n_views": 4,           # Number of augmented views
    "n_steps": 3,           # Gradient steps per image
    "lr": 1e-3,             # Higher LR since we're only adapting small head
    "adapt_head_only": True,  # KEY: Only adapt final head layers
}

print(f"TTT Config: {TTT_CONFIG}")


# ============================================================================
# MODEL DEFINITION
# ============================================================================
class DINOv3NativeHeadFineTuned(nn.Module):
    """DINOv3 V5 with native aggregation."""
    def __init__(self, model_name, n_targets=3, hidden_dim=512, proj_dim=256,
                 dropout=0.1, num_register_tokens=4, num_query_tokens=4,
                 num_attn_heads=4, attn_dropout=0.1, gate_temp=1.0):
        super().__init__()

        from transformers import AutoModel
        self.backbone = AutoModel.from_pretrained(
            model_name,
            torch_dtype=torch.float32,
            output_hidden_states=True,
            local_files_only=True,
        )
        self.embed_dim = self.backbone.config.hidden_size
        self.n_targets = n_targets
        self.num_register_tokens = num_register_tokens
        self.gate_temp = gate_temp

        self.proj = nn.Sequential(
            nn.LayerNorm(self.embed_dim),
            nn.Linear(self.embed_dim, proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.patch_gate = nn.Sequential(
            nn.Linear(proj_dim, proj_dim // 4),
            nn.GELU(),
            nn.Linear(proj_dim // 4, 1),
        )

        self.query_tokens = nn.Parameter(torch.randn(1, num_query_tokens, proj_dim) * 0.02)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=proj_dim,
            num_heads=num_attn_heads,
            dropout=attn_dropout,
            batch_first=True
        )
        self.cross_attn_norm = nn.LayerNorm(proj_dim)

        pooled_dim = proj_dim * 4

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

    def _extract_features(self, pixel_values):
        outputs = self.backbone(pixel_values=pixel_values, output_hidden_states=True)
        hidden = outputs.last_hidden_state
        B = hidden.shape[0]
        R = self.num_register_tokens

        cls_token = hidden[:, 0]
        reg_tokens = hidden[:, 1:1+R]
        patch_tokens = hidden[:, 1+R:]

        cls_proj = self.proj(cls_token)
        reg_proj = self.proj(reg_tokens)
        patch_proj = self.proj(patch_tokens)

        reg_mean = reg_proj.mean(dim=1)

        gate_logits = self.patch_gate(patch_proj)
        gate_weights = F.softmax(gate_logits / self.gate_temp, dim=1)
        patch_attn = (gate_weights * patch_proj).sum(dim=1)

        kv_tokens = torch.cat([reg_proj, patch_proj], dim=1)
        queries = self.query_tokens.expand(B, -1, -1)
        attn_out, _ = self.cross_attn(queries, kv_tokens, kv_tokens)
        attn_out = self.cross_attn_norm(queries + attn_out)
        query_mean = attn_out.mean(dim=1)

        pooled = torch.cat([cls_proj, reg_mean, patch_attn, query_mean], dim=1)
        return pooled

    def forward(self, left_img, center_img, right_img):
        pooled_left = self._extract_features(left_img)
        pooled_center = self._extract_features(center_img)
        pooled_right = self._extract_features(right_img)

        mu_left = self.mean_head(pooled_left)
        mu_center = self.mean_head(pooled_center)
        mu_right = self.mean_head(pooled_right)

        logvar_left = torch.clamp(self.logvar_head(pooled_left), -6, 3)
        logvar_center = torch.clamp(self.logvar_head(pooled_center), -6, 3)
        logvar_right = torch.clamp(self.logvar_head(pooled_right), -6, 3)

        w_left = torch.exp(-logvar_left)
        w_center = torch.exp(-logvar_center)
        w_right = torch.exp(-logvar_right)
        w_sum = w_left + w_center + w_right + 1e-6

        mu_fused = (w_left * mu_left + w_center * mu_center + w_right * mu_right) / w_sum
        return mu_fused

    def forward_with_features(self, left_img, center_img, right_img):
        """Forward that also returns intermediate features (for caching)."""
        pooled_left = self._extract_features(left_img)
        pooled_center = self._extract_features(center_img)
        pooled_right = self._extract_features(right_img)
        return pooled_left, pooled_center, pooled_right

    def forward_from_features(self, pooled_left, pooled_center, pooled_right):
        """Forward from cached features (for fast TTT)."""
        mu_left = self.mean_head(pooled_left)
        mu_center = self.mean_head(pooled_center)
        mu_right = self.mean_head(pooled_right)

        logvar_left = torch.clamp(self.logvar_head(pooled_left), -6, 3)
        logvar_center = torch.clamp(self.logvar_head(pooled_center), -6, 3)
        logvar_right = torch.clamp(self.logvar_head(pooled_right), -6, 3)

        w_left = torch.exp(-logvar_left)
        w_center = torch.exp(-logvar_center)
        w_right = torch.exp(-logvar_right)
        w_sum = w_left + w_center + w_right + 1e-6

        mu_fused = (w_left * mu_left + w_center * mu_center + w_right * mu_right) / w_sum
        return mu_fused


# ============================================================================
# AUGMENTATION FOR TTT
# ============================================================================
def create_augmented_views(img, n_views, img_size):
    """Create multiple augmented views of an image."""
    H, W = img.shape[:2]
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    views = []

    for i in range(n_views):
        aug_img = img.copy()

        # Horizontal flip (50% chance)
        if i % 2 == 1:
            aug_img = aug_img[:, ::-1, :].copy()

        # Color jitter (subtle)
        if i >= 2:
            brightness = np.random.uniform(0.95, 1.05)
            aug_img = np.clip(aug_img * brightness, 0, 255).astype(np.uint8)

        # Extract 3 crops
        if W >= 2 * H:
            crop_size = H
            left_crop = aug_img[:, :crop_size, :]
            center_start = (W - crop_size) // 2
            center_crop = aug_img[:, center_start:center_start + crop_size, :]
            right_crop = aug_img[:, W - crop_size:, :]
        else:
            left_crop = aug_img
            center_crop = aug_img
            right_crop = aug_img

        def process_crop(crop):
            crop = cv2.resize(crop, (img_size, img_size))
            crop = (crop.astype(np.float32) / 255.0 - mean) / std
            crop = torch.from_numpy(crop).permute(2, 0, 1).float()
            return crop

        views.append((
            process_crop(left_crop),
            process_crop(center_crop),
            process_crop(right_crop)
        ))

    return views


def get_head_params(model):
    """Get only the final head parameters for TTT."""
    params = []
    for name, param in model.named_parameters():
        # Only adapt mean_head and logvar_head
        if 'mean_head' in name or 'logvar_head' in name:
            param.requires_grad = True
            params.append(param)
        else:
            param.requires_grad = False
    return params


def ttt_adapt_head_only(model, cached_features, original_head_state, n_steps, lr):
    """
    TTT with HEAD-ONLY adaptation.
    Uses cached backbone features to avoid recomputing them.
    Much faster than full TTT!
    """
    # Reset head to original weights
    for name, param in model.named_parameters():
        if 'mean_head' in name or 'logvar_head' in name:
            param.data.copy_(original_head_state[name])

    # Get head params
    head_params = get_head_params(model)
    optimizer = torch.optim.Adam(head_params, lr=lr)

    model.train()

    for step in range(n_steps):
        optimizer.zero_grad()

        # Get predictions from cached features
        all_preds = []
        for feat_left, feat_center, feat_right in cached_features:
            pred = model.forward_from_features(feat_left, feat_center, feat_right)
            all_preds.append(pred)

        # Stack predictions
        preds = torch.cat(all_preds, dim=0)

        # Consistency loss: minimize variance across views
        pred_mean = preds.mean(dim=0, keepdim=True)
        consistency_loss = ((preds - pred_mean) ** 2).mean()

        consistency_loss.backward()
        optimizer.step()

    model.eval()
    return consistency_loss.item()


# ============================================================================
# MAIN
# ============================================================================
def main():
    print("=" * 60)
    print("DINOv3 V5 Full-Data + Head-Only TTT")
    print("=" * 60)

    # Load test data
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    test_images = test_df["image_path"].unique().tolist()
    print(f"Test images: {len(test_images)}")

    # Load model
    print("\nLoading model...")
    model = DINOv3NativeHeadFineTuned(
        model_name=CONFIG["model_name"],
        n_targets=CONFIG["n_targets"],
        hidden_dim=CONFIG["hidden_dim"],
        proj_dim=CONFIG["proj_dim"],
        dropout=CONFIG["dropout"],
        num_register_tokens=CONFIG["num_register_tokens"],
        num_query_tokens=CONFIG["num_query_tokens"],
        num_attn_heads=CONFIG["num_attn_heads"],
        attn_dropout=CONFIG["attn_dropout"],
        gate_temp=CONFIG["gate_temp"],
    )

    weights_path = WEIGHTS_DIR / "dinov3_v5_fulldata.pth"
    state_dict = torch.load(weights_path, map_location="cpu", weights_only=False)
    model.load_state_dict(state_dict)
    print(f"Loaded weights from {weights_path}")

    model = model.to(device)

    # Save original head state for resetting
    original_head_state = {
        name: param.data.clone()
        for name, param in model.named_parameters()
        if 'mean_head' in name or 'logvar_head' in name
    }

    # Count head params
    head_params = get_head_params(model)
    print(f"TTT head params: {sum(p.numel() for p in head_params):,}")

    # Freeze backbone for feature extraction
    for param in model.backbone.parameters():
        param.requires_grad = False
    for param in model.proj.parameters():
        param.requires_grad = False
    for param in model.patch_gate.parameters():
        param.requires_grad = False
    model.query_tokens.requires_grad = False
    for param in model.cross_attn.parameters():
        param.requires_grad = False
    for param in model.cross_attn_norm.parameters():
        param.requires_grad = False

    # Inference with TTT
    image_predictions = {}

    for img_idx, img_path in enumerate(tqdm(test_images, desc="Inference")):
        # Load image
        full_path = DATA_DIR / img_path
        img = cv2.cvtColor(cv2.imread(str(full_path)), cv2.COLOR_BGR2RGB)

        # Create augmented views
        views = create_augmented_views(img, TTT_CONFIG["n_views"], CONFIG["img_size"])

        # Extract backbone features for all views (frozen, no grad)
        model.eval()
        cached_features = []
        with torch.no_grad():
            for left, center, right in views:
                left = left.unsqueeze(0).to(device)
                center = center.unsqueeze(0).to(device)
                right = right.unsqueeze(0).to(device)

                feat_left, feat_center, feat_right = model.forward_with_features(left, center, right)
                cached_features.append((feat_left, feat_center, feat_right))

        # TTT: adapt head only using cached features
        ttt_loss = ttt_adapt_head_only(
            model, cached_features, original_head_state,
            TTT_CONFIG["n_steps"], TTT_CONFIG["lr"]
        )

        # Final prediction using first view (original)
        model.eval()
        with torch.no_grad():
            pred = model.forward_from_features(*cached_features[0])
            pred = np.clip(pred.cpu().numpy()[0], 0, None)

        if img_idx == 0:
            print(f"  First image TTT loss: {ttt_loss:.4f}, pred: {pred}")

        # Store predictions
        clover, dead, green = pred
        image_predictions[img_path] = {
            "Dry_Clover_g": float(clover),
            "Dry_Dead_g": float(dead),
            "Dry_Green_g": float(green),
            "Dry_Total_g": float(clover + dead + green),
            "GDM_g": float(clover + green),
        }

        # Clear cache
        del cached_features, views
        gc.collect()
        torch.cuda.empty_cache()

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
        print(f"  {col}: mean={np.mean(vals):.2f}, std={np.std(vals):.2f}")


if __name__ == "__main__":
    main()
