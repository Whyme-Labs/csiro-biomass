"""
DINOv3 V5 with Test-Time Training (MEMO-style)
===============================================
Adapts the model to each test image using self-supervised consistency loss.

For each test image:
1. Create K augmented views (flips, crops, color jitter)
2. Minimize variance of predictions across views (consistency)
3. Only update LayerNorm parameters (safe, prevents catastrophic forgetting)
4. Make final prediction with adapted model

Reference: MEMO (Marginal Entropy Minimization with One test point)
Adapted for regression: minimize prediction variance instead of entropy.
"""

import os
import sys
import subprocess
import copy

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
import warnings
warnings.filterwarnings("ignore")

# ============================================================================
# PATHS & CONFIG
# ============================================================================
DATA_DIR = Path("/kaggle/input/csiro-biomass")
WEIGHTS_DIR = Path("/kaggle/input/dinov3-vitl-3stream-v5-weights")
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

# TTT config - reduced for memory
TTT_CONFIG = {
    "n_views": 4,           # Number of augmented views (reduced from 8)
    "n_steps": 2,           # Gradient steps per image (reduced from 3)
    "lr": 5e-5,             # Learning rate for adaptation (reduced)
    "adapt_layernorm": True,  # Only adapt LayerNorm parameters
    "reset_per_image": True,  # Reset to original weights after each image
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


# ============================================================================
# AUGMENTATION FOR TTT
# ============================================================================
def create_augmented_views(img, n_views, img_size):
    """
    Create multiple augmented views of an image for TTT.
    Returns list of (left, center, right) tuples.
    """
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
            brightness = np.random.uniform(0.9, 1.1)
            aug_img = np.clip(aug_img * brightness, 0, 255).astype(np.uint8)

        # Slight crop variation
        crop_jitter = int(H * 0.02 * (i // 4))  # 0-2% jitter

        # Extract 3 crops
        if W >= 2 * H:
            crop_size = H - crop_jitter * 2
            y_start = crop_jitter
            y_end = H - crop_jitter

            # Left crop
            left_crop = aug_img[y_start:y_end, crop_jitter:crop_jitter + crop_size, :]
            # Center crop
            center_start = (W - crop_size) // 2
            center_crop = aug_img[y_start:y_end, center_start:center_start + crop_size, :]
            # Right crop
            right_crop = aug_img[y_start:y_end, W - crop_size - crop_jitter:W - crop_jitter, :]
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


def get_trainable_params(model, adapt_layernorm=True):
    """Get parameters to adapt during TTT."""
    params = []

    if adapt_layernorm:
        # Only adapt LayerNorm parameters (safest)
        for name, param in model.named_parameters():
            if 'layernorm' in name.lower() or 'layer_norm' in name.lower() or 'norm' in name.lower():
                param.requires_grad = True
                params.append(param)
            else:
                param.requires_grad = False
    else:
        # Adapt all parameters (more risky)
        for param in model.parameters():
            param.requires_grad = True
            params.append(param)

    return params


def ttt_adapt(model, views, optimizer, n_steps):
    """
    Test-time training: adapt model to be consistent across views.
    Memory-efficient: process views sequentially, accumulate gradients.
    """
    model.train()
    final_loss = 0.0

    for step in range(n_steps):
        optimizer.zero_grad()

        # First pass: collect predictions (no grad to save memory)
        all_preds_detached = []
        with torch.no_grad():
            for left, center, right in views:
                left = left.unsqueeze(0).to(device)
                center = center.unsqueeze(0).to(device)
                right = right.unsqueeze(0).to(device)
                pred = model(left, center, right)
                all_preds_detached.append(pred.detach())

                # Clear intermediate tensors
                del left, center, right
                torch.cuda.empty_cache()

        # Compute target (mean of predictions)
        preds_stack = torch.cat(all_preds_detached, dim=0)
        target_pred = preds_stack.mean(dim=0, keepdim=True).detach()

        # Second pass: compute loss and gradients one view at a time
        total_loss = 0.0
        for left, center, right in views:
            left = left.unsqueeze(0).to(device)
            center = center.unsqueeze(0).to(device)
            right = right.unsqueeze(0).to(device)

            pred = model(left, center, right)

            # Consistency loss: push toward mean
            view_loss = ((pred - target_pred) ** 2).mean()
            view_loss.backward()
            total_loss += view_loss.item()

            # Clear memory
            del left, center, right, pred
            torch.cuda.empty_cache()

        optimizer.step()
        final_loss = total_loss / len(views)

    model.eval()
    return final_loss


# ============================================================================
# MAIN
# ============================================================================
def main():
    print("=" * 60)
    print("DINOv3 V5 with Test-Time Training (MEMO-style)")
    print("=" * 60)

    # Load test data
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    test_images = test_df["image_path"].unique().tolist()
    print(f"Test images: {len(test_images)}")

    # Collect predictions from all folds
    all_predictions = {img: [] for img in test_images}

    n_folds = 5
    for fold in range(n_folds):
        print(f"\n{'='*40}")
        print(f"FOLD {fold}")
        print(f"{'='*40}")

        # Load model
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

        weights_path = WEIGHTS_DIR / f"dinov3_vitl_3stream_v5_finetuned_fold{fold}.pth"
        original_state_dict = torch.load(weights_path, map_location="cpu", weights_only=False)
        model.load_state_dict(original_state_dict)
        print(f"Loaded weights from {weights_path}")

        model = model.to(device)

        # Count trainable params for TTT
        trainable_params = get_trainable_params(model, TTT_CONFIG["adapt_layernorm"])
        print(f"TTT trainable params: {sum(p.numel() for p in trainable_params):,}")

        # Inference with TTT
        for img_idx, img_path in enumerate(tqdm(test_images, desc=f"Fold {fold}")):
            # Reset model to original weights for each image
            if TTT_CONFIG["reset_per_image"]:
                model.load_state_dict(original_state_dict)
                model = model.to(device)
                trainable_params = get_trainable_params(model, TTT_CONFIG["adapt_layernorm"])

            # Load image
            full_path = DATA_DIR / img_path
            img = cv2.cvtColor(cv2.imread(str(full_path)), cv2.COLOR_BGR2RGB)

            # Create augmented views
            views = create_augmented_views(img, TTT_CONFIG["n_views"], CONFIG["img_size"])

            # TTT adaptation
            optimizer = torch.optim.Adam(trainable_params, lr=TTT_CONFIG["lr"])
            ttt_loss = ttt_adapt(model, views, optimizer, TTT_CONFIG["n_steps"])

            # Final prediction (use original view, not augmented)
            model.eval()
            with torch.no_grad():
                # Use the first view (original, no augmentation)
                left, center, right = views[0]
                left = left.unsqueeze(0).to(device)
                center = center.unsqueeze(0).to(device)
                right = right.unsqueeze(0).to(device)

                pred = model(left, center, right)
                pred = np.clip(pred.cpu().numpy()[0], 0, None)

            if img_idx == 0:
                print(f"  First image TTT loss: {ttt_loss:.4f}, pred: {pred}")

            all_predictions[img_path].append(pred)

            # Aggressive memory cleanup
            del views, optimizer
            gc.collect()
            torch.cuda.empty_cache()

        # Clear GPU memory
        del model, original_state_dict
        gc.collect()
        torch.cuda.empty_cache()

    # Average predictions across folds
    print("\nAveraging predictions across folds...")
    image_predictions = {}
    for img_path in test_images:
        preds = np.array(all_predictions[img_path])
        avg_pred = preds.mean(axis=0)

        image_predictions[img_path] = {
            "Dry_Clover_g": float(max(0, avg_pred[0])),
            "Dry_Dead_g": float(max(0, avg_pred[1])),
            "Dry_Green_g": float(max(0, avg_pred[2])),
            "Dry_Total_g": float(max(0, avg_pred[0]) + max(0, avg_pred[1]) + max(0, avg_pred[2])),
            "GDM_g": float(max(0, avg_pred[0]) + max(0, avg_pred[2])),
        }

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
