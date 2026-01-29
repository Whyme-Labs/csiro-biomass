"""
TARGET-SPECIFIC ENSEMBLE: V5-only Clover + Ensemble Dead/Green
===============================================================
Key insight: Models disagree 2.3x on Clover (0.21 vs 0.48) but agree on Dead/Green.

Clover is SPARSE (25% of training = 0), making it harder to predict.
V5 alone = 0.72 LB, V5+V17 = 0.72 LB → V17's Clover predictions add noise.

Strategy:
- Clover: Use DINOv3 (V5) ONLY
- Dead/Green: Use V5 + V17 average (models agree)
"""

import os
import sys
import subprocess

# ============================================================================
# PART 1: Install DINOv3 dependencies (must be before any imports!)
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
            print(f"Installed {wheel.split('-')[0]}")

    sys.path.insert(0, CUSTOM_LIB)

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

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
import gc
import warnings
warnings.filterwarnings("ignore")

# ============================================================================
# PATHS
# ============================================================================
DATA_DIR = Path("/kaggle/input/csiro-biomass")

# DINOv3 V5 paths
DINOV3_WEIGHTS_DIR = Path("/kaggle/input/dinov3-vitl-3stream-v5-weights")
DINOV3_MODEL_PATH = "/kaggle/input/dinov3-vitl16-model"

# DINOv2 V17 paths
DINOV2_WEIGHTS_DIR = Path("/kaggle/input/dinov2-v17-3stream-weights")
DINOV2_BACKBONE_DIR = Path("/kaggle/input/dinov2-large-pretrained")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# ============================================================================
# DINOv3 V5 CONFIG & MODEL
# ============================================================================
DINOV3_CONFIG = {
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


class DINOv3NativeHeadFineTuned(nn.Module):
    """DINOv3 V5: Fine-tuned with native aggregation."""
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
# DINOv2 V17 CONFIG & MODEL
# ============================================================================
DINOV2_CONFIG = {
    "img_size": 518,
    "n_targets": 3,
    "hidden_dim": 512,
    "proj_dim": 256,
    "patch_hidden": 128,
    "dropout": 0.1,
    "token_dropout": 0.3,
    "unfreeze_layers": 4,
    "model_name": "vit_large_patch14_dinov2.lvd142m",
}


class DINOv2ThreeStream(nn.Module):
    """DINOv2 V17: 3-stream with variance-weighted fusion."""
    def __init__(self, model_name, n_targets=3, hidden_dim=512, proj_dim=256,
                 patch_hidden=128, dropout=0.1, token_dropout=0.3, unfreeze_layers=4):
        super().__init__()

        backbone_path = DINOV2_BACKBONE_DIR / "dinov2_vitl14_pretrain.pth"
        if backbone_path.exists():
            self.backbone = timm.create_model(model_name, pretrained=False, num_classes=0)
            state_dict = torch.load(backbone_path, map_location="cpu")
            self.backbone.load_state_dict(state_dict, strict=False)
        else:
            self.backbone = timm.create_model(model_name, pretrained=False, num_classes=0)

        self.embed_dim = self.backbone.embed_dim
        self.n_targets = n_targets
        self.token_dropout = token_dropout

        self.proj_layer = nn.Sequential(
            nn.LayerNorm(self.embed_dim),
            nn.Linear(self.embed_dim, proj_dim)
        )

        self.density_head = nn.Sequential(
            nn.Linear(proj_dim, patch_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(patch_hidden, n_targets),
            nn.Softplus()
        )

        pooled_dim = proj_dim * 3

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

    def _extract_features(self, x):
        features = self.backbone.forward_features(x)

        if hasattr(self.backbone, 'num_prefix_tokens'):
            cls_token = features[:, 0]
            patch_tokens = features[:, self.backbone.num_prefix_tokens:]
        else:
            cls_token = features[:, 0]
            patch_tokens = features[:, 1:]

        patch_norms = patch_tokens.norm(dim=-1).clamp_min(1e-9)
        saliency_weights = patch_norms / patch_norms.sum(dim=-1, keepdim=True)

        patch_proj = self.proj_layer(patch_tokens)
        cls_proj = self.proj_layer(cls_token)

        avg_pool = patch_proj.mean(dim=1)
        saliency_pool = torch.einsum('bn,bnd->bd', saliency_weights, patch_proj)

        pooled = torch.cat([cls_proj, avg_pool, saliency_pool], dim=1)
        return pooled, patch_proj, saliency_weights

    def forward(self, left_img, center_img, right_img):
        pooled_left, patches_left, saliency_left = self._extract_features(left_img)
        pooled_center, patches_center, saliency_center = self._extract_features(center_img)
        pooled_right, patches_right, saliency_right = self._extract_features(right_img)

        density_left = self.density_head(patches_left)
        density_center = self.density_head(patches_center)
        density_right = self.density_head(patches_right)

        patch_pred_left = torch.einsum('bn,bnt->bt', saliency_left, density_left)
        patch_pred_center = torch.einsum('bn,bnt->bt', saliency_center, density_center)
        patch_pred_right = torch.einsum('bn,bnt->bt', saliency_right, density_right)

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
        patch_fused = (w_left * patch_pred_left + w_center * patch_pred_center + w_right * patch_pred_right) / w_sum

        pred = (mu_fused + patch_fused) / 2
        return pred


# ============================================================================
# PREPROCESSING FUNCTIONS
# ============================================================================
def preprocess_dinov3(img_path, img_size=576):
    """Preprocess for DINOv3."""
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
    H, W = img.shape[:2]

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


def preprocess_dinov2(img_path, img_size=518):
    """Preprocess for DINOv2."""
    img = np.array(Image.open(img_path).convert("RGB"))
    h, w = img.shape[:2]
    crop_w = h

    left_crop = img[:, 0:crop_w]
    center_start = (w - crop_w) // 2
    center_crop = img[:, center_start:center_start + crop_w]
    right_crop = img[:, w - crop_w:w]

    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    def process_crop(crop):
        crop = np.array(Image.fromarray(crop).resize((img_size, img_size), Image.LANCZOS))
        crop = (crop.astype(np.float32) / 255.0 - mean) / std
        crop = torch.from_numpy(crop.transpose(2, 0, 1)).float()
        return crop

    return process_crop(left_crop), process_crop(center_crop), process_crop(right_crop)


# ============================================================================
# MAIN
# ============================================================================
def main():
    print("=" * 60)
    print("DINOv3 V5 + DINOv2 V17 ENSEMBLE")
    print("=" * 60)

    # Load test data
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    test_images = test_df["image_path"].unique().tolist()
    print(f"Test images: {len(test_images)}")

    # ========================================================================
    # STEP 1: DINOv3 V5 predictions
    # ========================================================================
    print("\n" + "=" * 40)
    print("DINOV3 V5 INFERENCE")
    print("=" * 40)

    dinov3_all_preds = {img: [] for img in test_images}

    for fold in range(5):
        print(f"\n--- DINOv3 Fold {fold} ---")

        model = DINOv3NativeHeadFineTuned(
            model_name=DINOV3_CONFIG["model_name"],
            n_targets=DINOV3_CONFIG["n_targets"],
            hidden_dim=DINOV3_CONFIG["hidden_dim"],
            proj_dim=DINOV3_CONFIG["proj_dim"],
            dropout=DINOV3_CONFIG["dropout"],
            num_register_tokens=DINOV3_CONFIG["num_register_tokens"],
            num_query_tokens=DINOV3_CONFIG["num_query_tokens"],
            num_attn_heads=DINOV3_CONFIG["num_attn_heads"],
            attn_dropout=DINOV3_CONFIG["attn_dropout"],
            gate_temp=DINOV3_CONFIG["gate_temp"],
        )

        weights_path = DINOV3_WEIGHTS_DIR / f"dinov3_vitl_3stream_v5_finetuned_fold{fold}.pth"
        state_dict = torch.load(weights_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state_dict)
        print(f"Loaded DINOv3 fold {fold}")

        model = model.to(device)
        model.eval()

        with torch.no_grad():
            for img_path in tqdm(test_images, desc=f"DINOv3 Fold {fold}"):
                left, center, right = preprocess_dinov3(DATA_DIR / img_path, DINOV3_CONFIG["img_size"])

                left = left.unsqueeze(0).to(device)
                center = center.unsqueeze(0).to(device)
                right = right.unsqueeze(0).to(device)

                pred = model(left, center, right)
                pred = np.clip(pred.cpu().numpy()[0], 0, None)
                dinov3_all_preds[img_path].append(pred)

        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Average DINOv3 predictions
    dinov3_preds = {}
    for img_path in test_images:
        preds = np.array(dinov3_all_preds[img_path])
        dinov3_preds[img_path] = preds.mean(axis=0)

    print(f"DINOv3 predictions ready: {len(dinov3_preds)} images")

    # ========================================================================
    # STEP 2: DINOv2 V17 predictions
    # ========================================================================
    print("\n" + "=" * 40)
    print("DINOV2 V17 INFERENCE")
    print("=" * 40)

    dinov2_all_preds = {img: [] for img in test_images}

    for fold in range(5):
        print(f"\n--- DINOv2 Fold {fold} ---")

        model = DINOv2ThreeStream(
            DINOV2_CONFIG["model_name"],
            n_targets=DINOV2_CONFIG["n_targets"],
            hidden_dim=DINOV2_CONFIG["hidden_dim"],
            proj_dim=DINOV2_CONFIG["proj_dim"],
            patch_hidden=DINOV2_CONFIG["patch_hidden"],
            dropout=DINOV2_CONFIG["dropout"],
            token_dropout=DINOV2_CONFIG["token_dropout"],
            unfreeze_layers=DINOV2_CONFIG["unfreeze_layers"]
        ).to(device)

        weight_path = DINOV2_WEIGHTS_DIR / f"dinov2_v17_3stream_fold{fold}.pth"
        if weight_path.exists():
            state_dict = torch.load(weight_path, map_location=device)
            model.load_state_dict(state_dict, strict=True)
            print(f"Loaded DINOv2 fold {fold}")
        else:
            print(f"WARNING: DINOv2 fold {fold} weights not found!")
            del model
            gc.collect()
            torch.cuda.empty_cache()
            continue

        model.eval()

        with torch.no_grad():
            for img_path in tqdm(test_images, desc=f"DINOv2 Fold {fold}"):
                left, center, right = preprocess_dinov2(DATA_DIR / img_path, DINOV2_CONFIG["img_size"])

                left = left.unsqueeze(0).to(device)
                center = center.unsqueeze(0).to(device)
                right = right.unsqueeze(0).to(device)

                with torch.amp.autocast('cuda'):
                    pred = model(left, center, right)

                pred = np.clip(pred.cpu().numpy()[0], 0, None)
                dinov2_all_preds[img_path].append(pred)

        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Average DINOv2 predictions
    dinov2_preds = {}
    for img_path in test_images:
        preds = np.array(dinov2_all_preds[img_path])
        dinov2_preds[img_path] = preds.mean(axis=0)

    print(f"DINOv2 predictions ready: {len(dinov2_preds)} images")

    # ========================================================================
    # STEP 3: TARGET-SPECIFIC ENSEMBLE
    # ========================================================================
    # Rationale:
    # - Clover: Models disagree 2.3x (0.21 vs 0.48) - USE V5 ONLY
    # - Dead/Green: Models agree (~1.1x diff) - USE ENSEMBLE
    # - Clover is sparse (25% samples = 0), harder to predict
    # - V5 alone = 0.72, V5+V17 = 0.72, so V17 adds noise to Clover
    # ========================================================================
    print("\n" + "=" * 40)
    print("TARGET-SPECIFIC ENSEMBLE")
    print("  Clover: DINOv3 (V5) ONLY")
    print("  Dead/Green: V5 + V17 average")
    print("=" * 40)

    image_predictions = {}
    for img_path in test_images:
        v5_pred = dinov3_preds[img_path]  # [clover, dead, green]
        v17_pred = dinov2_preds[img_path]  # [clover, dead, green]

        # TARGET-SPECIFIC MODEL SELECTION
        clover = v5_pred[0]  # V5 ONLY - models disagree too much on clover
        dead = (v5_pred[1] + v17_pred[1]) / 2  # Ensemble - models agree
        green = (v5_pred[2] + v17_pred[2]) / 2  # Ensemble - models agree

        total = clover + dead + green
        gdm = clover + green

        image_predictions[img_path] = {
            "Dry_Clover_g": float(clover),
            "Dry_Dead_g": float(dead),
            "Dry_Green_g": float(green),
            "Dry_Total_g": float(total),
            "GDM_g": float(gdm)
        }

    # ========================================================================
    # STEP 4: Create submission
    # ========================================================================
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

    # Statistics comparison
    print("\n" + "=" * 40)
    print("PREDICTION COMPARISON")
    print("=" * 40)
    for col in ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]:
        idx = ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"].index(col)
        v3_vals = [dinov3_preds[img][idx] for img in test_images]
        v2_vals = [dinov2_preds[img][idx] for img in test_images]
        ens_vals = [image_predictions[img][col] for img in test_images]
        print(f"{col}:")
        print(f"  DINOv3: mean={np.mean(v3_vals):.2f}")
        print(f"  DINOv2: mean={np.mean(v2_vals):.2f}")
        print(f"  Ensemble: mean={np.mean(ens_vals):.2f}")


if __name__ == "__main__":
    main()
