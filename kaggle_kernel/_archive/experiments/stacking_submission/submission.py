"""
Stacking Submission - DINOv2 4-Stream + DINOv3 V15b Ridge Blend
================================================================
Combines DINOv2 4-Stream and DINOv3 V15b using ridge regression
in log1p space for metric-aligned blending.

Models:
- DINOv2 4-Stream (timm): 4-window panorama processing
- DINOv3 V15b (HuggingFace): 2-stream with complementary regularization

Key insight from stacking coefficients:
- Clover: DINOv2 dominates (0.73)
- Dead: DINOv3 dominates (0.82)
- Green: Both contribute (0.69 + 0.43)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import pandas as pd
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import gc
from transformers import AutoModel

print("=" * 60)
print("Stacking Submission: DINOv2 4-Stream + DINOv3 V15b")
print("=" * 60)

# Paths
DATA_DIR = Path("/kaggle/input/csiro-biomass")
DINOV2_WEIGHTS_DIR = Path("/kaggle/input/dinov2-4stream-weights")
DINOV3_WEIGHTS_DIR = Path("/kaggle/input/dinov3-v15b-weights")
DINOV2_BACKBONE_DIR = Path("/kaggle/input/dinov2-large-pretrained")
DINOV3_BACKBONE_DIR = Path("/kaggle/input/dinov3-vith16plus-pretrained")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# ============================================================================
# STACKING WEIGHTS (Ridge coefficients from OOF training in log1p space)
# ============================================================================
# Features: [4stream_c, 4stream_d, 4stream_g, v15b_c, v15b_d, v15b_g]
STACKING_COEFS = {
    "clover": [0.7333, -0.0380, 0.0123, 0.2483, 0.0299, -0.0086],
    "dead": [0.0503, 0.8181, 0.0249, -0.0232, 0.1926, -0.0169],
    "green": [0.1218, -0.0677, 0.6870, -0.0098, 0.0325, 0.4343]
}
STACKING_INTERCEPTS = {
    "clover": 0.2228,
    "dead": 0.4181,
    "green": -2.7997
}

# ============================================================================
# DINOv2 4-STREAM MODEL
# ============================================================================
DINOV2_CONFIG = {
    "img_size": 518,
    "n_targets": 3,
    "hidden_dim": 512,
    "proj_dim": 256,
    "patch_hidden": 128,
    "dropout": 0.1,
    "token_dropout": 0.3,
    "num_windows": 4,
    "saliency_temp": 0.1,
    "model_name": "vit_large_patch14_dinov2.lvd142m",
}


class DINOv2FourStream(nn.Module):
    """DINOv2 4-Stream with per-window heads."""

    def __init__(self, model_name, n_targets=3, hidden_dim=512, proj_dim=256,
                 patch_hidden=128, dropout=0.1, num_windows=4, saliency_temp=0.1):
        super().__init__()

        self.backbone = timm.create_model(model_name, pretrained=False, num_classes=0)
        self.embed_dim = self.backbone.embed_dim
        self.n_targets = n_targets
        self.num_windows = num_windows
        self.saliency_temp = saliency_temp

        # Per-window projection layers
        self.proj_layers = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(self.embed_dim),
                nn.Linear(self.embed_dim, proj_dim)
            ) for _ in range(num_windows)
        ])

        # Learned saliency projection
        self.saliency_proj = nn.Linear(self.embed_dim, 1)

        # Per-window density heads
        self.density_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(proj_dim, patch_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(patch_hidden, n_targets),
                nn.Softplus()
            ) for _ in range(num_windows)
        ])

        pooled_dim = proj_dim * 3  # CLS + avg + saliency

        # Per-window heteroscedastic heads
        self.mean_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(pooled_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_targets)
            ) for _ in range(num_windows)
        ])

        self.logvar_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(pooled_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_targets)
            ) for _ in range(num_windows)
        ])

    def _compute_saliency(self, patch_tokens):
        saliency_scores = self.saliency_proj(patch_tokens).squeeze(-1)
        saliency_weights = F.softmax(saliency_scores / self.saliency_temp, dim=-1)
        return saliency_weights

    def _extract_features(self, x, window_idx):
        features = self.backbone.forward_features(x)
        if hasattr(self.backbone, 'num_prefix_tokens'):
            cls_token = features[:, 0]
            patch_tokens = features[:, self.backbone.num_prefix_tokens:]
        else:
            cls_token = features[:, 0]
            patch_tokens = features[:, 1:]

        saliency_weights = self._compute_saliency(patch_tokens)
        proj_layer = self.proj_layers[window_idx]
        patch_proj = proj_layer(patch_tokens)
        cls_proj = proj_layer(cls_token)
        avg_pool = patch_proj.mean(dim=1)
        saliency_pool = torch.einsum('bn,bnd->bd', saliency_weights, patch_proj)
        pooled = torch.cat([cls_proj, avg_pool, saliency_pool], dim=1)
        return pooled, patch_proj, saliency_weights

    def forward(self, windows):
        """windows: List of 4 tensors (B, C, H, W)"""
        all_mu = []
        all_logvar = []
        all_patch_pred = []

        for k, x in enumerate(windows):
            pooled, patches, saliency = self._extract_features(x, k)
            density = self.density_heads[k](patches)
            patch_pred = torch.einsum('bn,bnt->bt', saliency, density)
            mu = self.mean_heads[k](pooled)
            logvar = torch.clamp(self.logvar_heads[k](pooled), -6, 3)
            all_mu.append(mu)
            all_logvar.append(logvar)
            all_patch_pred.append(patch_pred)

        # Stack for fusion
        mu_stack = torch.stack(all_mu, dim=-1)  # (B, T, K)
        logvar_stack = torch.stack(all_logvar, dim=-1)
        patch_stack = torch.stack(all_patch_pred, dim=-1)

        # Inverse-variance weighted fusion
        weights = torch.exp(-logvar_stack)
        weights_sum = weights.sum(dim=-1, keepdim=True) + 1e-6
        weights_norm = weights / weights_sum

        mu_fused = (weights_norm * mu_stack).sum(dim=-1)
        patch_fused = (weights_norm * patch_stack).sum(dim=-1)

        # Final prediction
        pred = (mu_fused + patch_fused) / 2
        return pred


# ============================================================================
# DINOv3 V15b MODEL
# Uses HuggingFace transformers backbone loaded from local dataset
# ============================================================================
DINOV3_CONFIG = {
    "img_size": 512,
    "n_targets": 3,
    "hidden_dim": 512,
    "proj_dim": 256,
    "patch_hidden": 128,
    "dropout": 0.2,
}


class DINOv3V15bModel(nn.Module):
    """
    DINOv3 V15b - 2-stream model for inference.
    Uses HuggingFace transformers backbone (loaded from local path).
    Architecture matches stack_oof_ridge.py exactly.
    """

    def __init__(self, embed_dim=1280, n_targets=3, hidden_dim=512, proj_dim=256,
                 patch_hidden=128, dropout=0.2, num_register_tokens=4):
        super().__init__()

        self.embed_dim = embed_dim
        self.n_targets = n_targets
        self.num_register_tokens = num_register_tokens

        # Per-side projections (matches training!)
        self.proj_left = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, proj_dim)
        )
        self.proj_right = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, proj_dim)
        )

        # Register projections
        self.register_proj_left = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, proj_dim)
        )
        self.register_proj_right = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, proj_dim)
        )

        # Saliency projection (NOT used in training V15b - uses norm-based saliency)
        self.saliency_proj = nn.Linear(embed_dim, 1)

        # Density heads
        self.patch_density_left = nn.Sequential(
            nn.Linear(proj_dim, patch_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(patch_hidden, n_targets),
            nn.Softplus()
        )
        self.patch_density_right = nn.Sequential(
            nn.Linear(proj_dim, patch_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(patch_hidden, n_targets),
            nn.Softplus()
        )

        # pooled_dim = CLS + avg + saliency + register_summary = 4 * proj_dim
        pooled_dim = proj_dim * 4

        self.mean_head_left = nn.Sequential(
            nn.Linear(pooled_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_targets)
        )
        self.logvar_head_left = nn.Sequential(
            nn.Linear(pooled_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_targets)
        )
        self.mean_head_right = nn.Sequential(
            nn.Linear(pooled_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_targets)
        )
        self.logvar_head_right = nn.Sequential(
            nn.Linear(pooled_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_targets)
        )

        # Backbone loaded separately
        self.backbone = None

    def set_backbone(self, backbone):
        self.backbone = backbone

    def _extract_features(self, pixel_values, proj_layer, register_proj):
        """Extract features using HuggingFace backbone (matches training!)."""
        # HuggingFace style call
        outputs = self.backbone(pixel_values)
        features = outputs.last_hidden_state

        cls_token = features[:, 0]
        patch_tokens = features[:, 1:]

        # Norm-based saliency (matches training!)
        patch_norms = patch_tokens.norm(dim=-1).clamp_min(1e-9)
        saliency = patch_norms / patch_norms.sum(dim=-1, keepdim=True)

        patch_proj = proj_layer(patch_tokens)
        cls_proj = proj_layer(cls_token)
        avg_pool = patch_proj.mean(dim=1)
        saliency_pool = torch.einsum('bn,bnd->bd', saliency, patch_proj)
        register_pool = register_proj(patch_tokens[:, :self.num_register_tokens].mean(dim=1))

        pooled = torch.cat([cls_proj, avg_pool, saliency_pool, register_pool], dim=1)
        return pooled, patch_proj, saliency

    def forward(self, x_left, x_right):
        pooled_left, patches_left, sal_left = self._extract_features(
            x_left, self.proj_left, self.register_proj_left)
        pooled_right, patches_right, sal_right = self._extract_features(
            x_right, self.proj_right, self.register_proj_right)

        density_left = self.patch_density_left(patches_left)
        density_right = self.patch_density_right(patches_right)
        patch_pred_left = torch.einsum('bn,bnt->bt', sal_left, density_left)
        patch_pred_right = torch.einsum('bn,bnt->bt', sal_right, density_right)

        mu_left = self.mean_head_left(pooled_left)
        mu_right = self.mean_head_right(pooled_right)
        logvar_left = self.logvar_head_left(pooled_left).clamp(-10, 10)
        logvar_right = self.logvar_head_right(pooled_right).clamp(-10, 10)

        w_left = torch.exp(-logvar_left)
        w_right = torch.exp(-logvar_right)
        eps = 1e-6
        mu_fused = (w_left * mu_left + w_right * mu_right) / (w_left + w_right + eps)
        patch_fused = (w_left * patch_pred_left + w_right * patch_pred_right) / (w_left + w_right + eps)

        pred = (mu_fused + patch_fused) / 2
        return pred


# ============================================================================
# PREPROCESSING
# ============================================================================
def preprocess_dinov2_4stream(img_path, img_size=518):
    """4-window preprocessing with 20% overlap."""
    img = np.array(Image.open(img_path).convert("RGB"))
    h, w = img.shape[:2]
    crop_w = h  # Square crops

    # 4 windows with ~20% overlap
    # W0: 0 to crop_w
    # W1: w/3 - crop_w/3 to w/3 + 2*crop_w/3
    # W2: 2w/3 - 2*crop_w/3 to 2w/3 + crop_w/3
    # W3: w - crop_w to w
    positions = [
        (0, crop_w),
        (w // 4, w // 4 + crop_w),
        (w // 2, w // 2 + crop_w),
        (w - crop_w, w)
    ]

    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    windows = []
    for start, end in positions:
        end = min(end, w)
        start = max(0, end - crop_w)
        crop = img[:, start:end]
        if crop.shape[1] < crop_w:
            crop = img[:, :crop_w]  # Fallback
        resized = np.array(Image.fromarray(crop).resize((img_size, img_size), Image.LANCZOS))
        norm = (resized.astype(np.float32) / 255.0 - mean) / std
        tensor = torch.from_numpy(norm.transpose(2, 0, 1)).float()
        windows.append(tensor)

    return windows


def preprocess_dinov3_2stream(img_path, img_size=512):
    """2-stream: left and right crops."""
    img = np.array(Image.open(img_path).convert("RGB"))
    h, w = img.shape[:2]
    crop_w = h

    left_crop = img[:, 0:crop_w]
    right_crop = img[:, w - crop_w:w]

    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    crops = []
    for crop in [left_crop, right_crop]:
        resized = np.array(Image.fromarray(crop).resize((img_size, img_size), Image.LANCZOS))
        norm = (resized.astype(np.float32) / 255.0 - mean) / std
        tensor = torch.from_numpy(norm.transpose(2, 0, 1)).float()
        crops.append(tensor)

    return crops[0], crops[1]


def apply_stacking(dinov2_preds, dinov3_preds):
    """Apply ridge regression blending in log1p space."""
    dinov2_log = np.log1p(np.clip(dinov2_preds, 0, None))
    dinov3_log = np.log1p(np.clip(dinov3_preds, 0, None))
    features = np.concatenate([dinov2_log, dinov3_log])

    blended = {}
    for i, target in enumerate(["clover", "dead", "green"]):
        coefs = np.array(STACKING_COEFS[target])
        intercept = STACKING_INTERCEPTS[target]
        pred_log = np.dot(features, coefs) + intercept
        blended[target] = np.expm1(pred_log)

    return blended["clover"], blended["dead"], blended["green"]


# ============================================================================
# MAIN INFERENCE
# ============================================================================
test_df = pd.read_csv(DATA_DIR / "test.csv")
test_images = test_df["image_path"].unique().tolist()
print(f"Test images: {len(test_images)}")

dinov2_all_preds = []
dinov3_all_preds = []

# ============================================================================
# DINOv2 4-Stream Inference
# ============================================================================
print("\n" + "=" * 60)
print("DINOv2 4-Stream Inference")
print("=" * 60)

for fold in range(5):
    print(f"\n--- DINOv2 Fold {fold} ---")

    model = DINOv2FourStream(
        DINOV2_CONFIG["model_name"],
        n_targets=DINOV2_CONFIG["n_targets"],
        hidden_dim=DINOV2_CONFIG["hidden_dim"],
        proj_dim=DINOV2_CONFIG["proj_dim"],
        patch_hidden=DINOV2_CONFIG["patch_hidden"],
        dropout=DINOV2_CONFIG["dropout"],
        num_windows=DINOV2_CONFIG["num_windows"],
        saliency_temp=DINOV2_CONFIG["saliency_temp"]
    ).to(device)

    # Load backbone
    backbone_path = DINOV2_BACKBONE_DIR / "dinov2_vitl14_pretrain.pth"
    if backbone_path.exists():
        state_dict = torch.load(backbone_path, map_location="cpu")
        model.backbone.load_state_dict(state_dict, strict=False)
        print("  Loaded DINOv2 backbone")

    # Load trained weights
    weight_path = DINOV2_WEIGHTS_DIR / f"dinov2_4stream_fold{fold}.pth"
    if weight_path.exists():
        state_dict = torch.load(weight_path, map_location=device)
        model.load_state_dict(state_dict, strict=True)
        print(f"  Loaded DINOv2 fold {fold}")
    else:
        print(f"  WARNING: Fold {fold} not found!")
        del model
        gc.collect()
        torch.cuda.empty_cache()
        continue

    model.eval()
    fold_preds = []

    with torch.no_grad():
        for img_path in tqdm(test_images, desc=f"DINOv2 Fold {fold}"):
            full_path = DATA_DIR / img_path
            windows = preprocess_dinov2_4stream(full_path, DINOV2_CONFIG["img_size"])
            windows = [w.unsqueeze(0).to(device) for w in windows]

            with torch.amp.autocast('cuda'):
                pred = model(windows)

            pred_np = torch.clamp(pred, 0, None).cpu().numpy()[0]
            fold_preds.append(pred_np)

    dinov2_all_preds.append(np.array(fold_preds))

    del model
    gc.collect()
    torch.cuda.empty_cache()

dinov2_final = np.mean(dinov2_all_preds, axis=0) if dinov2_all_preds else np.zeros((len(test_images), 3))
print(f"DINOv2 predictions shape: {dinov2_final.shape}")

# ============================================================================
# DINOv3 V15b Inference
# ============================================================================
print("\n" + "=" * 60)
print("DINOv3 V15b Inference")
print("=" * 60)

# Load DINOv3 backbone from local HuggingFace weights (offline mode)
print(f"Loading DINOv3 backbone from {DINOV3_BACKBONE_DIR}...")
dinov3_backbone = AutoModel.from_pretrained(str(DINOV3_BACKBONE_DIR), local_files_only=True)
embed_dim = dinov3_backbone.config.hidden_size
print(f"DINOv3 embed_dim: {embed_dim}")

for fold in range(5):
    print(f"\n--- DINOv3 Fold {fold} ---")

    model = DINOv3V15bModel(
        embed_dim=embed_dim,
        n_targets=DINOV3_CONFIG["n_targets"],
        hidden_dim=DINOV3_CONFIG["hidden_dim"],
        proj_dim=DINOV3_CONFIG["proj_dim"],
        patch_hidden=DINOV3_CONFIG["patch_hidden"],
        dropout=DINOV3_CONFIG["dropout"],
        num_register_tokens=4
    ).to(device)

    model.set_backbone(dinov3_backbone.to(device))

    # Load trained weights (full model including backbone)
    weight_path = DINOV3_WEIGHTS_DIR / f"dinov3_v15b_fold{fold}.pth"
    if weight_path.exists():
        state_dict = torch.load(weight_path, map_location=device)
        model.load_state_dict(state_dict, strict=False)
        print(f"  Loaded DINOv3 fold {fold}")
    else:
        print(f"  WARNING: Fold {fold} not found!")
        continue

    model.eval()
    fold_preds = []

    with torch.no_grad():
        for img_path in tqdm(test_images, desc=f"DINOv3 Fold {fold}"):
            full_path = DATA_DIR / img_path
            left_t, right_t = preprocess_dinov3_2stream(full_path, DINOV3_CONFIG["img_size"])

            left_t = left_t.unsqueeze(0).to(device)
            right_t = right_t.unsqueeze(0).to(device)

            with torch.amp.autocast('cuda'):
                pred = model(left_t, right_t)

            pred_np = torch.clamp(pred, 0, None).cpu().numpy()[0]
            fold_preds.append(pred_np)

    dinov3_all_preds.append(np.array(fold_preds))

    del model
    gc.collect()
    torch.cuda.empty_cache()

del dinov3_backbone
gc.collect()
torch.cuda.empty_cache()

dinov3_final = np.mean(dinov3_all_preds, axis=0) if dinov3_all_preds else np.zeros((len(test_images), 3))
print(f"DINOv3 predictions shape: {dinov3_final.shape}")

# ============================================================================
# APPLY STACKING BLEND
# ============================================================================
print("\n" + "=" * 60)
print("Applying Stacking Blend")
print("=" * 60)

image_predictions = {}
for i, img_path in enumerate(test_images):
    dinov2_pred = dinov2_final[i]
    dinov3_pred = dinov3_final[i]

    # If one model failed, use the other directly
    if np.all(dinov2_pred == 0):
        clover, dead, green = dinov3_pred
    elif np.all(dinov3_pred == 0):
        clover, dead, green = dinov2_pred
    else:
        clover, dead, green = apply_stacking(dinov2_pred, dinov3_pred)

    total = clover + dead + green
    gdm = clover + green

    image_predictions[img_path] = {
        "Dry_Clover_g": float(clover),
        "Dry_Dead_g": float(dead),
        "Dry_Green_g": float(green),
        "Dry_Total_g": float(total),
        "GDM_g": float(gdm)
    }

print(f"Stacked predictions for {len(image_predictions)} images")

# ============================================================================
# CREATE SUBMISSION
# ============================================================================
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

print(f"\nSubmission saved: {len(submission_df)} rows")
print(submission_df.head())

print("\n--- Prediction Statistics ---")
for target in ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g", "Dry_Total_g", "GDM_g"]:
    vals = [p[target] for p in image_predictions.values()]
    print(f"{target}: mean={np.mean(vals):.2f}, std={np.std(vals):.2f}")

print("\n" + "=" * 60)
print("DONE - Stacking Submission Complete")
print("=" * 60)
