"""
Safe Ensemble Blend: V17 + V13 + V22c
======================================

Strategy (per user guidance):
- Blend in LOG1P SPACE (handles scale differences)
- Non-negative weights, sum to 1, NO intercept
- Blend BASE components (clover, dead, green) only
- Derive GDM and Total from blended components (physical consistency)

Models:
- V13: 2-stream with target-wise gating (0.65 LB)
- V17: 3-stream variance-weighted fusion (0.72 LB - best single)
- V22c: 3-stream VI/EM responsibilities (CV 0.78, LB TBD)

Initial weights: equal (1/3 each), can tune based on LB
"""

import os
import gc
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import timm
import warnings
warnings.filterwarnings("ignore")

print("=" * 60)
print("Safe Ensemble Blend: V17 + V13 + V22c")
print("  - Blend in log1p space")
print("  - Non-negative weights, sum=1, no intercept")
print("  - Derive GDM/Total from blended components")
print("=" * 60)

# Kaggle paths
DATA_DIR = Path("/kaggle/input/csiro-biomass")
V13_WEIGHTS_DIR = Path("/kaggle/input/dinov2-v13-gating-weights")
V17_WEIGHTS_DIR = Path("/kaggle/input/dinov2-v17-3stream-weights")
V22C_WEIGHTS_DIR = Path("/kaggle/input/dinov2-v22c-weights")
BACKBONE_DIR = Path("/kaggle/input/dinov2-large-pretrained")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# Blend weights (non-negative, sum to 1)
# V17 has best LB so far, give it slightly more weight
BLEND_WEIGHTS = {
    "v17": 0.45,   # Best single LB (0.72)
    "v13": 0.25,   # Good LB (0.65)
    "v22c": 0.30,  # Strong CV (0.78), LB TBD
}
print(f"Blend weights: {BLEND_WEIGHTS}")
assert abs(sum(BLEND_WEIGHTS.values()) - 1.0) < 1e-6, "Weights must sum to 1"

# Image preprocessing constants
MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])
IMG_SIZE = 518

# ==============================================================================
# V13 Model: 2-Stream with Target-Wise Gating
# ==============================================================================

class ViewGatingModule(nn.Module):
    """Target-wise gating between left and right view predictions."""
    def __init__(self, embed_dim, n_targets):
        super().__init__()
        self.gate_net = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, n_targets),
            nn.Sigmoid()
        )

    def forward(self, emb_left, emb_right, pred_left, pred_right):
        combined = torch.cat([emb_left, emb_right], dim=1)
        gates = self.gate_net(combined)
        return gates * pred_left + (1 - gates) * pred_right


class DINOv2V13(nn.Module):
    """V13: 2-Stream with target-wise gating."""
    def __init__(self, backbone, n_targets=3, hidden_dim=512, dropout=0.1):
        super().__init__()
        self.backbone = backbone
        self.embed_dim = backbone.num_features
        pooled_dim = self.embed_dim * 3

        self.head_left = nn.Sequential(
            nn.Linear(pooled_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_targets),
        )
        self.head_right = nn.Sequential(
            nn.Linear(pooled_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_targets),
        )
        self.view_gating = ViewGatingModule(pooled_dim, n_targets)

    def _pool_tokens(self, x):
        features = self.backbone.forward_features(x)
        cls = features[:, 0]
        patches = features[:, 1:]
        return torch.cat([cls, patches.mean(dim=1), patches.max(dim=1)[0]], dim=1)

    def forward(self, x_left, x_right):
        emb_left = self._pool_tokens(x_left)
        emb_right = self._pool_tokens(x_right)
        pred_left = self.head_left(emb_left)
        pred_right = self.head_right(emb_right)
        return self.view_gating(emb_left, emb_right, pred_left, pred_right)


# ==============================================================================
# V17 Model: 3-Stream with Variance-Weighted Fusion
# ==============================================================================

class DINOv2V17(nn.Module):
    """V17: 3-Stream with variance-weighted fusion."""
    def __init__(self, backbone, n_targets=3, hidden_dim=512, proj_dim=256,
                 patch_hidden=128, dropout=0.1):
        super().__init__()
        self.backbone = backbone
        self.embed_dim = backbone.embed_dim
        self.n_targets = n_targets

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
        pooled_left, patches_left, sal_left = self._extract_features(left_img)
        pooled_center, patches_center, sal_center = self._extract_features(center_img)
        pooled_right, patches_right, sal_right = self._extract_features(right_img)

        density_left = self.density_head(patches_left)
        density_center = self.density_head(patches_center)
        density_right = self.density_head(patches_right)

        patch_pred_left = torch.einsum('bn,bnt->bt', sal_left, density_left)
        patch_pred_center = torch.einsum('bn,bnt->bt', sal_center, density_center)
        patch_pred_right = torch.einsum('bn,bnt->bt', sal_right, density_right)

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


# ==============================================================================
# V22c Model: 3-Stream with VI/EM Responsibilities Gating
# ==============================================================================

class DINOv2V22c(nn.Module):
    """V22c: 3-Stream with VI/EM responsibilities gating."""
    def __init__(self, backbone, n_targets=3, hidden_dim=512, proj_dim=256,
                 patch_hidden=128, dropout=0.1):
        super().__init__()
        self.backbone = backbone
        self.embed_dim = backbone.embed_dim
        self.n_targets = n_targets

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

        self.gating_net = nn.Sequential(
            nn.Linear(pooled_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 3)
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

    def forward(self, left_img, center_img, right_img, beta=1.0):
        pooled_left, patches_left, sal_left = self._extract_features(left_img)
        pooled_center, patches_center, sal_center = self._extract_features(center_img)
        pooled_right, patches_right, sal_right = self._extract_features(right_img)

        density_left = self.density_head(patches_left)
        density_center = self.density_head(patches_center)
        density_right = self.density_head(patches_right)

        patch_pred_left = torch.einsum('bn,bnt->bt', sal_left, density_left)
        patch_pred_center = torch.einsum('bn,bnt->bt', sal_center, density_center)
        patch_pred_right = torch.einsum('bn,bnt->bt', sal_right, density_right)

        mu_left = self.mean_head(pooled_left)
        mu_center = self.mean_head(pooled_center)
        mu_right = self.mean_head(pooled_right)

        logvar_left = torch.clamp(self.logvar_head(pooled_left), -6, 3)
        logvar_center = torch.clamp(self.logvar_head(pooled_center), -6, 3)
        logvar_right = torch.clamp(self.logvar_head(pooled_right), -6, 3)

        mu_combined_left = (mu_left + patch_pred_left) / 2
        mu_combined_center = (mu_center + patch_pred_center) / 2
        mu_combined_right = (mu_right + patch_pred_right) / 2

        mu_streams = torch.stack([mu_combined_left, mu_combined_center, mu_combined_right], dim=1)
        logvar_streams = torch.stack([logvar_left, logvar_center, logvar_right], dim=1)

        logvar_avg = logvar_streams.mean(dim=-1)
        w_var = torch.exp(-logvar_avg)
        w_var = w_var / (w_var.sum(dim=-1, keepdim=True) + 1e-6)

        gating_input = torch.cat([pooled_left, pooled_center, pooled_right], dim=1)
        gate_logits = self.gating_net(gating_input)

        log_wvar = torch.log(w_var + 1e-6)
        w_final = F.softmax(log_wvar + beta * gate_logits, dim=-1)

        pred = torch.einsum('bk,bkt->bt', w_final, mu_streams)
        return pred


# ==============================================================================
# Image Preprocessing Functions
# ==============================================================================

def preprocess_v13(img_path, img_size=518):
    """V13 preprocessing: 2 crops (left/right)."""
    img = np.array(Image.open(img_path).convert("RGB"))
    H, W = img.shape[:2]

    if W >= H:
        left_crop = img[:, :H, :]
        right_crop = img[:, W-H:, :]
    else:
        left_crop = img[:W, :, :]
        right_crop = img[H-W:, :, :]

    left_resized = np.array(Image.fromarray(left_crop).resize((img_size, img_size), Image.LANCZOS))
    right_resized = np.array(Image.fromarray(right_crop).resize((img_size, img_size), Image.LANCZOS))

    def to_tensor(x):
        x = x.astype(np.float32) / 255.0
        x = (x - MEAN) / STD
        return torch.tensor(x.transpose(2, 0, 1), dtype=torch.float32)

    return to_tensor(left_resized).unsqueeze(0), to_tensor(right_resized).unsqueeze(0)


def preprocess_v17_v22c(img_path, img_size=518):
    """V17/V22c preprocessing: 3 crops (left/center/right)."""
    img = np.array(Image.open(img_path).convert("RGB"))
    H, W = img.shape[:2]

    if W >= 2 * H:
        crop_size = H
        left_crop = img[:, :crop_size, :]
        center_start = (W - crop_size) // 2
        center_crop = img[:, center_start:center_start + crop_size, :]
        right_crop = img[:, W - crop_size:, :]
    else:
        left_crop = center_crop = right_crop = img

    left_resized = np.array(Image.fromarray(left_crop).resize((img_size, img_size), Image.LANCZOS))
    center_resized = np.array(Image.fromarray(center_crop).resize((img_size, img_size), Image.LANCZOS))
    right_resized = np.array(Image.fromarray(right_crop).resize((img_size, img_size), Image.LANCZOS))

    def to_tensor(x):
        x = x.astype(np.float32) / 255.0
        x = (x - MEAN) / STD
        return torch.from_numpy(x.transpose(2, 0, 1)).float().unsqueeze(0)

    return to_tensor(left_resized), to_tensor(center_resized), to_tensor(right_resized)


# ==============================================================================
# Model Loading Functions
# ==============================================================================

def load_backbone():
    """Load DINOv2-Large backbone from local pretrained weights."""
    # Try multiple possible paths for the pretrained backbone
    possible_paths = [
        BACKBONE_DIR / "pytorch_model.bin",
        BACKBONE_DIR / "dinov2_vitl14_pretrain.pth",
    ]

    backbone = timm.create_model("vit_large_patch14_dinov2.lvd142m", pretrained=False, num_classes=0)

    for backbone_path in possible_paths:
        if backbone_path.exists():
            print(f"Loading DINOv2-Large pretrained from {backbone_path}")
            state_dict = torch.load(backbone_path, map_location="cpu", weights_only=True)
            backbone.load_state_dict(state_dict, strict=False)
            return backbone

    # If no pretrained found, use random init (will be overwritten by checkpoint anyway)
    print("  WARNING: No pretrained backbone found, using random init")
    print(f"  (Checkpoints contain full model weights, so this should be fine)")
    return backbone


def run_v13_inference(test_images, n_folds=5):
    """Run V13 inference on all test images."""
    print("\n" + "=" * 40)
    print("V13 Inference")
    print("=" * 40)

    all_fold_preds = []

    for fold in range(n_folds):
        weight_path = V13_WEIGHTS_DIR / f"dinov2_v13_gating_fold{fold}.pth"
        if not weight_path.exists():
            print(f"  Fold {fold}: weights not found, skipping")
            continue

        print(f"  Fold {fold}...")
        backbone = load_backbone()
        model = DINOv2V13(backbone=backbone, n_targets=3, hidden_dim=512, dropout=0.1)

        checkpoint = torch.load(weight_path, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint, strict=False)
        model = model.to(device).half()
        model.eval()

        fold_preds = []
        with torch.no_grad(), torch.cuda.amp.autocast():
            for img_path in tqdm(test_images, desc=f"V13 Fold {fold}", leave=False):
                full_path = DATA_DIR / img_path
                x_left, x_right = preprocess_v13(full_path, IMG_SIZE)
                x_left = x_left.to(device).half()
                x_right = x_right.to(device).half()
                pred = model(x_left, x_right)
                fold_preds.append(pred.cpu().float().numpy()[0])

        all_fold_preds.append(np.array(fold_preds))

        del model, backbone
        gc.collect()
        torch.cuda.empty_cache()

    if len(all_fold_preds) > 0:
        return np.mean(all_fold_preds, axis=0)
    else:
        print("  WARNING: No V13 predictions!")
        return np.zeros((len(test_images), 3))


def run_v17_inference(test_images, n_folds=5):
    """Run V17 inference on all test images."""
    print("\n" + "=" * 40)
    print("V17 Inference")
    print("=" * 40)

    all_fold_preds = []

    for fold in range(n_folds):
        weight_path = V17_WEIGHTS_DIR / f"dinov2_v17_3stream_fold{fold}.pth"
        if not weight_path.exists():
            print(f"  Fold {fold}: weights not found, skipping")
            continue

        print(f"  Fold {fold}...")
        backbone = load_backbone()
        model = DINOv2V17(backbone=backbone, n_targets=3, hidden_dim=512,
                         proj_dim=256, patch_hidden=128, dropout=0.1)

        checkpoint = torch.load(weight_path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint, strict=True)
        model = model.to(device)
        model.eval()

        fold_preds = []
        with torch.no_grad():
            for img_path in tqdm(test_images, desc=f"V17 Fold {fold}", leave=False):
                full_path = DATA_DIR / img_path
                left_t, center_t, right_t = preprocess_v17_v22c(full_path, IMG_SIZE)
                left_t = left_t.to(device)
                center_t = center_t.to(device)
                right_t = right_t.to(device)

                with torch.amp.autocast('cuda'):
                    pred = model(left_t, center_t, right_t)

                pred_clipped = torch.clamp(pred, 0, None).cpu().numpy()[0]
                fold_preds.append(pred_clipped)

        all_fold_preds.append(np.array(fold_preds))

        del model, backbone
        gc.collect()
        torch.cuda.empty_cache()

    if len(all_fold_preds) > 0:
        return np.mean(all_fold_preds, axis=0)
    else:
        print("  WARNING: No V17 predictions!")
        return np.zeros((len(test_images), 3))


def run_v22c_inference(test_images, n_folds=5, beta=1.0):
    """Run V22c inference on all test images."""
    print("\n" + "=" * 40)
    print("V22c Inference")
    print("=" * 40)

    all_fold_preds = []

    for fold in range(n_folds):
        weight_path = V22C_WEIGHTS_DIR / f"dinov2_v22c_fold{fold}.pth"
        if not weight_path.exists():
            print(f"  Fold {fold}: weights not found, skipping")
            continue

        print(f"  Fold {fold}...")
        backbone = load_backbone()
        model = DINOv2V22c(backbone=backbone, n_targets=3, hidden_dim=512,
                          proj_dim=256, patch_hidden=128, dropout=0.1)

        checkpoint = torch.load(weight_path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint, strict=False)
        model = model.to(device)
        model.eval()

        fold_preds = []
        with torch.no_grad():
            for img_path in tqdm(test_images, desc=f"V22c Fold {fold}", leave=False):
                full_path = DATA_DIR / img_path
                left_t, center_t, right_t = preprocess_v17_v22c(full_path, IMG_SIZE)
                left_t = left_t.to(device)
                center_t = center_t.to(device)
                right_t = right_t.to(device)

                with torch.cuda.amp.autocast():
                    pred = model(left_t, center_t, right_t, beta=beta)

                pred = torch.clamp(pred, 0, None).cpu().numpy()[0]
                fold_preds.append(pred)

        all_fold_preds.append(np.array(fold_preds))

        del model, backbone
        gc.collect()
        torch.cuda.empty_cache()

    if len(all_fold_preds) > 0:
        return np.mean(all_fold_preds, axis=0)
    else:
        print("  WARNING: No V22c predictions!")
        return np.zeros((len(test_images), 3))


# ==============================================================================
# Safe Blending in Log1p Space
# ==============================================================================

def safe_blend_log1p(preds_dict, weights, test_images):
    """
    Blend predictions in log1p space.

    Key properties:
    - Non-negative weights that sum to 1
    - No intercept (avoids calibration issues)
    - Blend base components only (clover, dead, green)
    - Derive GDM and Total from blended components
    """
    print("\n" + "=" * 40)
    print("Safe Blending in Log1p Space")
    print("=" * 40)

    n_images = len(test_images)

    # Convert all predictions to log1p space
    log_preds = {}
    for model_name, preds in preds_dict.items():
        # Clip to non-negative before log1p
        preds_clipped = np.clip(preds, 0, None)
        log_preds[model_name] = np.log1p(preds_clipped)
        print(f"  {model_name}: {preds_clipped.shape}, log1p range [{log_preds[model_name].min():.2f}, {log_preds[model_name].max():.2f}]")

    # Weighted average in log1p space
    blended_log = np.zeros((n_images, 3))
    for model_name, weight in weights.items():
        if model_name in log_preds:
            blended_log += weight * log_preds[model_name]

    # Convert back from log1p space
    blended = np.expm1(blended_log)
    blended = np.clip(blended, 0, None)  # Ensure non-negative

    print(f"  Blended: shape {blended.shape}, range [{blended.min():.2f}, {blended.max():.2f}]")

    return blended


# ==============================================================================
# Main
# ==============================================================================

def main():
    # Load test data
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    test_images = test_df["image_path"].unique().tolist()
    print(f"\nTest images: {len(test_images)}")

    # Run inference for each model
    preds_v13 = run_v13_inference(test_images, n_folds=5)
    preds_v17 = run_v17_inference(test_images, n_folds=5)
    preds_v22c = run_v22c_inference(test_images, n_folds=5, beta=1.0)

    # Collect predictions
    preds_dict = {
        "v13": preds_v13,
        "v17": preds_v17,
        "v22c": preds_v22c,
    }

    # Safe blend in log1p space
    blended_preds = safe_blend_log1p(preds_dict, BLEND_WEIGHTS, test_images)

    # Build predictions dict - derive GDM and Total from blended components
    image_predictions = {}
    for i, img_path in enumerate(test_images):
        clover, dead, green = blended_preds[i]

        # Physical consistency: derive from base components
        total = clover + dead + green
        gdm = clover + green

        image_predictions[img_path] = {
            "Dry_Clover_g": float(clover),
            "Dry_Dead_g": float(dead),
            "Dry_Green_g": float(green),
            "Dry_Total_g": float(total),
            "GDM_g": float(gdm)
        }

    # Create submission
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

    # Summary stats
    print("\n--- Blended Prediction Statistics ---")
    for target in ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g", "Dry_Total_g", "GDM_g"]:
        values = [image_predictions[img][target] for img in test_images]
        print(f"{target}: mean={np.mean(values):.2f}, std={np.std(values):.2f}, min={np.min(values):.2f}, max={np.max(values):.2f}")

    # Compare individual model stats
    print("\n--- Per-Model Statistics (pre-blend) ---")
    for model_name, preds in preds_dict.items():
        print(f"{model_name}:")
        for i, target in enumerate(["Clover", "Dead", "Green"]):
            print(f"  {target}: mean={preds[:, i].mean():.2f}, std={preds[:, i].std():.2f}")


if __name__ == "__main__":
    main()
