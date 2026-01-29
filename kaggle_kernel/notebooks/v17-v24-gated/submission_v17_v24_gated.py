"""
V17+V24 Gated Submission
========================
Combines V17 regressor with V24 classifier soft-gating to fix NSW zero-clover issue.

Strategy:
- V17: 5-seed × 5-fold ensemble with LOG-SPACE averaging
- V24: 5-fold classifier for Has_Clover/Has_Dead detection (AUC=0.93)
- Gating: final_pred = regressor_pred × classifier_prob

Key Innovation:
- Classifier gates Clover/Dead predictions to 0 when prob is low
- This fixes the NSW zero-clover issue where regressor predicts ~8g (training mean)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import gc

# Kaggle paths
DATA_DIR = Path("/kaggle/input/csiro-biomass")
V17_WEIGHTS_DIR = Path("/kaggle/input/dinov2-v17-multiseed-weights")
V24_WEIGHTS_DIR = Path("/kaggle/input/classifier-v24-weights")

# Config
CONFIG = {
    "img_size": 518,
    "clf_img_size": 384,
    "model_name": "vit_large_patch14_dinov2.lvd142m",
    "clf_model_name": "efficientnet_b0.ra_in1k",
    "n_targets": 3,
    "hidden_dim": 512,
    "proj_dim": 256,
    "patch_hidden": 128,
    "dropout": 0.1,
    "token_dropout": 0.3,
    "unfreeze_layers": 4,
    "saliency_temp": 0.1,
    "seeds": [42],  # Single seed for initial testing (can expand to [42,43,44,45,46])
    "n_folds": 5,
    "skip_folds": [],  # All folds now valid after fix
    "gating_mode": "soft",  # "soft" or "hard"
    "gating_threshold": 0.5,  # For hard gating
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# ImageNet normalization
MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])


# ==================== V17 REGRESSOR MODEL ====================
class DINOv2ThreeStream(nn.Module):
    """V17 3-stream architecture - exact copy from training."""
    def __init__(self, model_name, n_targets=3, hidden_dim=512, proj_dim=256,
                 patch_hidden=128, dropout=0.1, token_dropout=0.3,
                 unfreeze_layers=4, saliency_temp=0.1):
        super().__init__()

        self.backbone = timm.create_model(model_name, pretrained=False, num_classes=0)
        self.embed_dim = self.backbone.embed_dim
        self.n_targets = n_targets
        self.token_dropout = token_dropout
        self.saliency_temp = saliency_temp

        # SHARED projection layer
        self.proj_layer = nn.Sequential(
            nn.LayerNorm(self.embed_dim),
            nn.Linear(self.embed_dim, proj_dim)
        )

        # SHARED density head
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

    def forward(self, left_img, center_img, right_img, training=False):
        pooled_left, patches_left, saliency_left = self._extract_features(left_img)
        pooled_center, patches_center, saliency_center = self._extract_features(center_img)
        pooled_right, patches_right, saliency_right = self._extract_features(right_img)

        density_left = self.density_head(patches_left)
        density_center = self.density_head(patches_center)
        density_right = self.density_head(patches_right)

        # No token dropout at inference
        sal_left, sal_center, sal_right = saliency_left, saliency_center, saliency_right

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
        patch_pred_fused = (w_left * patch_pred_left + w_center * patch_pred_center + w_right * patch_pred_right) / w_sum

        final_pred = (mu_fused + patch_pred_fused) / 2

        return final_pred


# ==================== V24 CLASSIFIER MODEL ====================
class BinaryClassifier(nn.Module):
    """V24 classifier for Has_Clover/Has_Dead detection."""
    def __init__(self, model_name):
        super().__init__()
        self.backbone = timm.create_model(model_name, pretrained=False, num_classes=0)
        self.embed_dim = self.backbone.num_features

        self.head_clover = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(self.embed_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1)
        )
        self.head_dead = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(self.embed_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        features = self.backbone(x)
        logit_clover = self.head_clover(features)
        logit_dead = self.head_dead(features)
        return torch.sigmoid(logit_clover), torch.sigmoid(logit_dead)


# ==================== IMAGE PROCESSING ====================
def load_and_preprocess_3stream(img_path, img_size):
    """Load image and extract 3 crops (left, center, right)."""
    img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
    H, W = img.shape[:2]

    if W >= 2 * H:
        crop_size = H
        left_crop = img[:, :crop_size, :]
        center_start = (W - crop_size) // 2
        center_crop = img[:, center_start:center_start + crop_size, :]
        right_crop = img[:, W - crop_size:, :]
    else:
        left_crop = center_crop = right_crop = img

    def process_crop(crop):
        crop = cv2.resize(crop, (img_size, img_size))
        crop = (crop.astype(np.float32) / 255.0 - MEAN) / STD
        return torch.from_numpy(crop).permute(2, 0, 1).float().unsqueeze(0)

    return process_crop(left_crop), process_crop(center_crop), process_crop(right_crop)


def load_and_preprocess_classifier(img_path, img_size):
    """Load image for classifier (center crop only)."""
    img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
    H, W = img.shape[:2]

    # Center crop
    if W >= 2 * H:
        crop_size = H
        center_start = (W - crop_size) // 2
        img = img[:, center_start:center_start + crop_size, :]

    img = cv2.resize(img, (img_size, img_size))
    img = (img.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(img).permute(2, 0, 1).float().unsqueeze(0)


# ==================== INFERENCE ====================
def run_inference():
    print("=" * 60)
    print("V17+V24 Gated Submission")
    print("=" * 60)

    # Load test data
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    unique_images = test_df["image_path"].unique().tolist()
    print(f"Total test images: {len(unique_images)}")

    # ========== V17 REGRESSOR PREDICTIONS ==========
    print("\n--- V17 Regressor Predictions (5 seeds × 5 folds) ---")

    all_v17_preds = []  # Will store predictions in log space

    for seed in CONFIG["seeds"]:
        for fold in range(CONFIG["n_folds"]):
            # Skip corrupted folds
            if fold in CONFIG.get("skip_folds", []):
                print(f"Skipping fold {fold} (corrupted)")
                continue

            weight_path = V17_WEIGHTS_DIR / f"dinov2_v17_seed{seed}_fold{fold}.pth"
            if not weight_path.exists():
                print(f"WARNING: {weight_path} not found, skipping")
                continue

            print(f"Loading seed={seed}, fold={fold}...")

            # Load model
            model = DINOv2ThreeStream(
                CONFIG["model_name"],
                n_targets=CONFIG["n_targets"],
                hidden_dim=CONFIG["hidden_dim"],
                proj_dim=CONFIG["proj_dim"],
                patch_hidden=CONFIG["patch_hidden"],
                dropout=CONFIG["dropout"],
                token_dropout=CONFIG["token_dropout"],
                unfreeze_layers=CONFIG["unfreeze_layers"],
                saliency_temp=CONFIG["saliency_temp"]
            ).to(device)

            state_dict = torch.load(weight_path, map_location=device, weights_only=True)
            model.load_state_dict(state_dict)
            model.eval()

            # Run inference
            fold_preds = {}
            with torch.no_grad():
                for img_path in tqdm(unique_images, desc=f"V17 s{seed}f{fold}", leave=False):
                    full_path = DATA_DIR / img_path
                    left, center, right = load_and_preprocess_3stream(full_path, CONFIG["img_size"])
                    left, center, right = left.to(device), center.to(device), right.to(device)

                    pred = model(left, center, right, training=False)
                    pred = pred.cpu().numpy()[0]  # [3] - Clover, Dead, Green
                    pred = np.clip(pred, 0, None)  # Ensure non-negative

                    # Store in log space for averaging
                    fold_preds[img_path] = np.log1p(pred)

            all_v17_preds.append(fold_preds)

            # Clean up
            del model, state_dict
            gc.collect()
            torch.cuda.empty_cache()

    # Average in log space, then convert back
    print(f"\nAveraging {len(all_v17_preds)} V17 models in LOG SPACE...")
    v17_final_preds = {}
    for img_path in unique_images:
        log_preds = np.stack([p[img_path] for p in all_v17_preds], axis=0)
        avg_log_pred = np.mean(log_preds, axis=0)
        v17_final_preds[img_path] = np.expm1(avg_log_pred)  # Convert back from log space

    # ========== V24 CLASSIFIER PREDICTIONS ==========
    print("\n--- V24 Classifier Predictions (5 folds) ---")

    all_clf_probs_clover = []
    all_clf_probs_dead = []

    for fold in range(CONFIG["n_folds"]):
        weight_path = V24_WEIGHTS_DIR / f"classifier_v24_fold{fold}.pth"
        if not weight_path.exists():
            print(f"WARNING: {weight_path} not found, skipping")
            continue

        print(f"Loading classifier fold={fold}...")

        model = BinaryClassifier(CONFIG["clf_model_name"]).to(device)
        state_dict = torch.load(weight_path, map_location=device, weights_only=True)
        model.load_state_dict(state_dict)
        model.eval()

        fold_probs_clover = {}
        fold_probs_dead = {}

        with torch.no_grad():
            for img_path in tqdm(unique_images, desc=f"V24 f{fold}", leave=False):
                full_path = DATA_DIR / img_path
                img = load_and_preprocess_classifier(full_path, CONFIG["clf_img_size"])
                img = img.to(device)

                prob_clover, prob_dead = model(img)
                fold_probs_clover[img_path] = prob_clover.cpu().item()
                fold_probs_dead[img_path] = prob_dead.cpu().item()

        all_clf_probs_clover.append(fold_probs_clover)
        all_clf_probs_dead.append(fold_probs_dead)

        del model, state_dict
        gc.collect()
        torch.cuda.empty_cache()

    # Average classifier probabilities
    print(f"\nAveraging {len(all_clf_probs_clover)} classifier folds...")
    clf_probs = {}
    for img_path in unique_images:
        avg_prob_clover = np.mean([p[img_path] for p in all_clf_probs_clover])
        avg_prob_dead = np.mean([p[img_path] for p in all_clf_probs_dead])
        clf_probs[img_path] = (avg_prob_clover, avg_prob_dead)

    # ========== APPLY GATING ==========
    print(f"\n--- Applying {CONFIG['gating_mode'].upper()} Gating ---")

    gated_preds = {}
    for img_path in unique_images:
        pred = v17_final_preds[img_path]  # [Clover, Dead, Green]
        prob_clover, prob_dead = clf_probs[img_path]

        if CONFIG["gating_mode"] == "soft":
            # Soft gating: multiply by probability
            gated_clover = pred[0] * prob_clover
            gated_dead = pred[1] * prob_dead
            gated_green = pred[2]  # No gating for green (always present)
        else:
            # Hard gating: zero if prob < threshold
            gated_clover = pred[0] if prob_clover > CONFIG["gating_threshold"] else 0.0
            gated_dead = pred[1] if prob_dead > CONFIG["gating_threshold"] else 0.0
            gated_green = pred[2]

        gated_preds[img_path] = {
            "Dry_Clover_g": float(gated_clover),
            "Dry_Dead_g": float(gated_dead),
            "Dry_Green_g": float(gated_green),
            "Dry_Total_g": float(gated_clover + gated_dead + gated_green),
            "GDM_g": float(gated_green + gated_clover),
        }

    # ========== CREATE SUBMISSION ==========
    print("\n--- Creating Submission ---")

    submission = []
    for _, row in test_df.iterrows():
        sample_id = row["sample_id"]
        img_path = row["image_path"]
        target_name = row["target_name"]
        pred_value = gated_preds[img_path][target_name]
        submission.append({"sample_id": sample_id, "target": pred_value})

    submission_df = pd.DataFrame(submission)
    submission_df.to_csv("submission.csv", index=False)

    print(f"\nSubmission saved: {len(submission_df)} rows")
    print(submission_df.head(10))

    # Show some predictions
    print("\n--- Sample Predictions ---")
    for img_path in list(unique_images)[:5]:
        p = gated_preds[img_path]
        c, d = clf_probs[img_path]
        print(f"{img_path}: Clover={p['Dry_Clover_g']:.2f} (prob={c:.3f}), "
              f"Dead={p['Dry_Dead_g']:.2f} (prob={d:.3f}), Green={p['Dry_Green_g']:.2f}")


if __name__ == "__main__":
    run_inference()
