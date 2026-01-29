"""
DINOv2 V22 - MDN-Style Mixture Fusion
Kaggle Submission Script
"""

import os
import gc
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
import timm
import warnings
warnings.filterwarnings("ignore")

# Kaggle paths
if os.path.exists("/kaggle/input"):
    DATA_DIR = Path("/kaggle/input/csiro-biomass")
    WEIGHTS_DIR = Path("/kaggle/input/dinov2-v22-weights")
    BACKBONE_DIR = Path("/kaggle/input/dinov2-large-pretrained")
else:
    DATA_DIR = Path("/data")
    WEIGHTS_DIR = Path("/data")
    BACKBONE_DIR = Path("/data")

CONFIG = {
    "img_size": 518,
    "n_targets": 3,
    "hidden_dim": 512,
    "proj_dim": 256,
    "patch_hidden": 128,
    "dropout": 0.1,
    "model_name": "vit_large_patch14_dinov2.lvd142m",
    "n_folds": 5,
    "temperature": 1.0,  # V22: Gating temperature
}


class DINOv2V22(nn.Module):
    """
    DINOv2 V22: MDN-Style Mixture Fusion.
    Same architecture as training, but without auxiliary heads.
    """
    def __init__(self, backbone, n_targets=3, hidden_dim=512, proj_dim=256,
                 patch_hidden=128, dropout=0.1, temperature=1.0):
        super().__init__()

        self.backbone = backbone
        self.embed_dim = backbone.embed_dim
        self.n_targets = n_targets
        self.temperature = temperature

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

        # Pooled dim: CLS + avg + saliency = 3 * proj_dim
        pooled_dim = proj_dim * 3

        # SHARED heteroscedastic heads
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

        # V22: Gating network for mixture weights
        self.gating_net = nn.Sequential(
            nn.Linear(pooled_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 3)
        )

    def _extract_features(self, x):
        """Extract features with norm-based saliency."""
        features = self.backbone.forward_features(x)

        if hasattr(self.backbone, 'num_prefix_tokens'):
            cls_token = features[:, 0]
            patch_tokens = features[:, self.backbone.num_prefix_tokens:]
        else:
            cls_token = features[:, 0]
            patch_tokens = features[:, 1:]

        # Norm-based saliency
        patch_norms = patch_tokens.norm(dim=-1)
        patch_norms = patch_norms.clamp_min(1e-9)
        saliency_weights = patch_norms / patch_norms.sum(dim=-1, keepdim=True)

        # Project
        patch_proj = self.proj_layer(patch_tokens)
        cls_proj = self.proj_layer(cls_token)

        # Pooling
        avg_pool = patch_proj.mean(dim=1)
        saliency_pool = torch.einsum('bn,bnd->bd', saliency_weights, patch_proj)

        pooled = torch.cat([cls_proj, avg_pool, saliency_pool], dim=1)

        return pooled, patch_proj, saliency_weights

    def forward(self, left_img, center_img, right_img):
        """Forward pass for inference with MDN mixture fusion."""
        # Extract features for all three crops
        pooled_left, patches_left, saliency_left = self._extract_features(left_img)
        pooled_center, patches_center, saliency_center = self._extract_features(center_img)
        pooled_right, patches_right, saliency_right = self._extract_features(right_img)

        # Per-patch density predictions
        density_left = self.density_head(patches_left)
        density_center = self.density_head(patches_center)
        density_right = self.density_head(patches_right)

        # Patch predictions
        patch_pred_left = torch.einsum('bn,bnt->bt', saliency_left, density_left)
        patch_pred_center = torch.einsum('bn,bnt->bt', saliency_center, density_center)
        patch_pred_right = torch.einsum('bn,bnt->bt', saliency_right, density_right)

        # Heteroscedastic predictions
        mu_left = self.mean_head(pooled_left)
        mu_center = self.mean_head(pooled_center)
        mu_right = self.mean_head(pooled_right)

        # Combined mean + patch for each stream
        mu_combined_left = (mu_left + patch_pred_left) / 2
        mu_combined_center = (mu_center + patch_pred_center) / 2
        mu_combined_right = (mu_right + patch_pred_right) / 2

        # V22: Gating network for mixture weights
        gating_input = torch.cat([pooled_left, pooled_center, pooled_right], dim=1)
        gating_logits = self.gating_net(gating_input)
        pi = F.softmax(gating_logits / self.temperature, dim=-1)  # (B, 3)

        # Stack means
        mu_streams = torch.stack([mu_combined_left, mu_combined_center, mu_combined_right], dim=1)  # (B, 3, 3)

        # Mixture mean: pred = Σ π_k * μ_k
        pred = torch.einsum('bk,bkt->bt', pi, mu_streams)  # (B, 3)

        return pred


def load_and_preprocess_3stream(img_path, img_size=518):
    """Load image and extract 3 crops (left, center, right)."""
    img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
    H, W = img.shape[:2]

    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    if W >= 2 * H:
        # Panoramic image: extract 3 crops
        crop_size = H
        left_crop = img[:, :crop_size, :]
        center_start = (W - crop_size) // 2
        center_crop = img[:, center_start:center_start + crop_size, :]
        right_crop = img[:, W - crop_size:, :]
    else:
        # Non-panoramic: use same image for all
        left_crop = center_crop = right_crop = img

    def process_crop(crop):
        crop = cv2.resize(crop, (img_size, img_size))
        crop = (crop.astype(np.float32) / 255.0 - mean) / std
        crop = torch.from_numpy(crop).permute(2, 0, 1).float()
        return crop

    return process_crop(left_crop), process_crop(center_crop), process_crop(right_crop)


def main():
    print("=" * 60)
    print("DINOv2 V22 - MDN-Style Mixture Fusion")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load test data
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    test_images = test_df["image_path"].unique().tolist()
    print(f"Test images: {len(test_images)}")

    # Load backbone once (shared across folds)
    print(f"\nLoading DINOv2 backbone from {BACKBONE_DIR}...")
    backbone = timm.create_model(
        CONFIG["model_name"],
        pretrained=False,
        pretrained_cfg_overlay=dict(file=str(BACKBONE_DIR / "pytorch_model.bin")),
        num_classes=0
    )

    # Collect predictions from all folds
    all_fold_preds = []

    for fold in range(CONFIG["n_folds"]):
        print(f"\n--- Fold {fold} ---")
        weights_path = WEIGHTS_DIR / f"dinov2_v22_fold{fold}.pth"

        if not weights_path.exists():
            print(f"  Weights not found: {weights_path}, skipping...")
            continue

        # Create model
        model = DINOv2V22(
            backbone=backbone,
            n_targets=CONFIG["n_targets"],
            hidden_dim=CONFIG["hidden_dim"],
            proj_dim=CONFIG["proj_dim"],
            patch_hidden=CONFIG["patch_hidden"],
            dropout=CONFIG["dropout"],
            temperature=CONFIG["temperature"],
        ).to(device)

        # Load weights
        state_dict = torch.load(weights_path, map_location=device, weights_only=True)
        # Filter out backbone weights if they're in the checkpoint
        model_state = {k: v for k, v in state_dict.items() if not k.startswith('backbone.')}
        # Also load backbone weights if present
        backbone_state = {k.replace('backbone.', ''): v for k, v in state_dict.items() if k.startswith('backbone.')}
        if backbone_state:
            model.backbone.load_state_dict(backbone_state, strict=False)
        model.load_state_dict(model_state, strict=False)
        model.eval()
        print(f"  Loaded weights: {weights_path.name}")

        fold_preds = {}

        with torch.no_grad():
            for img_path in tqdm(test_images, desc=f"Fold {fold}"):
                full_path = DATA_DIR / img_path
                left, center, right = load_and_preprocess_3stream(full_path, CONFIG["img_size"])

                left = left.unsqueeze(0).to(device)
                center = center.unsqueeze(0).to(device)
                right = right.unsqueeze(0).to(device)

                with torch.cuda.amp.autocast():
                    pred = model(left, center, right)

                pred = pred.cpu().numpy()[0]
                pred = np.clip(pred, 0, None)  # Ensure non-negative

                fold_preds[img_path] = {
                    "Dry_Clover_g": float(pred[0]),
                    "Dry_Dead_g": float(pred[1]),
                    "Dry_Green_g": float(pred[2]),
                }

        all_fold_preds.append(fold_preds)

        # Clear memory
        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Average predictions across folds
    print(f"\nAveraging predictions from {len(all_fold_preds)} folds...")
    final_preds = {}

    for img_path in test_images:
        avg_pred = {
            "Dry_Clover_g": np.mean([fp[img_path]["Dry_Clover_g"] for fp in all_fold_preds]),
            "Dry_Dead_g": np.mean([fp[img_path]["Dry_Dead_g"] for fp in all_fold_preds]),
            "Dry_Green_g": np.mean([fp[img_path]["Dry_Green_g"] for fp in all_fold_preds]),
        }
        # Compute derived targets
        avg_pred["Dry_Total_g"] = avg_pred["Dry_Clover_g"] + avg_pred["Dry_Dead_g"] + avg_pred["Dry_Green_g"]
        avg_pred["GDM_g"] = avg_pred["Dry_Clover_g"] + avg_pred["Dry_Green_g"]
        final_preds[img_path] = avg_pred

    # Create submission
    submission = []
    for _, row in test_df.iterrows():
        sample_id = row["sample_id"]
        img_path = row["image_path"]
        target_name = row["target_name"]
        pred_value = final_preds[img_path][target_name]
        submission.append({"sample_id": sample_id, "target": pred_value})

    submission_df = pd.DataFrame(submission)
    submission_df.to_csv("submission.csv", index=False)
    print(f"\nSubmission saved: {len(submission_df)} rows")
    print(submission_df.head(10))

    # Summary stats
    print("\n--- Prediction Statistics ---")
    for target in ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g", "Dry_Total_g", "GDM_g"]:
        values = [final_preds[img][target] for img in test_images]
        print(f"{target}: mean={np.mean(values):.2f}, std={np.std(values):.2f}, min={np.min(values):.2f}, max={np.max(values):.2f}")


if __name__ == "__main__":
    main()
