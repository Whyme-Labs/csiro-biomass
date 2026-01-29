"""
DINOv2 V22c - VI/EM Responsibilities Gating
Kaggle Submission Script

Key: Gate learned to route based on per-sample fit (responsibilities).
- Uses logit-space residual: w = softmax(log(w_var) + β*gate_logits)
- Gate learned: Right crops most informative, Center least useful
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

# Kaggle paths
if os.path.exists("/kaggle/input"):
    DATA_DIR = Path("/kaggle/input/csiro-biomass")
    WEIGHTS_DIR = Path("/kaggle/input/dinov2-v22c-weights")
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
    "beta": 1.0,  # Full gate influence at inference
}


class DINOv2V22c(nn.Module):
    """
    DINOv2 V22c: VI/EM Responsibilities-based gating.

    Uses logit-space residual: w = softmax(log(w_var) + β*gate_logits)
    """
    def __init__(self, model_name, n_targets=3, hidden_dim=512, proj_dim=256,
                 patch_hidden=128, dropout=0.1):
        super().__init__()

        # Create backbone internally (like V17)
        backbone_path = BACKBONE_DIR / "pytorch_model.bin"
        if backbone_path.exists():
            print(f"Loading DINOv2-Large pretrained from {backbone_path}...")
            self.backbone = timm.create_model(model_name, pretrained=False, num_classes=0)
            state_dict = torch.load(backbone_path, map_location="cpu", weights_only=True)
            self.backbone.load_state_dict(state_dict, strict=False)
        else:
            print("WARNING: Pretrained backbone not found!")
            self.backbone = timm.create_model(model_name, pretrained=False, num_classes=0)

        self.embed_dim = self.backbone.embed_dim
        self.n_targets = n_targets
        self.K = 3

        # Shared layers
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

        # Gating network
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
        """Forward pass with logit-space residual gating."""
        # Extract features
        pooled_left, patches_left, sal_left = self._extract_features(left_img)
        pooled_center, patches_center, sal_center = self._extract_features(center_img)
        pooled_right, patches_right, sal_right = self._extract_features(right_img)

        # Patch predictions
        density_left = self.density_head(patches_left)
        density_center = self.density_head(patches_center)
        density_right = self.density_head(patches_right)

        patch_pred_left = torch.einsum('bn,bnt->bt', sal_left, density_left)
        patch_pred_center = torch.einsum('bn,bnt->bt', sal_center, density_center)
        patch_pred_right = torch.einsum('bn,bnt->bt', sal_right, density_right)

        # Heteroscedastic predictions per stream
        mu_left = self.mean_head(pooled_left)
        mu_center = self.mean_head(pooled_center)
        mu_right = self.mean_head(pooled_right)

        logvar_left = torch.clamp(self.logvar_head(pooled_left), -6, 3)
        logvar_center = torch.clamp(self.logvar_head(pooled_center), -6, 3)
        logvar_right = torch.clamp(self.logvar_head(pooled_right), -6, 3)

        # Combined predictions per stream
        mu_combined_left = (mu_left + patch_pred_left) / 2
        mu_combined_center = (mu_center + patch_pred_center) / 2
        mu_combined_right = (mu_right + patch_pred_right) / 2

        # Stack for fusion
        mu_streams = torch.stack([mu_combined_left, mu_combined_center, mu_combined_right], dim=1)
        logvar_streams = torch.stack([logvar_left, logvar_center, logvar_right], dim=1)

        # Variance weights
        logvar_avg = logvar_streams.mean(dim=-1)
        w_var = torch.exp(-logvar_avg)
        w_var = w_var / (w_var.sum(dim=-1, keepdim=True) + 1e-6)

        # Gate logits (residual on log w_var)
        gating_input = torch.cat([pooled_left, pooled_center, pooled_right], dim=1)
        gate_logits = self.gating_net(gating_input)

        # w_final = softmax(log(w_var) + beta * gate_logits)
        log_wvar = torch.log(w_var + 1e-6)
        w_final = F.softmax(log_wvar + beta * gate_logits, dim=-1)

        # Final prediction
        pred = torch.einsum('bk,bkt->bt', w_final, mu_streams)

        return pred


def preprocess_image(img_path, img_size=518):
    """Preprocess image into 3 crops - using PIL LANCZOS like V17."""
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

    # Resize using PIL LANCZOS
    left_resized = np.array(Image.fromarray(left_crop).resize((img_size, img_size), Image.LANCZOS))
    center_resized = np.array(Image.fromarray(center_crop).resize((img_size, img_size), Image.LANCZOS))
    right_resized = np.array(Image.fromarray(right_crop).resize((img_size, img_size), Image.LANCZOS))

    # Normalize
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    left_norm = (left_resized.astype(np.float32) / 255.0 - mean) / std
    center_norm = (center_resized.astype(np.float32) / 255.0 - mean) / std
    right_norm = (right_resized.astype(np.float32) / 255.0 - mean) / std

    left_t = torch.from_numpy(left_norm.transpose(2, 0, 1)).float()
    center_t = torch.from_numpy(center_norm.transpose(2, 0, 1)).float()
    right_t = torch.from_numpy(right_norm.transpose(2, 0, 1)).float()

    return left_t, center_t, right_t


def main():
    print("=" * 60)
    print("DINOv2 V22c - VI/EM Responsibilities Gating")
    print("  - Learned routing: Right > Left >> Center")
    print("  - Route accuracy: 93.8% during training")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load test data
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    test_images = test_df["image_path"].unique().tolist()
    print(f"Test images: {len(test_images)}")

    # Collect predictions from all folds
    all_fold_preds = []

    for fold in range(CONFIG["n_folds"]):
        print(f"\n--- Fold {fold} ---")
        weights_path = WEIGHTS_DIR / f"dinov2_v22c_fold{fold}.pth"

        if not weights_path.exists():
            print(f"  Weights not found: {weights_path}, skipping...")
            continue

        # Create model
        model = DINOv2V22c(
            model_name=CONFIG["model_name"],
            n_targets=CONFIG["n_targets"],
            hidden_dim=CONFIG["hidden_dim"],
            proj_dim=CONFIG["proj_dim"],
            patch_hidden=CONFIG["patch_hidden"],
            dropout=CONFIG["dropout"]
        ).to(device)

        # Load weights
        state_dict = torch.load(weights_path, map_location=device, weights_only=True)

        model_keys = set(model.state_dict().keys())
        ckpt_keys = set(state_dict.keys())
        missing = model_keys - ckpt_keys
        unexpected = ckpt_keys - model_keys

        if missing:
            print(f"  Missing keys: {len(missing)} (will use pretrained)")
        if unexpected:
            print(f"  Unexpected keys: {len(unexpected)}")

        model.load_state_dict(state_dict, strict=False)
        print(f"  Loaded weights: {weights_path.name} ({len(state_dict)} keys)")

        model.eval()

        fold_preds = []

        with torch.no_grad():
            for img_path in tqdm(test_images, desc=f"Fold {fold}"):
                full_path = DATA_DIR / img_path
                left, center, right = preprocess_image(full_path, CONFIG["img_size"])

                left = left.unsqueeze(0).to(device)
                center = center.unsqueeze(0).to(device)
                right = right.unsqueeze(0).to(device)

                with torch.cuda.amp.autocast():
                    pred = model(left, center, right, beta=CONFIG["beta"])

                pred = torch.clamp(pred, 0, None).cpu().numpy()[0]
                fold_preds.append(pred)

        all_fold_preds.append(np.array(fold_preds))

        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Average predictions across folds
    print(f"\nAveraging predictions from {len(all_fold_preds)} folds...")

    if len(all_fold_preds) > 0:
        final_preds = np.mean(all_fold_preds, axis=0)
    else:
        print("ERROR: No fold predictions!")
        final_preds = np.zeros((len(test_images), 3))

    # Build predictions dict
    image_predictions = {}
    for i, img_path in enumerate(test_images):
        clover, dead, green = final_preds[i]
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
    print("\n--- Prediction Statistics ---")
    for target in ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g", "Dry_Total_g", "GDM_g"]:
        values = [image_predictions[img][target] for img in test_images]
        print(f"{target}: mean={np.mean(values):.2f}, std={np.std(values):.2f}, min={np.min(values):.2f}, max={np.max(values):.2f}")


if __name__ == "__main__":
    main()
