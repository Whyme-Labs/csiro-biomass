"""
DINOv2 V26 HiRes (770x770) - Inference Script
==============================================
CV: 0.8029 (highest among V17 variants!)
Key: Higher resolution (770px vs 518px) for better texture discrimination
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import cv2
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
import gc
import warnings
warnings.filterwarnings("ignore")

print("=" * 60)
print("DINOv2 V26 HiRes (770x770) Inference")
print("=" * 60)

# Configuration (must match training!)
CONFIG = {
    "img_size": 770,  # 55 * 14 = 770
    "n_targets": 3,
    "hidden_dim": 512,
    "proj_dim": 256,
    "patch_hidden": 128,
    "dropout": 0.1,
    "token_dropout": 0.3,
    "unfreeze_layers": 4,
    "saliency_temp": 0.1,
    "model_name": "vit_large_patch14_dinov2.lvd142m",
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# Paths
DATA_DIR = Path("/kaggle/input/csiro-biomass")
WEIGHTS_DIR = Path("/kaggle/input/dinov2-v26-hires-weights")
PRETRAINED_DIR = Path("/kaggle/input/dinov2-large-pretrained")


class DINOv2ThreeStream(nn.Module):
    """DINOv2 3-stream with high resolution support."""
    def __init__(self, model_name, n_targets=3, hidden_dim=512, proj_dim=256,
                 patch_hidden=128, dropout=0.1, token_dropout=0.3,
                 unfreeze_layers=4, saliency_temp=0.1, img_size=770):
        super().__init__()

        # Load DINOv2 backbone
        self.backbone = timm.create_model(
            model_name,
            pretrained=False,
            num_classes=0,
            img_size=img_size
        )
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

        patch_norms = patch_tokens.norm(dim=-1)
        patch_norms = patch_norms.clamp_min(1e-9)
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
        sal_left = saliency_left
        sal_center = saliency_center
        sal_right = saliency_right

        patch_pred_left = torch.einsum('bn,bnt->bt', sal_left, density_left)
        patch_pred_center = torch.einsum('bn,bnt->bt', sal_center, density_center)
        patch_pred_right = torch.einsum('bn,bnt->bt', sal_right, density_right)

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


def load_pretrained_backbone(model):
    """Load pretrained DINOv2 weights."""
    pretrained_path = PRETRAINED_DIR / "dinov2_vitl14_pretrain.pth"
    if pretrained_path.exists():
        print(f"  Loading pretrained backbone from {pretrained_path}")
        state = torch.load(pretrained_path, map_location="cpu")
        # Only load backbone weights
        backbone_state = {k: v for k, v in state.items() if not k.startswith("head")}
        msg = model.backbone.load_state_dict(backbone_state, strict=False)
        print(f"  Loaded backbone: {len(backbone_state)} keys")
    else:
        print("  WARNING: Pretrained backbone not found, using random init")


def extract_3_crops(img, img_size):
    """Extract left, center, right crops from panorama."""
    h, w = img.shape[:2]

    # Calculate crop positions (same as training)
    crop_w = int(w / 3)
    positions = [
        (0, crop_w),  # Left
        (w // 2 - crop_w // 2, w // 2 + crop_w // 2),  # Center
        (w - crop_w, w),  # Right
    ]

    crops = []
    for x1, x2 in positions:
        crop = img[:, x1:x2]
        crop = cv2.resize(crop, (img_size, img_size))
        crops.append(crop)

    return crops


def preprocess_image(img, img_size):
    """Preprocess image for inference."""
    # ImageNet normalization
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    # Extract 3 crops
    crops = extract_3_crops(img, img_size)

    processed = []
    for crop in crops:
        crop = crop.astype(np.float32) / 255.0
        crop = (crop - mean) / std
        crop = crop.transpose(2, 0, 1)  # HWC -> CHW
        processed.append(torch.from_numpy(crop).float())

    return processed


# Load test data
test_df = pd.read_csv(DATA_DIR / "test.csv")
test_images = test_df["image_path"].unique().tolist()
print(f"Test images: {len(test_images)}")

# Initialize predictions storage
all_preds = {img: [] for img in test_images}

# Run inference for each fold
for fold in range(5):
    print(f"\n--- Fold {fold} ---")

    # Create model
    model = DINOv2ThreeStream(
        model_name=CONFIG["model_name"],
        n_targets=CONFIG["n_targets"],
        hidden_dim=CONFIG["hidden_dim"],
        proj_dim=CONFIG["proj_dim"],
        patch_hidden=CONFIG["patch_hidden"],
        dropout=CONFIG["dropout"],
        token_dropout=CONFIG["token_dropout"],
        img_size=CONFIG["img_size"],
    ).to(device)

    # Load pretrained backbone
    load_pretrained_backbone(model)

    # Load fold weights
    weights_path = WEIGHTS_DIR / f"dinov2_v26_hires_fold{fold}.pth"
    state = torch.load(weights_path, map_location=device)
    model.load_state_dict(state)
    print(f"  Loaded fold {fold} weights: {len(state)} keys")

    model.eval()

    # Run inference
    with torch.no_grad():
        for img_path in tqdm(test_images, desc=f"Fold {fold}"):
            # Load image
            full_path = DATA_DIR / img_path
            img = cv2.imread(str(full_path))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            # Preprocess
            left, center, right = preprocess_image(img, CONFIG["img_size"])
            left = left.unsqueeze(0).to(device)
            center = center.unsqueeze(0).to(device)
            right = right.unsqueeze(0).to(device)

            # Predict
            pred = model(left, center, right, training=False)
            all_preds[img_path].append(pred.cpu().numpy().squeeze())

    # Cleanup
    del model
    gc.collect()
    torch.cuda.empty_cache()

# Average predictions across folds
print("\nAveraging predictions across folds...")
final_preds = {}
for img_path, preds in all_preds.items():
    final_preds[img_path] = np.mean(preds, axis=0)

print(f"Final predictions shape: ({len(final_preds)}, 3)")

# Create submission
# Target order in training: ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]
target_idx = {
    "Dry_Clover_g": 0,
    "Dry_Dead_g": 1,
    "Dry_Green_g": 2,
}

submission = []
for _, row in test_df.iterrows():
    sample_id = row["sample_id"]
    img_path = row["image_path"]
    target_name = row["target_name"]

    pred = final_preds[img_path]

    if target_name in target_idx:
        pred_value = float(pred[target_idx[target_name]])
    elif target_name == "Dry_Total_g":
        # Sum of all 3 components
        pred_value = float(pred.sum())
    elif target_name == "GDM_g":
        # GDM = Green + Clover (living biomass)
        pred_value = float(pred[target_idx["Dry_Green_g"]] + pred[target_idx["Dry_Clover_g"]])
    else:
        pred_value = 0.0

    # Clamp to positive
    pred_value = max(0.0, pred_value)

    submission.append({
        "sample_id": sample_id,
        "target": pred_value,
    })

submission_df = pd.DataFrame(submission)
submission_df.to_csv("submission.csv", index=False)

print(f"\nSubmission saved! Shape: {submission_df.shape}")
print(submission_df.head())
