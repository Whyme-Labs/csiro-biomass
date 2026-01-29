"""
DINOv2 Multi-Task NDVI Submission
=================================
Uses biomass head only (NDVI head is discarded at inference).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm

# Kaggle paths
DATA_DIR = Path("/kaggle/input/csiro-biomass")
WEIGHTS_DIR = Path("/kaggle/input/dinov2-multitask-ndvi-weights")
OUTPUT_DIR = Path("/kaggle/working")

# Config (must match training)
CONFIG = {
    "img_size": 512,
    "n_biomass_targets": 3,
    "n_ndvi_targets": 1,
    "hidden_dim": 512,
    "proj_dim": 256,
    "dropout": 0.1,
    "model_name": "facebook/dinov2-large",
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")


# ============================================================================
# Model (same as training, but we only use biomass head at inference)
# ============================================================================
class DINOv2MultiTask(nn.Module):
    def __init__(self, model_name, n_biomass=3, n_ndvi=1, hidden_dim=512,
                 proj_dim=256, dropout=0.1):
        super().__init__()

        from transformers import AutoModel

        self.backbone = AutoModel.from_pretrained(model_name)
        self.embed_dim = self.backbone.config.hidden_size

        self.feat_proj = nn.Sequential(
            nn.Linear(self.embed_dim, proj_dim),
            nn.LayerNorm(proj_dim),
            nn.GELU(),
        )

        self.view_gate = nn.Sequential(
            nn.Linear(proj_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 3),
        )

        # HEAD A: Biomass (main task) - USED AT INFERENCE
        self.biomass_head = nn.Sequential(
            nn.Linear(proj_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_biomass),
        )

        # HEAD B: NDVI (auxiliary) - NOT USED AT INFERENCE
        self.ndvi_head = nn.Sequential(
            nn.Linear(proj_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, n_ndvi),
        )

        # Uncertainty params (not used at inference)
        self.log_var_biomass = nn.Parameter(torch.zeros(1))
        self.log_var_ndvi = nn.Parameter(torch.zeros(1))

    def forward_single(self, x):
        outputs = self.backbone(x)
        cls_token = outputs.last_hidden_state[:, 0]
        return self.feat_proj(cls_token)

    def forward(self, left, center, right):
        feat_left = self.forward_single(left)
        feat_center = self.forward_single(center)
        feat_right = self.forward_single(right)

        concat = torch.cat([feat_left, feat_center, feat_right], dim=-1)
        gate_logits = self.view_gate(concat)
        gate_weights = F.softmax(gate_logits, dim=-1)

        stacked = torch.stack([feat_left, feat_center, feat_right], dim=1)
        fused = (stacked * gate_weights.unsqueeze(-1)).sum(dim=1)

        # Only return biomass at inference!
        return self.biomass_head(fused)


# ============================================================================
# Preprocessing
# ============================================================================
MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])


def preprocess_image(img_path, img_size=512):
    """Load and preprocess image into 3 views."""
    img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
    H, W = img.shape[:2]

    if W >= 2 * H:
        crop_size = H
        left = img[:, :crop_size, :]
        center_start = (W - crop_size) // 2
        center = img[:, center_start:center_start + crop_size, :]
        right = img[:, W - crop_size:, :]
    else:
        left = center = right = img

    def process(crop):
        crop = cv2.resize(crop, (img_size, img_size))
        crop = (crop.astype(np.float32) / 255.0 - MEAN) / STD
        return torch.from_numpy(crop.transpose(2, 0, 1)).float()

    return process(left), process(center), process(right)


# ============================================================================
# Main
# ============================================================================
def main():
    # Load test data
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    print(f"Test samples: {len(test_df)}")

    test_images = test_df["image_path"].unique().tolist()
    print(f"Test images: {len(test_images)}")

    # Ensemble predictions from all folds
    all_fold_preds = {img: [] for img in test_images}

    for fold in range(5):
        print(f"\nFold {fold}")
        weight_path = WEIGHTS_DIR / f"dinov2_multitask_ndvi_fold{fold}.pth"

        if not weight_path.exists():
            print(f"  Weight not found: {weight_path}")
            continue

        # Load model
        model = DINOv2MultiTask(
            CONFIG["model_name"],
            n_biomass=CONFIG["n_biomass_targets"],
            n_ndvi=CONFIG["n_ndvi_targets"],
            hidden_dim=CONFIG["hidden_dim"],
            proj_dim=CONFIG["proj_dim"],
            dropout=CONFIG["dropout"],
        ).to(device)

        state_dict = torch.load(weight_path, map_location=device)
        model.load_state_dict(state_dict)
        model.eval()
        print(f"  Loaded weights from {weight_path}")

        # Predict
        with torch.no_grad():
            for img_path in tqdm(test_images, desc=f"  Fold {fold}"):
                full_path = DATA_DIR / img_path
                left, center, right = preprocess_image(full_path, CONFIG["img_size"])

                left = left.unsqueeze(0).to(device)
                center = center.unsqueeze(0).to(device)
                right = right.unsqueeze(0).to(device)

                with torch.cuda.amp.autocast():
                    pred = model(left, center, right)

                pred = pred.cpu().numpy()[0]  # [3] = Clover, Dead, Green
                all_fold_preds[img_path].append(pred)

        # Clear memory
        del model
        torch.cuda.empty_cache()

    # Average predictions across folds
    image_predictions = {}
    for img_path in test_images:
        preds = np.array(all_fold_preds[img_path])
        mean_pred = preds.mean(axis=0)

        # Clamp to non-negative
        mean_pred = np.clip(mean_pred, 0, None)

        # Compute derived targets
        clover = mean_pred[0]
        dead = mean_pred[1]
        green = mean_pred[2]
        total = clover + dead + green
        gdm = total * 0.2  # Approximate GDM

        image_predictions[img_path] = {
            "Dry_Clover_g": float(clover),
            "Dry_Dead_g": float(dead),
            "Dry_Green_g": float(green),
            "Dry_Total_g": float(total),
            "GDM_g": float(gdm),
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
    submission_df.to_csv(OUTPUT_DIR / "submission.csv", index=False)
    print(f"\nSubmission saved: {len(submission_df)} rows")
    print(submission_df.head(10))


if __name__ == "__main__":
    main()
