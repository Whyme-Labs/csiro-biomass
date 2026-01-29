"""
DINOv3 SAT-493M Submission
==========================
5-fold ensemble using satellite-pretrained DINOv3.
CV: 0.7493
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import cv2
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm
import gc

# Paths
DATA_DIR = Path("/kaggle/input/csiro-biomass")
WEIGHTS_DIR = Path("/kaggle/input/dinov3-sat493m-weights")

# Local backbone path (uploaded to dataset, no internet needed)
BACKBONE_DIR = WEIGHTS_DIR  # backbone_config.json and backbone_model.safetensors are here

# Config - must match training exactly
CONFIG = {
    "img_size": 576,
    "n_targets": 3,
    "hidden_dim": 512,
    "proj_dim": 256,
    "dropout": 0.1,
    "num_register_tokens": 4,
    "num_query_tokens": 4,
    "num_attn_heads": 4,
    "attn_dropout": 0.1,
    "gate_temp": 1.0,
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")


class DINOv3NativeHeadFineTuned(nn.Module):
    """V6: SAT-493M pretrained DINOv3 with native aggregation."""

    def __init__(self, backbone_dir, n_targets=3, hidden_dim=512, proj_dim=256,
                 dropout=0.1, num_register_tokens=4, num_query_tokens=4,
                 num_attn_heads=4, attn_dropout=0.1, gate_temp=1.0):
        super().__init__()

        from transformers import AutoModel, AutoConfig

        # Load from local directory (no internet needed)
        print(f"Loading DINOv3 backbone from local: {backbone_dir}")
        config = AutoConfig.from_pretrained(
            backbone_dir,
            local_files_only=True,
        )
        self.backbone = AutoModel.from_pretrained(
            backbone_dir,
            config=config,
            local_files_only=True,
            torch_dtype=torch.float32,
        )
        self.embed_dim = self.backbone.config.hidden_size
        self.n_targets = n_targets
        self.num_register_tokens = num_register_tokens
        self.gate_temp = gate_temp

        print(f"DINOv3 embed_dim: {self.embed_dim}")

        # Projection layer
        self.proj = nn.Sequential(
            nn.LayerNorm(self.embed_dim),
            nn.Linear(self.embed_dim, proj_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Learned patch gating
        self.patch_gate = nn.Sequential(
            nn.Linear(proj_dim, proj_dim // 4),
            nn.GELU(),
            nn.Linear(proj_dim // 4, 1),
        )

        # Cross-attention probe
        self.query_tokens = nn.Parameter(torch.randn(1, num_query_tokens, proj_dim) * 0.02)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=proj_dim,
            num_heads=num_attn_heads,
            dropout=attn_dropout,
            batch_first=True
        )
        self.cross_attn_norm = nn.LayerNorm(proj_dim)

        # Pooled dim: CLS + reg_mean + patch_attn + query_mean = 4 * proj_dim
        pooled_dim = proj_dim * 4

        # Regression heads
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

        # Split tokens
        cls_token = hidden[:, 0]
        reg_tokens = hidden[:, 1:1+R]
        patch_tokens = hidden[:, 1+R:]

        # Project
        cls_proj = self.proj(cls_token)
        reg_proj = self.proj(reg_tokens)
        patch_proj = self.proj(patch_tokens)

        # Register pooling
        reg_mean = reg_proj.mean(dim=1)

        # Learned patch weighting
        gate_logits = self.patch_gate(patch_proj)
        gate_weights = F.softmax(gate_logits / self.gate_temp, dim=1)
        patch_attn = (gate_weights * patch_proj).sum(dim=1)

        # Cross-attention probe
        kv_tokens = torch.cat([reg_proj, patch_proj], dim=1)
        queries = self.query_tokens.expand(B, -1, -1)
        attn_out, _ = self.cross_attn(queries, kv_tokens, kv_tokens)
        attn_out = self.cross_attn_norm(queries + attn_out)
        query_mean = attn_out.mean(dim=1)

        pooled = torch.cat([cls_proj, reg_mean, patch_attn, query_mean], dim=1)
        return pooled

    def forward(self, left_img, center_img, right_img, training=True):
        pooled_left = self._extract_features(left_img)
        pooled_center = self._extract_features(center_img)
        pooled_right = self._extract_features(right_img)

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

        return {'pred': mu_fused}


class TestDataset3Stream(Dataset):
    def __init__(self, image_paths, data_dir, img_size=576):
        self.image_paths = image_paths
        self.data_dir = Path(data_dir)
        self.img_size = img_size
        self.mean = np.array([0.485, 0.456, 0.406])
        self.std = np.array([0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        img = cv2.cvtColor(cv2.imread(str(self.data_dir / img_path)), cv2.COLOR_BGR2RGB)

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
            crop = cv2.resize(crop, (self.img_size, self.img_size))
            crop = crop.astype(np.float32) / 255.0
            crop = (crop - self.mean) / self.std
            crop = crop.transpose(2, 0, 1)
            return torch.from_numpy(crop).float()

        return {
            "left": process_crop(left_crop),
            "center": process_crop(center_crop),
            "right": process_crop(right_crop),
            "image_path": img_path
        }


def collate_fn(batch):
    return {
        "left": torch.stack([b["left"] for b in batch]),
        "center": torch.stack([b["center"] for b in batch]),
        "right": torch.stack([b["right"] for b in batch]),
        "image_path": [b["image_path"] for b in batch]
    }


@torch.no_grad()
def predict_fold(model, dataloader, device):
    model.eval()
    predictions = {}

    for batch in tqdm(dataloader, desc="Predicting"):
        left = batch["left"].to(device)
        center = batch["center"].to(device)
        right = batch["right"].to(device)
        paths = batch["image_path"]

        outputs = model(left, center, right, training=False)
        preds = outputs['pred'].cpu().numpy()

        for i, path in enumerate(paths):
            predictions[path] = preds[i]

    return predictions


def main():
    # Load test data
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    test_images = test_df["image_path"].unique().tolist()
    print(f"Test images: {len(test_images)}")

    # Create dataloader
    test_dataset = TestDataset3Stream(test_images, DATA_DIR, CONFIG["img_size"])
    test_loader = DataLoader(
        test_dataset, batch_size=1, shuffle=False,
        num_workers=2, pin_memory=True, collate_fn=collate_fn
    )

    # Ensemble predictions
    all_predictions = {}

    for fold in range(5):
        print(f"\n=== Fold {fold} ===")
        weight_path = WEIGHTS_DIR / f"dinov3_vitl_3stream_v6_sat493m_fold{fold}.pth"

        if not weight_path.exists():
            print(f"Weight file not found: {weight_path}")
            continue

        # Create model from local backbone
        model = DINOv3NativeHeadFineTuned(
            str(BACKBONE_DIR),  # Local path to backbone
            n_targets=CONFIG["n_targets"],
            hidden_dim=CONFIG["hidden_dim"],
            proj_dim=CONFIG["proj_dim"],
            dropout=CONFIG["dropout"],
            num_register_tokens=CONFIG["num_register_tokens"],
            num_query_tokens=CONFIG["num_query_tokens"],
            num_attn_heads=CONFIG["num_attn_heads"],
            attn_dropout=CONFIG["attn_dropout"],
            gate_temp=CONFIG["gate_temp"],
        ).to(device)

        # Load fine-tuned weights
        state_dict = torch.load(weight_path, map_location=device)
        model.load_state_dict(state_dict)
        print(f"Loaded weights from {weight_path}")

        # Predict
        fold_preds = predict_fold(model, test_loader, device)

        for path, pred in fold_preds.items():
            if path not in all_predictions:
                all_predictions[path] = []
            all_predictions[path].append(pred)

        # Clear memory
        del model, state_dict
        gc.collect()
        torch.cuda.empty_cache()

    # Average predictions
    image_predictions = {}
    target_cols = ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]

    for path, preds_list in all_predictions.items():
        avg_pred = np.mean(preds_list, axis=0)
        # Compute derived targets
        clover, dead, green = avg_pred[0], avg_pred[1], avg_pred[2]
        gdm = clover + green
        total = clover + dead + green

        image_predictions[path] = {
            "Dry_Clover_g": float(clover),
            "Dry_Dead_g": float(dead),
            "Dry_Green_g": float(green),
            "GDM_g": float(gdm),
            "Dry_Total_g": float(total),
        }

    # Create submission
    submission = []
    for _, row in test_df.iterrows():
        sample_id = row["sample_id"]
        img_path = row["image_path"]
        target_name = row["target_name"]

        if img_path in image_predictions and target_name in image_predictions[img_path]:
            pred_value = image_predictions[img_path][target_name]
        else:
            pred_value = 0.0

        submission.append({"sample_id": sample_id, "target": pred_value})

    submission_df = pd.DataFrame(submission)
    submission_df.to_csv("submission.csv", index=False)
    print(f"\nSubmission saved: {len(submission_df)} rows")
    print(submission_df.head(10))


if __name__ == "__main__":
    main()
