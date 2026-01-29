"""
DINOv2 2-Stream V7c Inference - Self-Attention Head
====================================================
FIXED: Now loads finetuned backbone layers, not just the head!
"""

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

# Paths
DATA_DIR = Path("/kaggle/input/csiro-biomass")
WEIGHTS_DIR = Path("/kaggle/input/dinov2-2stream-v7c-weights")
DINOV2_DIR = Path("/kaggle/input/dinov2-large-pretrained")

# Config - MUST match training exactly
CONFIG = {
    "img_size": 518,
    "n_targets": 3,
    "hidden_dim": 768,
    "dropout": 0.15,
    "n_folds": 5,
    "gem_p": 3.0,
    "num_attn_heads": 8,
    "unfreeze_layers": 4,
}

MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])


# GeM Pooling
class GeM(nn.Module):
    def __init__(self, p=3.0, eps=1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x):
        return x.clamp(min=self.eps).pow(self.p).mean(dim=1).pow(1.0 / self.p)


# Self-Attention Head
class SelfAttentionHead(nn.Module):
    def __init__(self, embed_dim, num_heads=8, hidden_dim=768, n_targets=3, dropout=0.15):
        super().__init__()
        self.embed_dim = embed_dim

        # Project to hidden_dim
        self.input_proj = nn.Linear(embed_dim, hidden_dim)

        # Learnable position embeddings for 4 tokens
        self.pos_embed = nn.Parameter(torch.zeros(1, 4, hidden_dim))

        # Self-attention
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )

        # FFN with residual
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Dropout(dropout),
        )

        # Final head
        self.norm3 = nn.LayerNorm(hidden_dim)
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout / 2),
            nn.Linear(hidden_dim, n_targets),
        )

    def forward(self, left_cls, left_gem, right_cls, right_gem):
        # Stack as sequence: [B, 4, embed_dim]
        x = torch.stack([left_cls, left_gem, right_cls, right_gem], dim=1)

        # Project to hidden_dim
        x = self.input_proj(x)

        # Add position embeddings
        x = x + self.pos_embed

        # Self-attention with pre-norm
        normed = self.norm1(x)
        attn_out, _ = self.self_attn(normed, normed, normed)
        x = x + attn_out

        # FFN with residual
        x = x + self.ffn(self.norm2(x))

        # Final normalization and output
        x = self.norm3(x)
        x = x.flatten(1)
        return self.output_proj(x)


# Full Model matching training architecture
class DINOv2TwoStreamV7c(nn.Module):
    def __init__(self, backbone, n_targets=3, hidden_dim=768, dropout=0.15,
                 gem_p=3.0, num_attn_heads=8):
        super().__init__()
        self.backbone = backbone
        self.embed_dim = backbone.config.hidden_size

        self.gem_pool = GeM(p=gem_p)
        self.head = SelfAttentionHead(
            embed_dim=self.embed_dim,
            num_heads=num_attn_heads,
            hidden_dim=hidden_dim,
            n_targets=n_targets,
            dropout=dropout
        )

    def forward(self, x_left, x_right):
        out_left = self.backbone(pixel_values=x_left)
        out_right = self.backbone(pixel_values=x_right)

        left_tokens = out_left.last_hidden_state
        right_tokens = out_right.last_hidden_state

        left_cls = left_tokens[:, 0]
        left_patches = left_tokens[:, 1:]
        right_cls = right_tokens[:, 0]
        right_patches = right_tokens[:, 1:]

        left_gem = self.gem_pool(left_patches)
        right_gem = self.gem_pool(right_patches)

        return self.head(left_cls, left_gem, right_cls, right_gem)


def split_into_two_squares(img):
    H, W = img.shape[:2]
    if W >= H:
        return img[:, :H, :], img[:, W-H:, :]
    return img[:W, :, :], img[H-W:, :, :]


def preprocess_image(img_path, img_size):
    img = cv2.imread(str(img_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    x_left, x_right = split_into_two_squares(img)
    x_left = cv2.resize(x_left, (img_size, img_size))
    x_right = cv2.resize(x_right, (img_size, img_size))

    def to_tensor(x):
        x = x.astype(np.float32) / 255.0
        x = (x - MEAN) / STD
        return torch.tensor(x.transpose(2, 0, 1), dtype=torch.float32)

    return to_tensor(x_left).unsqueeze(0), to_tensor(x_right).unsqueeze(0)


def main():
    print("=" * 60)
    print("DINOv2 2-Stream V7c (Self-Attention Head) Inference")
    print("FIXED: Loading finetuned backbone layers!")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load test data
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    test_images = test_df["image_path"].unique().tolist()
    print(f"Test images: {len(test_images)}")

    # Check available folds
    available_folds = []
    for fold in range(CONFIG["n_folds"]):
        weight_path = WEIGHTS_DIR / f"dinov2_2stream_v7c_fold{fold}.pth"
        if weight_path.exists():
            available_folds.append(fold)
    print(f"Available folds: {available_folds}")

    # Predict with each fold
    all_fold_preds = []

    for fold in available_folds:
        print(f"\n--- Fold {fold} ---")
        gc.collect()
        torch.cuda.empty_cache()

        try:
            # Load DINOv2-Large backbone fresh for each fold
            print("Loading DINOv2-Large backbone...")
            from transformers import Dinov2Model

            try:
                backbone = Dinov2Model.from_pretrained(str(DINOV2_DIR))
            except:
                backbone = Dinov2Model.from_pretrained("facebook/dinov2-large")

            # Create full model
            model = DINOv2TwoStreamV7c(
                backbone=backbone,
                n_targets=CONFIG["n_targets"],
                hidden_dim=CONFIG["hidden_dim"],
                dropout=CONFIG["dropout"],
                gem_p=CONFIG["gem_p"],
                num_attn_heads=CONFIG["num_attn_heads"]
            )

            # Load FULL checkpoint (includes finetuned backbone layers!)
            weight_path = WEIGHTS_DIR / f"dinov2_2stream_v7c_fold{fold}.pth"
            checkpoint = torch.load(weight_path, map_location="cpu")

            # Debug: show what keys are in checkpoint
            backbone_keys = [k for k in checkpoint.keys() if k.startswith("backbone.")]
            gem_keys = [k for k in checkpoint.keys() if k.startswith("gem_pool.")]
            head_keys = [k for k in checkpoint.keys() if k.startswith("head.")]
            print(f"  Checkpoint: {len(backbone_keys)} backbone, {len(gem_keys)} gem_pool, {len(head_keys)} head keys")

            # Load full state dict
            model.load_state_dict(checkpoint, strict=False)
            print(f"  Loaded full model weights (including finetuned backbone)")

            model = model.to(device).half()
            model.eval()

            # Predict
            fold_preds = []

            with torch.no_grad(), torch.cuda.amp.autocast():
                for img_path in tqdm(test_images, desc=f"Fold {fold}"):
                    full_path = DATA_DIR / img_path
                    x_left, x_right = preprocess_image(full_path, CONFIG["img_size"])
                    x_left = x_left.to(device).half()
                    x_right = x_right.to(device).half()

                    pred = model(x_left, x_right)
                    fold_preds.append(pred.cpu().float().numpy()[0])

            all_fold_preds.append(np.array(fold_preds))

            del model, backbone
            gc.collect()
            torch.cuda.empty_cache()

        except Exception as e:
            print(f"Fold {fold} failed: {e}")
            import traceback
            traceback.print_exc()
            gc.collect()
            torch.cuda.empty_cache()
            continue

    # Ensemble predictions
    print("\nEnsembling predictions...")
    avg_preds = np.mean(all_fold_preds, axis=0)
    avg_preds = np.clip(avg_preds, 0, None)

    # Build image predictions dict
    image_predictions = {}
    for i, img_path in enumerate(test_images):
        pred = avg_preds[i]
        pred_clover = pred[0]
        pred_dead = pred[1]
        pred_green = pred[2]
        pred_gdm = pred_green + pred_clover
        pred_total = pred_green + pred_dead + pred_clover

        image_predictions[img_path] = {
            "Dry_Clover_g": float(pred_clover),
            "Dry_Dead_g": float(pred_dead),
            "Dry_Green_g": float(pred_green),
            "GDM_g": float(pred_gdm),
            "Dry_Total_g": float(pred_total),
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
    print(submission_df.head())


if __name__ == "__main__":
    main()
