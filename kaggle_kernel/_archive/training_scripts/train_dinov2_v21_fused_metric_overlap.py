"""
DINOv2 V21 - Fused-Only + Metric-Aligned + Overlap Consistency
===============================================================
KEY IMPROVEMENTS over V17/V18:

1. FUSED-ONLY SUPERVISION:
   - V17/V18 supervised each stream (left/center/right) with FULL ground truth
   - Problem: Each stream only sees ~half the vegetation, forcing it to hallucinate
   - V21: Only supervise the FUSED prediction - let streams specialize

2. FULL METRIC-ALIGNED LOG LOSS:
   - Competition metric: 0.1*Clover + 0.1*Dead + 0.1*Green + 0.2*GDM + 0.5*Total (in log1p space)
   - V21: Train directly on this weighted log1p loss

3. OVERLAP CONSISTENCY (Self-Supervised):
   - Left crop (0-1000px) overlaps with Center crop (500-1500px) by 500px
   - Center crop overlaps with Right crop (1000-2000px) by 500px
   - Density predictions in overlapping regions should MATCH
   - This is FREE supervision (no labels needed!)

4. AUXILIARY HEADS (from V18):
   - Height, NDVI regression + Species, State classification
   - Regularize embeddings to encode plant structure

Based on V17 3-stream (0.72 LB) which had best architecture.
"""

import modal
import os

app = modal.App("dinov2-v21-fused-metric-overlap")
vol = modal.Volume.from_name("biomass-data", create_if_missing=True)
DATA_DIR = "/data"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1-mesa-glx", "libglib2.0-0")
    .pip_install(
        "torch==2.1.0", "torchvision",
        extra_options="--index-url https://download.pytorch.org/whl/cu121"
    )
    .pip_install(
        "timm>=0.9.0", "opencv-python-headless",
        "pandas", "numpy<2", "tqdm", "scikit-learn", "albumentations"
    )
)


def compute_md5(filepath):
    import hashlib
    hash_md5 = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()


def save_weights_verified(state_dict, save_path, vol):
    import torch
    import shutil
    from pathlib import Path

    save_path = Path(save_path)
    temp_path = save_path.with_suffix('.pth.tmp')

    print(f"  Saving weights to {save_path}...")
    torch.save(state_dict, temp_path)
    md5_hash = compute_md5(temp_path)
    print(f"    MD5: {md5_hash}")

    try:
        loaded = torch.load(temp_path, map_location="cpu", weights_only=True)
        if len(loaded) != len(state_dict):
            raise ValueError(f"Key count mismatch")
        del loaded
        print(f"    Verification passed!")
    except Exception as e:
        print(f"    VERIFICATION FAILED: {e}")
        if temp_path.exists():
            temp_path.unlink()
        raise

    if save_path.exists():
        save_path.unlink()
    shutil.move(str(temp_path), str(save_path))

    vol.commit()
    print(f"    Volume committed")

    return md5_hash


@app.function(
    image=image,
    gpu="A100",
    timeout=14400,
    volumes={DATA_DIR: vol}
)
def train_dinov2_v21():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    from torch.cuda.amp import GradScaler, autocast
    import cv2
    import pandas as pd
    import numpy as np
    from pathlib import Path
    from tqdm import tqdm
    from sklearn.model_selection import KFold
    from sklearn.metrics import r2_score
    from sklearn.preprocessing import LabelEncoder
    import albumentations as A
    import gc
    import json
    import timm
    import warnings
    warnings.filterwarnings("ignore")

    CONFIG = {
        "seed": 42,
        "n_folds": 5,
        "epochs": 20,  # Slightly more epochs since we removed per-stream supervision
        "batch_size": 4,
        "backbone_lr": 1e-5,
        "head_lr": 1e-3,
        "weight_decay": 1e-5,
        "img_size": 518,
        "patience": 12,
        "n_targets": 3,
        "hidden_dim": 512,
        "proj_dim": 256,
        "patch_hidden": 128,
        "dropout": 0.1,
        "token_dropout": 0.3,
        "unfreeze_layers": 4,
        "model_name": "vit_large_patch14_dinov2.lvd142m",
        "patch_size": 14,  # For overlap consistency calculation
        # V21: Competition metric weights (in log1p space)
        "w_clover": 0.1,
        "w_dead": 0.1,
        "w_green": 0.1,
        "w_gdm": 0.2,
        "w_total": 0.5,
        # V21: Overlap consistency weight
        "lambda_overlap": 0.5,
        # V21: Auxiliary head weights (keep from V18)
        "lambda_height": 0.1,
        "lambda_ndvi": 0.05,
        "lambda_species": 0.05,
        "lambda_state": 0.02,
    }

    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(DATA_DIR)

    print("=" * 60)
    print("DINOv2 V21 - FUSED-ONLY + METRIC-ALIGNED + OVERLAP CONSISTENCY")
    print("=" * 60)
    print("Key changes from V17/V18:")
    print("  1. FUSED-ONLY supervision (no per-stream GT loss)")
    print("  2. Full metric-aligned log1p loss (0.1+0.1+0.1+0.2+0.5 weights)")
    print("  3. Overlap consistency loss (self-supervised)")
    print("  4. Auxiliary heads (Height, NDVI, Species, State)")
    print(f"Config: {CONFIG}")
    print(f"Device: {device}")

    # Load Data with auxiliary targets
    raw_df = pd.read_csv(data_path / "train.csv")

    # Encode categorical variables
    species_encoder = LabelEncoder()
    state_encoder = LabelEncoder()
    species_encoder.fit(raw_df["Species"].unique())
    state_encoder.fit(raw_df["State"].unique())

    n_species = len(species_encoder.classes_)
    n_states = len(state_encoder.classes_)
    print(f"Species classes: {n_species}")
    print(f"State classes: {n_states}")

    img_data = []
    for img_path in raw_df["image_path"].unique():
        img_rows = raw_df[raw_df["image_path"] == img_path]
        first_row = img_rows.iloc[0]
        row_data = {
            "image_path": img_path,
            "State": first_row["State"],
            "Species": first_row["Species"],
            "Height_Ave_cm": first_row["Height_Ave_cm"],
            "Pre_GSHH_NDVI": first_row["Pre_GSHH_NDVI"],
            "state_idx": state_encoder.transform([first_row["State"]])[0],
            "species_idx": species_encoder.transform([first_row["Species"]])[0],
        }
        for _, row in img_rows.iterrows():
            row_data[row["target_name"]] = row["target"]
        if all(t in row_data for t in ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]):
            img_data.append(row_data)
    train_df = pd.DataFrame(img_data)
    print(f"Total training images: {len(train_df)}")

    # Normalization stats for auxiliary targets
    height_mean = train_df["Height_Ave_cm"].mean()
    height_std = train_df["Height_Ave_cm"].std()
    ndvi_mean = train_df["Pre_GSHH_NDVI"].mean()
    ndvi_std = train_df["Pre_GSHH_NDVI"].std()
    print(f"Height: mean={height_mean:.2f}, std={height_std:.2f}")
    print(f"NDVI: mean={ndvi_mean:.3f}, std={ndvi_std:.3f}")

    class DINOv2V21(nn.Module):
        """
        DINOv2 V21: Fused-only supervision with overlap consistency.

        Key architectural features:
        - Shared backbone (DINOv2-L) with 3 crops
        - Variance-weighted fusion (from V17)
        - Norm-based saliency (proven to work)
        - Auxiliary heads for regularization
        - Returns per-patch density for overlap consistency
        """
        def __init__(self, model_name, n_targets=3, n_species=15, n_states=4,
                     hidden_dim=512, proj_dim=256, patch_hidden=128,
                     dropout=0.1, token_dropout=0.3, unfreeze_layers=4):
            super().__init__()

            print(f"Loading DINOv2 from timm: {model_name}...")
            self.backbone = timm.create_model(model_name, pretrained=True, num_classes=0)
            self.embed_dim = self.backbone.embed_dim
            self.n_targets = n_targets
            self.token_dropout = token_dropout

            # Freeze all layers first
            for param in self.backbone.parameters():
                param.requires_grad = False

            # Unfreeze last N blocks
            num_blocks = len(self.backbone.blocks)
            blocks_to_unfreeze = list(range(num_blocks - unfreeze_layers, num_blocks))
            print(f"Unfreezing blocks: {blocks_to_unfreeze} (of {num_blocks} total)")
            for block_idx in blocks_to_unfreeze:
                for param in self.backbone.blocks[block_idx].parameters():
                    param.requires_grad = True

            # Unfreeze final norm
            for param in self.backbone.norm.parameters():
                param.requires_grad = True

            trainable = sum(p.numel() for p in self.backbone.parameters() if p.requires_grad)
            total = sum(p.numel() for p in self.backbone.parameters())
            print(f"DINOv2 embed_dim: {self.embed_dim}")
            print(f"Trainable backbone params: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")

            # SHARED projection layer
            self.proj_layer = nn.Sequential(
                nn.LayerNorm(self.embed_dim),
                nn.Linear(self.embed_dim, proj_dim)
            )

            # SHARED density head (per-patch biomass density)
            self.density_head = nn.Sequential(
                nn.Linear(proj_dim, patch_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(patch_hidden, n_targets),
                nn.Softplus()
            )

            # Pooled dim: CLS + avg + saliency = 3 * proj_dim
            pooled_dim = proj_dim * 3

            # SHARED heteroscedastic heads (main task)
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

            # Auxiliary heads (for regularization only)
            self.height_head = nn.Sequential(
                nn.Linear(pooled_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, 1)
            )

            self.ndvi_head = nn.Sequential(
                nn.Linear(pooled_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, 1)
            )

            self.species_head = nn.Sequential(
                nn.Linear(pooled_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, n_species)
            )

            self.state_head = nn.Sequential(
                nn.Linear(pooled_dim, hidden_dim // 4),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 4, n_states)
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

        def forward(self, left_img, center_img, right_img, training=True):
            """
            Forward pass returning fused predictions and per-patch densities.

            Returns:
                - pred: Final fused prediction (B, 3)
                - density_left/center/right: Per-patch density (B, N, 3) for overlap consistency
                - auxiliary predictions for regularization
            """
            # Extract features for all three crops
            pooled_left, patches_left, saliency_left = self._extract_features(left_img)
            pooled_center, patches_center, saliency_center = self._extract_features(center_img)
            pooled_right, patches_right, saliency_right = self._extract_features(right_img)

            # Per-patch density predictions (BEFORE token dropout)
            # These are used for overlap consistency
            density_left_raw = self.density_head(patches_left)
            density_center_raw = self.density_head(patches_center)
            density_right_raw = self.density_head(patches_right)

            # Token dropout during training (only for pooled predictions, not overlap)
            if training and self.token_dropout > 0:
                B, N, T = density_left_raw.shape
                mask_left = (torch.rand(B, N, 1, device=density_left_raw.device) > self.token_dropout).float()
                mask_center = (torch.rand(B, N, 1, device=density_center_raw.device) > self.token_dropout).float()
                mask_right = (torch.rand(B, N, 1, device=density_right_raw.device) > self.token_dropout).float()

                density_left = density_left_raw * mask_left
                density_center = density_center_raw * mask_center
                density_right = density_right_raw * mask_right

                sal_left = saliency_left * mask_left.squeeze(-1)
                sal_left = sal_left / (sal_left.sum(dim=1, keepdim=True) + 1e-6)
                sal_center = saliency_center * mask_center.squeeze(-1)
                sal_center = sal_center / (sal_center.sum(dim=1, keepdim=True) + 1e-6)
                sal_right = saliency_right * mask_right.squeeze(-1)
                sal_right = sal_right / (sal_right.sum(dim=1, keepdim=True) + 1e-6)
            else:
                density_left = density_left_raw
                density_center = density_center_raw
                density_right = density_right_raw
                sal_left, sal_center, sal_right = saliency_left, saliency_center, saliency_right

            # Patch predictions (sum of saliency-weighted densities)
            patch_pred_left = torch.einsum('bn,bnt->bt', sal_left, density_left)
            patch_pred_center = torch.einsum('bn,bnt->bt', sal_center, density_center)
            patch_pred_right = torch.einsum('bn,bnt->bt', sal_right, density_right)

            # Heteroscedastic predictions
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

            # Final prediction (average of mean head and patch head)
            final_pred = (mu_fused + patch_pred_fused) / 2

            # Auxiliary predictions (average pooled features)
            pooled_avg = (pooled_left + pooled_center + pooled_right) / 3
            height_pred = self.height_head(pooled_avg).squeeze(-1)
            ndvi_pred = self.ndvi_head(pooled_avg).squeeze(-1)
            species_logits = self.species_head(pooled_avg)
            state_logits = self.state_head(pooled_avg)

            return {
                'pred': final_pred,
                'mu_fused': mu_fused,
                'patch_pred_fused': patch_pred_fused,
                # V21: Per-patch densities for overlap consistency (raw, before token dropout)
                'density_left': density_left_raw,
                'density_center': density_center_raw,
                'density_right': density_right_raw,
                # Auxiliary
                'height_pred': height_pred,
                'ndvi_pred': ndvi_pred,
                'species_logits': species_logits,
                'state_logits': state_logits,
            }

        def get_param_groups(self, backbone_lr, head_lr):
            backbone_params = []
            head_params = []
            for name, param in self.named_parameters():
                if param.requires_grad:
                    if 'backbone' in name:
                        backbone_params.append(param)
                    else:
                        head_params.append(param)
            return [
                {"params": backbone_params, "lr": backbone_lr},
                {"params": head_params, "lr": head_lr}
            ]

    class BiomassDatasetV21(Dataset):
        """Dataset with auxiliary targets."""
        def __init__(self, df, data_dir, img_size=518, is_train=True,
                     height_mean=0, height_std=1, ndvi_mean=0, ndvi_std=1):
            self.df = df.reset_index(drop=True)
            self.data_dir = Path(data_dir)
            self.img_size = img_size
            self.target_cols = ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]
            self.height_mean, self.height_std = height_mean, height_std
            self.ndvi_mean, self.ndvi_std = ndvi_mean, ndvi_std

            self.mean = np.array([0.485, 0.456, 0.406])
            self.std = np.array([0.229, 0.224, 0.225])

            self.spatial_transforms = A.Compose([
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
            ]) if is_train else None
            self.do_hflip = is_train

        def __len__(self):
            return len(self.df)

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            img = cv2.cvtColor(cv2.imread(str(self.data_dir / row["image_path"])), cv2.COLOR_BGR2RGB)

            H, W = img.shape[:2]

            if W >= 2 * H:
                crop_size = H
                left_crop = img[:, :crop_size, :]
                center_start = (W - crop_size) // 2
                center_crop = img[:, center_start:center_start + crop_size, :]
                right_crop = img[:, W - crop_size:, :]
            else:
                left_crop = center_crop = right_crop = img

            if self.do_hflip and np.random.random() < 0.5:
                left_crop, center_crop, right_crop = (
                    right_crop[:, ::-1, :].copy(),
                    center_crop[:, ::-1, :].copy(),
                    left_crop[:, ::-1, :].copy()
                )

            if self.spatial_transforms:
                seed = np.random.randint(0, 2**32)
                np.random.seed(seed)
                left_crop = self.spatial_transforms(image=left_crop)["image"]
                np.random.seed(seed)
                center_crop = self.spatial_transforms(image=center_crop)["image"]
                np.random.seed(seed)
                right_crop = self.spatial_transforms(image=right_crop)["image"]

            def process_crop(crop):
                crop = cv2.resize(crop, (self.img_size, self.img_size))
                crop = (crop.astype(np.float32) / 255.0 - self.mean) / self.std
                crop = torch.from_numpy(crop).permute(2, 0, 1).float()
                return crop

            left_tensor = process_crop(left_crop)
            center_tensor = process_crop(center_crop)
            right_tensor = process_crop(right_crop)

            targets = torch.tensor([row[col] for col in self.target_cols], dtype=torch.float32)

            # Auxiliary targets
            height_norm = (row["Height_Ave_cm"] - self.height_mean) / (self.height_std + 1e-6)
            ndvi_norm = (row["Pre_GSHH_NDVI"] - self.ndvi_mean) / (self.ndvi_std + 1e-6)

            return {
                "left": left_tensor,
                "center": center_tensor,
                "right": right_tensor,
                "targets": targets,
                "height": torch.tensor(height_norm, dtype=torch.float32),
                "ndvi": torch.tensor(ndvi_norm, dtype=torch.float32),
                "species_idx": torch.tensor(row["species_idx"], dtype=torch.long),
                "state_idx": torch.tensor(row["state_idx"], dtype=torch.long),
            }

    def collate_fn(batch):
        return {
            "left": torch.stack([b["left"] for b in batch]),
            "center": torch.stack([b["center"] for b in batch]),
            "right": torch.stack([b["right"] for b in batch]),
            "targets": torch.stack([b["targets"] for b in batch]),
            "height": torch.stack([b["height"] for b in batch]),
            "ndvi": torch.stack([b["ndvi"] for b in batch]),
            "species_idx": torch.stack([b["species_idx"] for b in batch]),
            "state_idx": torch.stack([b["state_idx"] for b in batch]),
        }

    def metric_aligned_log_mse(pred, targets, config, eps=1e-6):
        """
        V21: Full metric-aligned loss matching competition evaluation.

        Competition metric: 0.1*Clover + 0.1*Dead + 0.1*Green + 0.2*GDM + 0.5*Total
        All computed in log1p space.
        """
        # Clamp predictions to be non-negative
        pred = F.softplus(pred)  # Ensure positive

        pred_clover = pred[:, 0]
        pred_dead = pred[:, 1]
        pred_green = pred[:, 2]
        pred_gdm = pred_clover + pred_green
        pred_total = pred_clover + pred_dead + pred_green

        true_clover = targets[:, 0]
        true_dead = targets[:, 1]
        true_green = targets[:, 2]
        true_gdm = true_clover + true_green
        true_total = true_clover + true_dead + true_green

        def log_mse(pred, true):
            return F.mse_loss(torch.log1p(pred + eps), torch.log1p(true + eps))

        L_clover = log_mse(pred_clover, true_clover)
        L_dead = log_mse(pred_dead, true_dead)
        L_green = log_mse(pred_green, true_green)
        L_gdm = log_mse(pred_gdm, true_gdm)
        L_total = log_mse(pred_total, true_total)

        # Weighted combination matching competition metric
        loss = (config["w_clover"] * L_clover +
                config["w_dead"] * L_dead +
                config["w_green"] * L_green +
                config["w_gdm"] * L_gdm +
                config["w_total"] * L_total)

        return loss, {
            "L_clover": L_clover.item(),
            "L_dead": L_dead.item(),
            "L_green": L_green.item(),
            "L_gdm": L_gdm.item(),
            "L_total": L_total.item(),
        }

    def overlap_consistency_loss(density_left, density_center, density_right, grid_size=37):
        """
        V21: Self-supervised overlap consistency loss.

        Image layout:
        - Original: 2000x1000 pixels
        - Left crop: 0-1000 px (resized to 518x518)
        - Center crop: 500-1500 px (50% overlap with both)
        - Right crop: 1000-2000 px (resized to 518x518)

        Overlap regions:
        - Left's right half (cols 500-1000) == Center's left half (cols 500-1000 in original = cols 0-500 in center crop)
        - Center's right half (cols 1000-1500 in original = cols 500-1000 in center crop) == Right's left half (cols 1000-1500 in original = cols 0-500 in right crop)

        Patch mapping (37x37 grid):
        - Left's right half: patches in cols 18-36 (approx half)
        - Center's left half: patches in cols 0-18
        - Center's right half: patches in cols 18-36
        - Right's left half: patches in cols 0-18
        """
        B, N, T = density_left.shape
        # Reshape to 2D grid: (B, 37, 37, 3)
        density_left_2d = density_left.reshape(B, grid_size, grid_size, T)
        density_center_2d = density_center.reshape(B, grid_size, grid_size, T)
        density_right_2d = density_right.reshape(B, grid_size, grid_size, T)

        half = grid_size // 2  # 18

        # Overlap 1: Left's right half should match Center's left half
        # Left crop cols 500-1000 (patch cols 18-36) vs Center crop cols 0-500 (patch cols 0-18)
        left_right_half = density_left_2d[:, :, half:, :]  # (B, 37, 19, 3)
        center_left_half = density_center_2d[:, :, :half + 1, :]  # (B, 37, 19, 3) - +1 to match dimensions

        # Overlap 2: Center's right half should match Right's left half
        center_right_half = density_center_2d[:, :, half:, :]  # (B, 37, 19, 3)
        right_left_half = density_right_2d[:, :, :half + 1, :]  # (B, 37, 19, 3)

        # MSE loss for overlapping regions
        loss_overlap1 = F.mse_loss(left_right_half, center_left_half)
        loss_overlap2 = F.mse_loss(center_right_half, right_left_half)

        return (loss_overlap1 + loss_overlap2) / 2

    def weighted_r2_score(y_true, y_pred):
        pred_clover = np.clip(y_pred[:, 0], 0, None)
        pred_dead = np.clip(y_pred[:, 1], 0, None)
        pred_green = np.clip(y_pred[:, 2], 0, None)
        true_clover, true_dead, true_green = y_true[:, 0], y_true[:, 1], y_true[:, 2]
        weights = {"clover": 0.1, "dead": 0.1, "green": 0.1, "gdm": 0.2, "total": 0.5}
        r2_clover = r2_score(np.log1p(true_clover), np.log1p(pred_clover))
        r2_dead = r2_score(np.log1p(true_dead), np.log1p(pred_dead))
        r2_green = r2_score(np.log1p(true_green), np.log1p(pred_green))
        r2_gdm = r2_score(np.log1p(true_green + true_clover), np.log1p(pred_green + pred_clover))
        r2_total = r2_score(np.log1p(true_green + true_dead + true_clover),
                           np.log1p(pred_green + pred_dead + pred_clover))
        weighted = sum(weights[k] * v for k, v in zip(
            ["clover", "dead", "green", "gdm", "total"],
            [r2_clover, r2_dead, r2_green, r2_gdm, r2_total]
        ))
        return weighted, {"clover": r2_clover, "dead": r2_dead, "green": r2_green,
                         "gdm": r2_gdm, "total": r2_total}

    def train_epoch(model, loader, optimizer, scaler, device, config):
        model.train()
        total_loss = 0
        loss_components = {"metric": 0, "overlap": 0, "height": 0, "ndvi": 0, "species": 0, "state": 0}
        metric_details_sum = {"L_clover": 0, "L_dead": 0, "L_green": 0, "L_gdm": 0, "L_total": 0}

        # Compute grid size from config
        grid_size = config["img_size"] // config["patch_size"]  # 518 // 14 = 37

        for batch in tqdm(loader, desc="Training"):
            left = batch["left"].to(device)
            center = batch["center"].to(device)
            right = batch["right"].to(device)
            targets = batch["targets"].to(device)
            height_target = batch["height"].to(device)
            ndvi_target = batch["ndvi"].to(device)
            species_target = batch["species_idx"].to(device)
            state_target = batch["state_idx"].to(device)

            optimizer.zero_grad()

            with autocast():
                outputs = model(left, center, right, training=True)

                # ===== V21: FUSED-ONLY metric-aligned loss =====
                # NO per-stream supervision! Only supervise the fused prediction
                L_metric, metric_details = metric_aligned_log_mse(outputs['pred'], targets, config)

                # ===== V21: Overlap consistency loss =====
                L_overlap = overlap_consistency_loss(
                    outputs['density_left'],
                    outputs['density_center'],
                    outputs['density_right'],
                    grid_size=grid_size
                )

                # ===== Auxiliary losses (keep from V18) =====
                L_height = F.mse_loss(outputs['height_pred'], height_target)
                L_ndvi = F.mse_loss(outputs['ndvi_pred'], ndvi_target)
                L_species = F.cross_entropy(outputs['species_logits'], species_target)
                L_state = F.cross_entropy(outputs['state_logits'], state_target)

                # ===== Combined loss =====
                # V21: Main loss is metric-aligned, plus overlap consistency + auxiliary
                loss = (L_metric +
                        config["lambda_overlap"] * L_overlap +
                        config["lambda_height"] * L_height +
                        config["lambda_ndvi"] * L_ndvi +
                        config["lambda_species"] * L_species +
                        config["lambda_state"] * L_state)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            loss_components["metric"] += L_metric.item()
            loss_components["overlap"] += L_overlap.item()
            loss_components["height"] += L_height.item()
            loss_components["ndvi"] += L_ndvi.item()
            loss_components["species"] += L_species.item()
            loss_components["state"] += L_state.item()

            for k, v in metric_details.items():
                metric_details_sum[k] += v

        n = len(loader)
        return total_loss / n, {k: v / n for k, v in loss_components.items()}, {k: v / n for k, v in metric_details_sum.items()}

    @torch.no_grad()
    def validate(model, loader, device):
        model.eval()
        all_preds, all_targets = [], []

        for batch in tqdm(loader, desc="Validating"):
            left = batch["left"].to(device)
            center = batch["center"].to(device)
            right = batch["right"].to(device)
            with autocast():
                outputs = model(left, center, right, training=False)
            all_preds.append(outputs['pred'].cpu().numpy())
            all_targets.append(batch["targets"].numpy())

        return weighted_r2_score(np.vstack(all_targets), np.vstack(all_preds))

    # Training loop
    kfold = KFold(n_splits=CONFIG["n_folds"], shuffle=True, random_state=CONFIG["seed"])
    fold_results = []
    md5_manifest = {}

    for fold, (train_idx, val_idx) in enumerate(kfold.split(train_df)):
        print(f"\n{'='*60}\nFOLD {fold}\n{'='*60}")
        train_fold = train_df.iloc[train_idx]
        val_fold = train_df.iloc[val_idx]

        train_loader = DataLoader(
            BiomassDatasetV21(train_fold, data_path, CONFIG["img_size"], True,
                             height_mean, height_std, ndvi_mean, ndvi_std),
            CONFIG["batch_size"], shuffle=True, num_workers=4, pin_memory=True,
            collate_fn=collate_fn
        )
        val_loader = DataLoader(
            BiomassDatasetV21(val_fold, data_path, CONFIG["img_size"], False,
                             height_mean, height_std, ndvi_mean, ndvi_std),
            CONFIG["batch_size"], shuffle=False, num_workers=4, pin_memory=True,
            collate_fn=collate_fn
        )

        model = DINOv2V21(
            CONFIG["model_name"],
            n_targets=CONFIG["n_targets"],
            n_species=n_species,
            n_states=n_states,
            hidden_dim=CONFIG["hidden_dim"],
            proj_dim=CONFIG["proj_dim"],
            patch_hidden=CONFIG["patch_hidden"],
            dropout=CONFIG["dropout"],
            token_dropout=CONFIG["token_dropout"],
            unfreeze_layers=CONFIG["unfreeze_layers"],
        ).to(device)

        optimizer = torch.optim.AdamW(
            model.get_param_groups(CONFIG["backbone_lr"], CONFIG["head_lr"]),
            weight_decay=CONFIG["weight_decay"]
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, CONFIG["epochs"], eta_min=1e-7)
        scaler = GradScaler()

        best_r2, best_state, patience_counter = -float("inf"), None, 0

        for epoch in range(CONFIG["epochs"]):
            print(f"\nEpoch {epoch+1}/{CONFIG['epochs']}")
            train_loss, loss_breakdown, metric_breakdown = train_epoch(
                model, train_loader, optimizer, scaler, device, CONFIG
            )
            val_r2, val_details = validate(model, val_loader, device)
            scheduler.step()

            print(f"Train Loss: {train_loss:.4f}, Val R²: {val_r2:.4f}")
            print(f"  Loss breakdown: metric={loss_breakdown['metric']:.4f}, overlap={loss_breakdown['overlap']:.4f}")
            print(f"  Metric: {metric_breakdown}")
            print(f"  Val: {val_details}")

            if val_r2 > best_r2:
                best_r2 = val_r2
                # Save only main model weights (exclude auxiliary heads for inference)
                main_keys = [k for k in model.state_dict().keys()
                            if not any(x in k for x in ['height_head', 'ndvi_head', 'species_head', 'state_head'])]
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items() if k in main_keys}
                patience_counter = 0
                print(f"  -> New best R²: {best_r2:.4f}")
            else:
                patience_counter += 1
                if patience_counter >= CONFIG["patience"]:
                    print(f"Early stopping at epoch {epoch+1}")
                    break

        if best_state:
            save_path = data_path / f"dinov2_v21_fold{fold}.pth"
            try:
                md5_hash = save_weights_verified(best_state, save_path, vol)
                md5_manifest[f"fold{fold}"] = {
                    "file": f"dinov2_v21_fold{fold}.pth",
                    "md5": md5_hash,
                    "r2": float(best_r2)
                }
                print(f"Fold {fold}: R²={best_r2:.4f}, MD5={md5_hash}")
                fold_results.append(best_r2)
            except Exception as e:
                print(f"Fold {fold} save FAILED: {e}")
                fold_results.append(-999)

        del model, optimizer, scheduler
        gc.collect()
        torch.cuda.empty_cache()

    # Save manifest
    manifest_path = data_path / "dinov2_v21_manifest.json"
    manifest_data = {
        "model": "dinov2_v21_fused_metric_overlap",
        "config": CONFIG,
        "fold_results": fold_results,
        "mean_r2": float(np.mean([r for r in fold_results if r > -100])),
        "files": md5_manifest
    }
    with open(manifest_path, "w") as f:
        json.dump(manifest_data, f, indent=2)
    vol.commit()

    print("\n" + "=" * 60)
    print("V21 TRAINING COMPLETE")
    print("=" * 60)
    print("Key changes from V17/V18:")
    print("  1. FUSED-ONLY supervision (removed per-stream GT loss)")
    print("  2. Full metric-aligned log1p loss")
    print("  3. Overlap consistency loss (self-supervised)")
    print(f"Fold R² scores: {fold_results}")
    print(f"Mean R²: {manifest_data['mean_r2']:.4f}")
    print(f"Files: {list(md5_manifest.keys())}")

    return manifest_data


@app.local_entrypoint()
def main():
    result = train_dinov2_v21.remote()
    print(f"\nFinal Result: {result}")
