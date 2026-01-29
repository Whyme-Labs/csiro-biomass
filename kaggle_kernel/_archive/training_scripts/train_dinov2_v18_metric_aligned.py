"""
DINOv2 V18 - Metric-Aligned + Auxiliary Heads
==============================================
Improvements over V17:
1. Metric-aligned losses: L_total_log + L_gdm_log (directly optimize what LB cares about)
2. Auxiliary heads: Height, NDVI (regression) + Species, State (classification)
   - NOT used as inputs to biomass prediction
   - Act as regularizers to push embeddings to encode plant structure
3. Keep norm-saliency (proven to work well, not brittle like attention)

Based on V17 3-stream (0.72 LB best)
"""

import modal
import os

app = modal.App("dinov2-v18-metric-aligned")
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
def train_dinov2_v18():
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
        "epochs": 15,
        "batch_size": 4,
        "backbone_lr": 1e-5,
        "head_lr": 1e-3,
        "weight_decay": 1e-5,
        "img_size": 518,
        "patience": 10,
        "n_targets": 3,
        "hidden_dim": 512,
        "proj_dim": 256,
        "patch_hidden": 128,
        "dropout": 0.1,
        "token_dropout": 0.3,
        "unfreeze_layers": 4,
        "sigma_penalty": 0.01,
        "model_name": "vit_large_patch14_dinov2.lvd142m",
        # V18 NEW: Metric-aligned loss weights
        "lambda_total_log": 0.2,  # Weight for log-space total loss
        "lambda_gdm_log": 0.1,    # Weight for log-space GDM loss
        # V18 NEW: Auxiliary head weights
        "lambda_height": 0.1,     # Height regression
        "lambda_ndvi": 0.05,      # NDVI regression
        "lambda_species": 0.05,   # Species classification
        "lambda_state": 0.02,     # State classification
    }

    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(DATA_DIR)

    print("=" * 60)
    print("DINOv2 V18 - METRIC-ALIGNED + AUXILIARY HEADS")
    print("=" * 60)
    print("Key improvements over V17:")
    print("  1. Metric-aligned losses: L_total_log + L_gdm_log")
    print("  2. Auxiliary heads: Height, NDVI, Species, State")
    print("  3. Keep norm-saliency (proven to work)")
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
    print(f"Species classes: {n_species} - {list(species_encoder.classes_)}")
    print(f"State classes: {n_states} - {list(state_encoder.classes_)}")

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
            # Encode categorical
            "state_idx": state_encoder.transform([first_row["State"]])[0],
            "species_idx": species_encoder.transform([first_row["Species"]])[0],
        }
        for _, row in img_rows.iterrows():
            row_data[row["target_name"]] = row["target"]
        if all(t in row_data for t in ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]):
            img_data.append(row_data)
    train_df = pd.DataFrame(img_data)
    print(f"Total training images: {len(train_df)}")

    # Compute normalization stats for auxiliary targets
    height_mean = train_df["Height_Ave_cm"].mean()
    height_std = train_df["Height_Ave_cm"].std()
    ndvi_mean = train_df["Pre_GSHH_NDVI"].mean()
    ndvi_std = train_df["Pre_GSHH_NDVI"].std()
    print(f"Height: mean={height_mean:.2f}, std={height_std:.2f}")
    print(f"NDVI: mean={ndvi_mean:.3f}, std={ndvi_std:.3f}")

    class DINOv2V18(nn.Module):
        """
        DINOv2 V18: 3-stream + metric-aligned + auxiliary heads.

        Key features:
        - Shared backbone (DINOv2-L) with 3 crops
        - Variance-weighted fusion
        - Norm-based saliency (proven to work)
        - Auxiliary heads (height, ndvi, species, state) for regularization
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

            # ============ V18 NEW: AUXILIARY HEADS ============
            # These push embeddings to encode plant structure without
            # being used as inputs to biomass prediction (train-only)

            # Height regression head (corr=0.65 with green biomass)
            self.height_head = nn.Sequential(
                nn.Linear(pooled_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, 1)
            )

            # NDVI regression head (corr=0.35 with green biomass)
            self.ndvi_head = nn.Sequential(
                nn.Linear(pooled_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, 1)
            )

            # Species classification head (15 classes)
            self.species_head = nn.Sequential(
                nn.Linear(pooled_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, n_species)
            )

            # State classification head (4 classes)
            self.state_head = nn.Sequential(
                nn.Linear(pooled_dim, hidden_dim // 4),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 4, n_states)
            )

        def _extract_features(self, x):
            """Extract features with norm-based saliency (proven to work)."""
            features = self.backbone.forward_features(x)

            if hasattr(self.backbone, 'num_prefix_tokens'):
                cls_token = features[:, 0]
                patch_tokens = features[:, self.backbone.num_prefix_tokens:]
            else:
                cls_token = features[:, 0]
                patch_tokens = features[:, 1:]

            # Norm-based saliency (Step 5: keep this, proven to work)
            patch_norms = patch_tokens.norm(dim=-1)
            patch_norms = patch_norms.clamp_min(1e-9)
            saliency_weights = patch_norms / patch_norms.sum(dim=-1, keepdim=True)

            # Project
            patch_proj = self.proj_layer(patch_tokens)
            cls_proj = self.proj_layer(cls_token)

            # Pooling
            avg_pool = patch_proj.mean(dim=1)
            saliency_pool = torch.einsum('bn,bnd->bd', saliency_weights, patch_proj)

            # Concatenate
            pooled = torch.cat([cls_proj, avg_pool, saliency_pool], dim=1)

            return pooled, patch_proj, saliency_weights

        def forward(self, left_img, center_img, right_img, training=True):
            """Forward pass with auxiliary outputs."""
            # Extract features for all three crops
            pooled_left, patches_left, saliency_left = self._extract_features(left_img)
            pooled_center, patches_center, saliency_center = self._extract_features(center_img)
            pooled_right, patches_right, saliency_right = self._extract_features(right_img)

            # Per-patch density predictions
            density_left = self.density_head(patches_left)
            density_center = self.density_head(patches_center)
            density_right = self.density_head(patches_right)

            # Token dropout during training
            if training and self.token_dropout > 0:
                B, N, T = density_left.shape
                mask_left = (torch.rand(B, N, 1, device=density_left.device) > self.token_dropout).float()
                mask_center = (torch.rand(B, N, 1, device=density_center.device) > self.token_dropout).float()
                mask_right = (torch.rand(B, N, 1, device=density_right.device) > self.token_dropout).float()

                density_left = density_left * mask_left
                density_center = density_center * mask_center
                density_right = density_right * mask_right

                sal_left = saliency_left * mask_left.squeeze(-1)
                sal_left = sal_left / (sal_left.sum(dim=1, keepdim=True) + 1e-6)
                sal_center = saliency_center * mask_center.squeeze(-1)
                sal_center = sal_center / (sal_center.sum(dim=1, keepdim=True) + 1e-6)
                sal_right = saliency_right * mask_right.squeeze(-1)
                sal_right = sal_right / (sal_right.sum(dim=1, keepdim=True) + 1e-6)
            else:
                sal_left, sal_center, sal_right = saliency_left, saliency_center, saliency_right

            # Patch predictions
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

            # Final prediction
            final_pred = (mu_fused + patch_pred_fused) / 2

            # ============ V18 NEW: AUXILIARY PREDICTIONS ============
            # Average pooled features for auxiliary heads
            pooled_avg = (pooled_left + pooled_center + pooled_right) / 3

            height_pred = self.height_head(pooled_avg).squeeze(-1)  # (B,)
            ndvi_pred = self.ndvi_head(pooled_avg).squeeze(-1)      # (B,)
            species_logits = self.species_head(pooled_avg)          # (B, n_species)
            state_logits = self.state_head(pooled_avg)              # (B, n_states)

            return {
                'pred': final_pred,
                'mu_fused': mu_fused,
                'patch_pred_fused': patch_pred_fused,
                'mu_left': mu_left,
                'mu_center': mu_center,
                'mu_right': mu_right,
                'logvar_left': logvar_left,
                'logvar_center': logvar_center,
                'logvar_right': logvar_right,
                'patch_pred_left': patch_pred_left,
                'patch_pred_center': patch_pred_center,
                'patch_pred_right': patch_pred_right,
                # V18 NEW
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

    class BiomassDatasetV18(Dataset):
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

            # Auxiliary targets (normalized)
            height_norm = (row["Height_Ave_cm"] - self.height_mean) / (self.height_std + 1e-6)
            ndvi_norm = (row["Pre_GSHH_NDVI"] - self.ndvi_mean) / (self.ndvi_std + 1e-6)

            return {
                "left": left_tensor,
                "center": center_tensor,
                "right": right_tensor,
                "targets": targets,
                # V18 NEW: Auxiliary targets
                "height": torch.tensor(height_norm, dtype=torch.float32),
                "ndvi": torch.tensor(ndvi_norm, dtype=torch.float32),
                "species_idx": torch.tensor(row["species_idx"], dtype=torch.long),
                "state_idx": torch.tensor(row["state_idx"], dtype=torch.long),
                # Raw targets for metric-aligned loss
                "gt_total": torch.tensor(row["Dry_Total_g"], dtype=torch.float32),
                "gt_gdm": torch.tensor(row["GDM_g"], dtype=torch.float32),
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
            "gt_total": torch.stack([b["gt_total"] for b in batch]),
            "gt_gdm": torch.stack([b["gt_gdm"] for b in batch]),
        }

    def gaussian_nll_loss(mu, logvar, target, reduction='mean'):
        var = torch.exp(logvar)
        loss = 0.5 * (logvar + (target - mu) ** 2 / (var + 1e-6))
        return loss.mean() if reduction == 'mean' else loss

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
        loss_components = {"nll": 0, "patch": 0, "fused": 0, "total_log": 0, "gdm_log": 0,
                          "height": 0, "ndvi": 0, "species": 0, "state": 0}

        for batch in tqdm(loader, desc="Training"):
            left = batch["left"].to(device)
            center = batch["center"].to(device)
            right = batch["right"].to(device)
            targets = batch["targets"].to(device)
            gt_total = batch["gt_total"].to(device)
            gt_gdm = batch["gt_gdm"].to(device)
            height_target = batch["height"].to(device)
            ndvi_target = batch["ndvi"].to(device)
            species_target = batch["species_idx"].to(device)
            state_target = batch["state_idx"].to(device)

            optimizer.zero_grad()

            with autocast():
                outputs = model(left, center, right, training=True)

                # ===== Original V17 losses =====
                nll_left = gaussian_nll_loss(outputs['mu_left'], outputs['logvar_left'], targets)
                nll_center = gaussian_nll_loss(outputs['mu_center'], outputs['logvar_center'], targets)
                nll_right = gaussian_nll_loss(outputs['mu_right'], outputs['logvar_right'], targets)
                nll_loss = (nll_left + nll_center + nll_right) / 3

                mse_patch_left = F.mse_loss(outputs['patch_pred_left'], targets)
                mse_patch_center = F.mse_loss(outputs['patch_pred_center'], targets)
                mse_patch_right = F.mse_loss(outputs['patch_pred_right'], targets)
                patch_loss = (mse_patch_left + mse_patch_center + mse_patch_right) / 3

                mse_fused = F.mse_loss(outputs['pred'], targets)

                sigma_reg = (outputs['logvar_left'].mean() + outputs['logvar_center'].mean() +
                            outputs['logvar_right'].mean()) / 3 * config["sigma_penalty"]

                # ===== V18 NEW: Metric-aligned losses =====
                # Step 3: Directly optimize what LB cares about (Total=0.5, GDM=0.2 weights)
                pred = outputs['pred']
                pred_clover = torch.clamp(pred[:, 0], min=0)
                pred_dead = torch.clamp(pred[:, 1], min=0)
                pred_green = torch.clamp(pred[:, 2], min=0)

                pred_total = pred_clover + pred_dead + pred_green
                pred_gdm = pred_clover + pred_green

                # Log-space MSE for Total (weight 0.5 in competition)
                L_total_log = F.mse_loss(torch.log1p(pred_total), torch.log1p(gt_total))

                # Log-space MSE for GDM (weight 0.2 in competition)
                L_gdm_log = F.mse_loss(torch.log1p(pred_gdm), torch.log1p(gt_gdm))

                # ===== V18 NEW: Auxiliary losses =====
                # Step 4: Regularize embeddings without using metadata as input
                L_height = F.mse_loss(outputs['height_pred'], height_target)
                L_ndvi = F.mse_loss(outputs['ndvi_pred'], ndvi_target)
                L_species = F.cross_entropy(outputs['species_logits'], species_target)
                L_state = F.cross_entropy(outputs['state_logits'], state_target)

                # ===== Combined loss =====
                loss = (nll_loss + patch_loss + mse_fused + sigma_reg +
                        config["lambda_total_log"] * L_total_log +
                        config["lambda_gdm_log"] * L_gdm_log +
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
            loss_components["nll"] += nll_loss.item()
            loss_components["patch"] += patch_loss.item()
            loss_components["fused"] += mse_fused.item()
            loss_components["total_log"] += L_total_log.item()
            loss_components["gdm_log"] += L_gdm_log.item()
            loss_components["height"] += L_height.item()
            loss_components["ndvi"] += L_ndvi.item()
            loss_components["species"] += L_species.item()
            loss_components["state"] += L_state.item()

        n = len(loader)
        return total_loss / n, {k: v / n for k, v in loss_components.items()}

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
            BiomassDatasetV18(train_fold, data_path, CONFIG["img_size"], True,
                             height_mean, height_std, ndvi_mean, ndvi_std),
            CONFIG["batch_size"], shuffle=True, num_workers=4, pin_memory=True,
            collate_fn=collate_fn
        )
        val_loader = DataLoader(
            BiomassDatasetV18(val_fold, data_path, CONFIG["img_size"], False,
                             height_mean, height_std, ndvi_mean, ndvi_std),
            CONFIG["batch_size"], shuffle=False, num_workers=4, pin_memory=True,
            collate_fn=collate_fn
        )

        model = DINOv2V18(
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
            train_loss, loss_details = train_epoch(model, train_loader, optimizer, scaler, device, CONFIG)
            val_r2, val_details = validate(model, val_loader, device)
            scheduler.step()

            print(f"Train Loss: {train_loss:.4f}, Val R²: {val_r2:.4f}")
            print(f"  Loss breakdown: {loss_details}")
            print(f"  Val details: {val_details}")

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
            save_path = data_path / f"dinov2_v18_fold{fold}.pth"
            try:
                md5_hash = save_weights_verified(best_state, save_path, vol)
                md5_manifest[f"fold{fold}"] = {
                    "file": f"dinov2_v18_fold{fold}.pth",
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
    manifest_path = data_path / "dinov2_v18_manifest.json"
    manifest_data = {
        "model": "dinov2_v18_metric_aligned",
        "config": CONFIG,
        "fold_results": fold_results,
        "mean_r2": float(np.mean([r for r in fold_results if r > -100])),
        "files": md5_manifest
    }
    with open(manifest_path, "w") as f:
        json.dump(manifest_data, f, indent=2)
    vol.commit()

    print("\n" + "=" * 60)
    print("V18 TRAINING COMPLETE")
    print("=" * 60)
    print(f"Fold R² scores: {fold_results}")
    print(f"Mean R²: {manifest_data['mean_r2']:.4f}")
    print(f"Files: {list(md5_manifest.keys())}")

    return manifest_data


@app.local_entrypoint()
def main():
    result = train_dinov2_v18.remote()
    print(f"\nFinal Result: {result}")
