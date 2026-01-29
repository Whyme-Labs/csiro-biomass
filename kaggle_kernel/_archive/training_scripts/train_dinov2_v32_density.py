"""
DINOv2 V32 - Spatial Density Map Regression (Crowd Counting Style)
===================================================================
Based on V17 (best LB: 0.72) but with fundamentally different head architecture.

Key Insight: Frozen backbone approaches (V27-V30) all failed (~0.50 CV vs 0.79).
Fine-tuning is NON-NEGOTIABLE for learning Australian pasture textures.

Architecture:
- DINOv2 3-Stream with backbone fine-tuning (like V17)
- NEW: ConvDecoder outputs spatial density map (grams per patch)
- Global Sum: Total = Σ DensityMap[h,w]

Why Density Maps beat Global Pooling:
1. Physics-aware: Biomass is additive (sum of local densities)
2. NSW robustness: Sparse clover -> many zero patches -> low sum naturally
3. Regularization: Model must explain WHERE biomass comes from
4. No more "smearing" sparse features into global average
"""

import modal
import os

app = modal.App("dinov2-v32-density")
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
    timeout=14400,  # 4 hours
    volumes={DATA_DIR: vol}
)
def train_dinov2_v32_density():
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
    import albumentations as A
    import gc
    import json
    import timm
    import warnings
    warnings.filterwarnings("ignore")

    CONFIG = {
        "n_folds": 5,
        "epochs": 15,
        "batch_size": 4,
        "backbone_lr": 1e-5,      # Fine-tuning is CRITICAL
        "head_lr": 1e-3,
        "weight_decay": 1e-5,
        "img_size": 518,          # 37 patches (518/14)
        "patch_size": 14,
        "patience": 10,
        "n_targets": 3,           # Clover, Dead, Green
        "hidden_dim": 256,        # Conv decoder hidden dim
        "dropout": 0.1,
        "unfreeze_layers": 4,     # Keep V17 setting - proven to work
        "seed": 42,
        "model_name": "vit_large_patch14_dinov2.lvd142m",
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(DATA_DIR)

    print("=" * 60)
    print("V32: Spatial Density Map Regression")
    print("=" * 60)
    print(f"Config: {CONFIG}")
    print(f"Device: {device}")

    # Set seed
    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])
    torch.cuda.manual_seed(CONFIG["seed"])

    # Load Data
    raw_df = pd.read_csv(data_path / "train.csv")
    img_data = []
    for img_path in raw_df["image_path"].unique():
        img_rows = raw_df[raw_df["image_path"] == img_path]
        first_row = img_rows.iloc[0]
        row_data = {"image_path": img_path, "State": first_row["State"]}
        for _, row in img_rows.iterrows():
            row_data[row["target_name"]] = row["target"]
        if all(t in row_data for t in ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]):
            img_data.append(row_data)
    train_df = pd.DataFrame(img_data)
    print(f"Total training images: {len(train_df)}")

    # ==================== DENSITY MAP HEAD ====================
    class DensityMapHead(nn.Module):
        """
        Predicts a spatial density map from patch tokens.

        Input: [B, N_patches, C] patch tokens
        Output: [B, n_targets, H, W] density map (grams per patch)

        The final prediction is Sum over spatial dimensions.
        """
        def __init__(self, in_dim=1024, hidden_dim=256, n_targets=3, dropout=0.1):
            super().__init__()

            # 1x1 Conv to reduce channel dimension
            self.conv1 = nn.Conv2d(in_dim, hidden_dim, kernel_size=1)
            self.bn1 = nn.BatchNorm2d(hidden_dim)

            # 3x3 Conv to mix spatial context (local neighbors)
            self.conv2 = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
            self.bn2 = nn.BatchNorm2d(hidden_dim)

            # Another 3x3 Conv for deeper spatial mixing
            self.conv3 = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
            self.bn3 = nn.BatchNorm2d(hidden_dim)

            self.dropout = nn.Dropout2d(dropout)

            # Final projection to n_targets
            # Softplus ensures non-negative density (grams can't be negative)
            self.pred = nn.Conv2d(hidden_dim, n_targets, kernel_size=1)

        def forward(self, x):
            # x shape: [B, N_patches, C]
            B, N, C = x.shape
            H = W = int(N ** 0.5)  # 37 for 518px with patch_size=14

            # Reshape to spatial: [B, C, H, W]
            x = x.permute(0, 2, 1).reshape(B, C, H, W)

            # Conv decoder
            x = F.gelu(self.bn1(self.conv1(x)))
            x = self.dropout(x)
            x = F.gelu(self.bn2(self.conv2(x)))
            x = self.dropout(x)
            x = F.gelu(self.bn3(self.conv3(x)))

            # Output density map: [B, n_targets, H, W]
            # Softplus ensures non-negative
            density_map = F.softplus(self.pred(x))

            return density_map

    # ==================== V32 MODEL ====================
    class DINOv2DensityModel(nn.Module):
        """
        V32: 3-Stream DINOv2 with Spatial Density Map Regression.

        Architecture:
        1. DINOv2 backbone (fine-tuned last N layers)
        2. Extract patch tokens
        3. ConvDecoder -> Density Map (grams per patch)
        4. Sum over spatial dimensions -> Total biomass
        5. Fuse 3 streams (variance-weighted like V17)
        """
        def __init__(self, model_name, n_targets=3, hidden_dim=256,
                     dropout=0.1, unfreeze_layers=4):
            super().__init__()

            # Shared Backbone
            self.backbone = timm.create_model(model_name, pretrained=True, num_classes=0)
            self.embed_dim = self.backbone.embed_dim  # 1024 for ViT-L
            self.n_targets = n_targets

            # Freeze all layers first
            for param in self.backbone.parameters():
                param.requires_grad = False

            # Unfreeze last N blocks (CRITICAL for performance)
            num_blocks = len(self.backbone.blocks)
            blocks_to_unfreeze = list(range(num_blocks - unfreeze_layers, num_blocks))
            for block_idx in blocks_to_unfreeze:
                for param in self.backbone.blocks[block_idx].parameters():
                    param.requires_grad = True

            # Unfreeze final norm
            for param in self.backbone.norm.parameters():
                param.requires_grad = True

            print(f"Unfreezing {unfreeze_layers} blocks: {blocks_to_unfreeze}")

            # SHARED Density Map Head
            self.density_head = DensityMapHead(
                in_dim=self.embed_dim,
                hidden_dim=hidden_dim,
                n_targets=n_targets,
                dropout=dropout
            )

            # Uncertainty head for variance-weighted fusion (like V17)
            # This helps weight streams by confidence
            self.uncertainty_head = nn.Sequential(
                nn.Linear(self.embed_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_targets)
            )

        def forward_stream(self, x):
            """Forward a single stream through backbone and density head."""
            # Get features from backbone
            features = self.backbone.forward_features(x)

            # Extract patch tokens (exclude CLS token)
            if hasattr(self.backbone, 'num_prefix_tokens'):
                cls_token = features[:, 0]
                patch_tokens = features[:, self.backbone.num_prefix_tokens:]
            else:
                cls_token = features[:, 0]
                patch_tokens = features[:, 1:]

            # Predict density map: [B, n_targets, H, W]
            density_map = self.density_head(patch_tokens)

            # Global sum: Total = Σ DensityMap[h,w]
            # This is the key insight: biomass is additive
            total_biomass = density_map.sum(dim=(2, 3))  # [B, n_targets]

            # Predict uncertainty from CLS token (for stream weighting)
            logvar = torch.clamp(self.uncertainty_head(cls_token), -6, 3)

            return total_biomass, density_map, logvar

        def forward(self, left_img, center_img, right_img, return_maps=False):
            """Forward all 3 streams and fuse predictions."""
            # Forward each stream
            pred_L, map_L, logvar_L = self.forward_stream(left_img)
            pred_C, map_C, logvar_C = self.forward_stream(center_img)
            pred_R, map_R, logvar_R = self.forward_stream(right_img)

            # Variance-weighted fusion (like V17)
            # Higher confidence (lower variance) gets higher weight
            w_L = torch.exp(-logvar_L)
            w_C = torch.exp(-logvar_C)
            w_R = torch.exp(-logvar_R)
            w_sum = w_L + w_C + w_R + 1e-6

            pred_fused = (w_L * pred_L + w_C * pred_C + w_R * pred_R) / w_sum

            outputs = {
                'pred': pred_fused,
                'pred_left': pred_L, 'pred_center': pred_C, 'pred_right': pred_R,
                'logvar_left': logvar_L, 'logvar_center': logvar_C, 'logvar_right': logvar_R,
            }

            if return_maps:
                outputs.update({
                    'map_left': map_L, 'map_center': map_C, 'map_right': map_R
                })

            return outputs

        def get_param_groups(self, backbone_lr, head_lr):
            """Separate learning rates for backbone and heads."""
            backbone_params, head_params = [], []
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

    # ==================== DATASET ====================
    class BiomassDataset3Stream(Dataset):
        def __init__(self, df, data_dir, img_size=518, is_train=True):
            self.df = df.reset_index(drop=True)
            self.data_dir = Path(data_dir)
            self.img_size = img_size
            self.target_cols = ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]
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

            # Extract 3 crops: left, center, right
            if W >= 2 * H:
                crop_size = H
                left_crop = img[:, :crop_size, :]
                center_start = (W - crop_size) // 2
                center_crop = img[:, center_start:center_start + crop_size, :]
                right_crop = img[:, W - crop_size:, :]
            else:
                left_crop = center_crop = right_crop = img

            # Horizontal flip augmentation (swap left-right)
            if self.do_hflip and np.random.random() < 0.5:
                left_crop, center_crop, right_crop = (
                    right_crop[:, ::-1, :].copy(),
                    center_crop[:, ::-1, :].copy(),
                    left_crop[:, ::-1, :].copy()
                )

            # Spatial augmentations (same transform for all 3 crops)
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
                return torch.from_numpy(crop).permute(2, 0, 1).float()

            targets = torch.tensor([row[col] for col in self.target_cols], dtype=torch.float32)
            return {
                "left": process_crop(left_crop),
                "center": process_crop(center_crop),
                "right": process_crop(right_crop),
                "targets": targets
            }

    def collate_fn(batch):
        return {
            "left": torch.stack([b["left"] for b in batch]),
            "center": torch.stack([b["center"] for b in batch]),
            "right": torch.stack([b["right"] for b in batch]),
            "targets": torch.stack([b["targets"] for b in batch])
        }

    # ==================== LOSS FUNCTIONS ====================
    def gaussian_nll_loss(pred, logvar, target, reduction='mean'):
        """Gaussian NLL loss for uncertainty-aware prediction."""
        var = torch.exp(logvar)
        loss = 0.5 * (logvar + (target - pred) ** 2 / (var + 1e-6))
        return loss.mean() if reduction == 'mean' else loss

    def density_map_loss(pred, target, density_maps):
        """
        Loss function for density map regression.

        Components:
        1. MSE on summed predictions (main objective)
        2. Gaussian NLL with uncertainty
        3. Spatial smoothness regularization on density maps
        """
        # Main MSE loss on predictions
        mse_loss = F.mse_loss(pred, target)

        # Optional: smoothness regularization on density maps
        # Encourages locally smooth density (real grass patches are not checkerboard)
        smooth_loss = 0.0
        for dmap in density_maps:
            # Compute gradients in x and y directions
            dx = dmap[:, :, :, 1:] - dmap[:, :, :, :-1]
            dy = dmap[:, :, 1:, :] - dmap[:, :, :-1, :]
            smooth_loss += (dx.abs().mean() + dy.abs().mean())
        smooth_loss = smooth_loss / len(density_maps) * 0.001  # Small weight

        return mse_loss + smooth_loss

    # ==================== METRICS ====================
    def weighted_r2_score(y_true, y_pred):
        """Kaggle competition metric: weighted R² in log space."""
        pred_clover = np.clip(y_pred[:, 0], 0, None)
        pred_dead = np.clip(y_pred[:, 1], 0, None)
        pred_green = np.clip(y_pred[:, 2], 0, None)
        true_clover, true_dead, true_green = y_true[:, 0], y_true[:, 1], y_true[:, 2]

        weights = {"clover": 0.1, "dead": 0.1, "green": 0.1, "gdm": 0.2, "total": 0.5}

        r2_clover = r2_score(np.log1p(true_clover), np.log1p(pred_clover))
        r2_dead = r2_score(np.log1p(true_dead), np.log1p(pred_dead))
        r2_green = r2_score(np.log1p(true_green), np.log1p(pred_green))
        r2_gdm = r2_score(np.log1p(true_green + true_clover), np.log1p(pred_green + pred_clover))
        r2_total = r2_score(
            np.log1p(true_green + true_dead + true_clover),
            np.log1p(pred_green + pred_dead + pred_clover)
        )

        weighted = sum(weights[k] * v for k, v in zip(
            ["clover", "dead", "green", "gdm", "total"],
            [r2_clover, r2_dead, r2_green, r2_gdm, r2_total]
        ))
        return weighted, {
            "clover": r2_clover, "dead": r2_dead, "green": r2_green,
            "gdm": r2_gdm, "total": r2_total
        }

    # ==================== TRAINING ====================
    def train_epoch(model, loader, optimizer, scaler, device):
        model.train()
        total_loss = 0

        for batch in tqdm(loader, desc="Training"):
            left = batch["left"].to(device)
            center = batch["center"].to(device)
            right = batch["right"].to(device)
            targets = batch["targets"].to(device)

            optimizer.zero_grad()

            with autocast():
                outputs = model(left, center, right, return_maps=True)

                # Main loss: MSE on fused prediction
                mse_fused = F.mse_loss(outputs['pred'], targets)

                # Auxiliary losses on individual streams
                mse_L = F.mse_loss(outputs['pred_left'], targets)
                mse_C = F.mse_loss(outputs['pred_center'], targets)
                mse_R = F.mse_loss(outputs['pred_right'], targets)

                # Gaussian NLL for uncertainty learning
                nll_L = gaussian_nll_loss(outputs['pred_left'], outputs['logvar_left'], targets)
                nll_C = gaussian_nll_loss(outputs['pred_center'], outputs['logvar_center'], targets)
                nll_R = gaussian_nll_loss(outputs['pred_right'], outputs['logvar_right'], targets)

                # Smoothness regularization on density maps
                density_maps = [outputs['map_left'], outputs['map_center'], outputs['map_right']]
                smooth_loss = 0.0
                for dmap in density_maps:
                    dx = dmap[:, :, :, 1:] - dmap[:, :, :, :-1]
                    dy = dmap[:, :, 1:, :] - dmap[:, :, :-1, :]
                    smooth_loss += (dx.abs().mean() + dy.abs().mean())
                smooth_loss = smooth_loss / 3 * 0.001

                # Combined loss
                loss = (
                    mse_fused +
                    0.3 * (mse_L + mse_C + mse_R) / 3 +
                    0.5 * (nll_L + nll_C + nll_R) / 3 +
                    smooth_loss
                )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()

        return total_loss / len(loader)

    @torch.no_grad()
    def validate(model, loader, device):
        model.eval()
        all_preds, all_targets = [], []

        for batch in tqdm(loader, desc="Validating"):
            left = batch["left"].to(device)
            center = batch["center"].to(device)
            right = batch["right"].to(device)

            with autocast():
                outputs = model(left, center, right, return_maps=False)

            all_preds.append(outputs['pred'].cpu().numpy())
            all_targets.append(batch["targets"].numpy())

        return weighted_r2_score(np.vstack(all_targets), np.vstack(all_preds))

    # ==================== MAIN TRAINING LOOP ====================
    kfold = KFold(n_splits=CONFIG["n_folds"], shuffle=True, random_state=CONFIG["seed"])
    fold_results = []
    md5_manifest = {}

    for fold, (train_idx, val_idx) in enumerate(kfold.split(train_df)):
        print(f"\n{'=' * 60}")
        print(f"FOLD {fold}")
        print(f"{'=' * 60}")

        train_fold = train_df.iloc[train_idx]
        val_fold = train_df.iloc[val_idx]

        train_loader = DataLoader(
            BiomassDataset3Stream(train_fold, data_path, CONFIG["img_size"], True),
            CONFIG["batch_size"], shuffle=True, num_workers=4, pin_memory=True, collate_fn=collate_fn
        )
        val_loader = DataLoader(
            BiomassDataset3Stream(val_fold, data_path, CONFIG["img_size"], False),
            CONFIG["batch_size"], shuffle=False, num_workers=4, pin_memory=True, collate_fn=collate_fn
        )

        model = DINOv2DensityModel(
            CONFIG["model_name"],
            n_targets=CONFIG["n_targets"],
            hidden_dim=CONFIG["hidden_dim"],
            dropout=CONFIG["dropout"],
            unfreeze_layers=CONFIG["unfreeze_layers"]
        ).to(device)

        optimizer = torch.optim.AdamW(
            model.get_param_groups(CONFIG["backbone_lr"], CONFIG["head_lr"]),
            weight_decay=CONFIG["weight_decay"]
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, CONFIG["epochs"], eta_min=1e-7
        )
        scaler = GradScaler()

        best_r2, best_state, patience_counter = -float("inf"), None, 0

        for epoch in range(CONFIG["epochs"]):
            train_loss = train_epoch(model, train_loader, optimizer, scaler, device)
            val_r2, val_details = validate(model, val_loader, device)
            scheduler.step()

            print(f"Epoch {epoch+1}: Loss={train_loss:.4f}, Val R²={val_r2:.4f}")
            print(f"  Details: {val_details}")

            if val_r2 > best_r2:
                best_r2 = val_r2
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= CONFIG["patience"]:
                    print(f"Early stopping at epoch {epoch+1}")
                    break

        if best_state:
            save_path = data_path / f"dinov2_v32_density_fold{fold}.pth"
            try:
                md5_hash = save_weights_verified(best_state, save_path, vol)
                md5_manifest[f"fold{fold}"] = {
                    "file": str(save_path.name),
                    "md5": md5_hash,
                    "r2": float(best_r2)
                }
                print(f"Fold {fold}: Best R²={best_r2:.4f}")
                fold_results.append(best_r2)
            except Exception as e:
                print(f"Save FAILED: {e}")
                fold_results.append(-999)

        del model, optimizer, scheduler
        gc.collect()
        torch.cuda.empty_cache()

    # Save results
    mean_cv = float(np.mean([r for r in fold_results if r > -100]))

    results = {
        "model": "dinov2_v32_density",
        "mean_cv": mean_cv,
        "fold_results": [{"fold": i, "best_r2": float(r)} for i, r in enumerate(fold_results)],
        "config": CONFIG,
        "files": md5_manifest
    }

    results_path = data_path / "dinov2_v32_density_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    vol.commit()

    print("\n" + "=" * 60)
    print("V32 DENSITY MAP TRAINING COMPLETE")
    print("=" * 60)
    print(f"Mean CV R²: {mean_cv:.4f}")
    for fold, r2 in enumerate(fold_results):
        print(f"  Fold {fold}: {r2:.4f}")

    return results


@app.local_entrypoint()
def main():
    result = train_dinov2_v32_density.remote()
    print(f"\nResults: {result}")
