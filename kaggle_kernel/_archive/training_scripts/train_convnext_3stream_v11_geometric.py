"""
ConvNeXt-Large 3-Stream V11 - Geometry-Aware Fusion
====================================================
Improved architecture based on best practices:
1. Geometry-aware late fusion: [eC, (eL+eR)/2, eL-eC, eR-eC, |eL-eR|]
2. L/R swap augmentation during training
3. GeM (Generalized Mean) pooling
4. Shared backbone weights

Key insight: encode spatial invariances explicitly rather than naive concat.
"""

import modal
import os

app = modal.App("convnext-large-3stream-v11-geometric")
vol = modal.Volume.from_name("biomass-data", create_if_missing=True)
DATA_DIR = "/data"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1-mesa-glx", "libglib2.0-0", "git")
    .pip_install(
        "torch==2.5.0", "torchvision",
        extra_options="--index-url https://download.pytorch.org/whl/cu121"
    )
    .pip_install(
        "timm", "opencv-python-headless",
        "pandas", "numpy<2", "tqdm", "scikit-learn", "albumentations",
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
        loaded = torch.load(temp_path, map_location="cpu")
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
    volumes={DATA_DIR: vol},
)
def train_convnext_v11():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    from torch.cuda.amp import GradScaler, autocast
    import timm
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
    import warnings
    warnings.filterwarnings("ignore")

    # CONFIG
    CONFIG = {
        "seed": 42,
        "n_folds": 5,
        "epochs": 30,
        "batch_size": 6,
        "backbone_lr": 5e-6,  # Same as DINOv3 V5
        "head_lr": 1e-3,
        "weight_decay": 1e-4,
        "img_size": 576,
        "patience": 15,
        "n_targets": 3,
        # Head dimensions
        "hidden_dim": 512,
        "proj_dim": 256,
        "dropout": 0.1,
        # ConvNeXt model
        "model_name": "convnext_large.fb_in22k_ft_in1k",
        # GeM pooling
        "gem_p": 3.0,
        # Loss weights
        "lambda_metric": 0.1,
        "sigma_penalty": 0.01,
        # L/R swap augmentation probability
        "lr_swap_prob": 0.5,
    }

    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(DATA_DIR)

    print("=" * 60)
    print("ConvNeXt-Large 3-STREAM V11 (Geometry-Aware Fusion)")
    print("=" * 60)
    print(f"Model: {CONFIG['model_name']}")
    print("Key improvements:")
    print("  1. Geometry-aware fusion: [eC, (eL+eR)/2, eL-eC, eR-eC, |eL-eR|]")
    print(f"  2. L/R swap augmentation (p={CONFIG['lr_swap_prob']})")
    print(f"  3. GeM pooling (p={CONFIG['gem_p']})")
    print(f"Device: {device}")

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

    class GeM(nn.Module):
        """Generalized Mean Pooling - better than GAP for fine-grained tasks."""
        def __init__(self, p=3.0, eps=1e-6):
            super().__init__()
            self.p = nn.Parameter(torch.ones(1) * p)
            self.eps = eps

        def forward(self, x):
            # x: (B, C, H, W)
            return x.clamp(min=self.eps).pow(self.p).mean(dim=[-2, -1]).pow(1.0 / self.p)

    class ConvNeXt3StreamGeometric(nn.Module):
        """
        ConvNeXt-based 3-stream model with geometry-aware fusion.

        Key insight: instead of naive concat [eL, eC, eR], we encode
        spatial invariances explicitly:
        - eC: center view (primary)
        - s = (eL + eR) / 2: symmetric context
        - dL = eL - eC: left difference
        - dR = eR - eC: right difference
        - a = |eL - eR|: left-right asymmetry

        This helps the model learn view-invariant representations.
        """
        def __init__(self, model_name, n_targets=3, hidden_dim=512, proj_dim=256,
                     dropout=0.1, gem_p=3.0):
            super().__init__()

            print(f"Loading ConvNeXt from timm: {model_name}...")
            self.backbone = timm.create_model(
                model_name,
                pretrained=True,
                num_classes=0,
                global_pool="",  # No pooling - we'll use GeM
            )
            self.embed_dim = self.backbone.num_features
            self.n_targets = n_targets

            print(f"ConvNeXt embed_dim: {self.embed_dim}")

            # GeM pooling
            self.gem = GeM(p=gem_p)
            print(f"Using GeM pooling with p={gem_p}")

            # Projection layer per stream
            self.proj = nn.Sequential(
                nn.LayerNorm(self.embed_dim),
                nn.Linear(self.embed_dim, proj_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )

            # Geometry-aware fusion produces 5 * proj_dim features:
            # [eC, s, dL, dR, a] where each is proj_dim
            fusion_dim = proj_dim * 5

            # Regression heads
            self.mean_head = nn.Sequential(
                nn.Linear(fusion_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, n_targets)
            )

            self.logvar_head = nn.Sequential(
                nn.Linear(fusion_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_targets)
            )

            trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
            total = sum(p.numel() for p in self.parameters())
            print(f"Trainable params: {trainable:,} / {total:,}")

        def _extract_features(self, pixel_values):
            """Extract features with GeM pooling."""
            feat_map = self.backbone.forward_features(pixel_values)  # (B, C, H, W)
            pooled = self.gem(feat_map)  # (B, C)
            proj = self.proj(pooled)  # (B, proj_dim)
            return proj

        def forward(self, left_img, center_img, right_img):
            """Forward pass with geometry-aware fusion."""
            # Extract per-stream embeddings
            eL = self._extract_features(left_img)    # (B, proj_dim)
            eC = self._extract_features(center_img)  # (B, proj_dim)
            eR = self._extract_features(right_img)   # (B, proj_dim)

            # Geometry-aware fusion
            s = 0.5 * (eL + eR)       # Symmetric context
            dL = eL - eC              # Left difference
            dR = eR - eC              # Right difference
            a = (eL - eR).abs()       # Left-right asymmetry

            # Fused representation
            z = torch.cat([eC, s, dL, dR, a], dim=1)  # (B, 5*proj_dim)

            # Predictions
            mu_raw = self.mean_head(z)
            mu = F.softplus(mu_raw)  # Non-negative outputs

            logvar = torch.clamp(self.logvar_head(z), -6, 3)

            return {
                'pred': mu,
                'logvar': logvar,
                'eL': eL,
                'eC': eC,
                'eR': eR,
            }

    class BiomassDataset3StreamGeometric(Dataset):
        """Dataset with L/R swap augmentation."""
        def __init__(self, df, data_dir, img_size=576, is_train=True, lr_swap_prob=0.5):
            self.df = df.reset_index(drop=True)
            self.data_dir = Path(data_dir)
            self.img_size = img_size
            self.target_cols = ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]
            self.is_train = is_train
            self.lr_swap_prob = lr_swap_prob

            self.mean = np.array([0.485, 0.456, 0.406])
            self.std = np.array([0.229, 0.224, 0.225])

            self.spatial_transforms = A.Compose([
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
            ]) if is_train else None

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
                left_crop = img
                center_crop = img
                right_crop = img

            # L/R swap augmentation (important for ConvNeXt!)
            if self.is_train and np.random.random() < self.lr_swap_prob:
                # Swap left and right, and flip them horizontally
                left_crop, right_crop = right_crop[:, ::-1, :].copy(), left_crop[:, ::-1, :].copy()
                center_crop = center_crop[:, ::-1, :].copy()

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

            return {
                "left": left_tensor,
                "center": center_tensor,
                "right": right_tensor,
                "targets": targets
            }

    def collate_fn(batch):
        left = torch.stack([b["left"] for b in batch])
        center = torch.stack([b["center"] for b in batch])
        right = torch.stack([b["right"] for b in batch])
        targets = torch.stack([b["targets"] for b in batch])
        return {"left": left, "center": center, "right": right, "targets": targets}

    def gaussian_nll_loss(mu, logvar, target, reduction='mean'):
        """Gaussian NLL loss."""
        var = torch.exp(logvar)
        loss = 0.5 * (logvar + (target - mu) ** 2 / (var + 1e-6))
        if reduction == 'mean':
            return loss.mean()
        return loss

    def metric_proxy_loss(pred, y):
        """Loss aligned with LB scoring metric."""
        pred = pred.clamp_min(1e-6)
        y = y.clamp_min(1e-6)

        p_c, p_d, p_g = pred[:, 0], pred[:, 1], pred[:, 2]
        y_c, y_d, y_g = y[:, 0], y[:, 1], y[:, 2]

        p_gdm = p_g + p_c
        y_gdm = y_g + y_c
        p_total = p_g + p_d + p_c
        y_total = y_g + y_d + y_c

        def mse_log(a, b):
            return F.mse_loss(torch.log1p(a), torch.log1p(b))

        return (
            0.1 * mse_log(p_c, y_c) +
            0.1 * mse_log(p_d, y_d) +
            0.1 * mse_log(p_g, y_g) +
            0.2 * mse_log(p_gdm, y_gdm) +
            0.5 * mse_log(p_total, y_total)
        )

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
        """Training with NLL + metric-proxy loss."""
        model.train()
        total_loss = 0
        total_nll = 0
        total_metric = 0
        total_sigma = 0

        for batch in tqdm(loader, desc="Training"):
            left = batch["left"].to(device)
            center = batch["center"].to(device)
            right = batch["right"].to(device)
            targets = batch["targets"].to(device)

            optimizer.zero_grad()

            with autocast():
                outputs = model(left, center, right)

                # NLL loss
                nll_loss = gaussian_nll_loss(outputs['pred'], outputs['logvar'], targets)

                # Metric-proxy loss
                metric_loss = metric_proxy_loss(outputs['pred'], targets)

                # Sigma regularization
                sigma_reg = (outputs['logvar'] ** 2).mean() * config["sigma_penalty"]

                loss = nll_loss + config["lambda_metric"] * metric_loss + sigma_reg

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            total_nll += nll_loss.item()
            total_metric += metric_loss.item()
            total_sigma += sigma_reg.item()

        n = len(loader)
        return {
            "loss": total_loss / n,
            "nll": total_nll / n,
            "metric": total_metric / n,
            "sigma_reg": total_sigma / n,
        }

    @torch.no_grad()
    def validate(model, loader, device):
        """Validation with L/R swap TTA."""
        model.eval()
        all_preds, all_targets = [], []

        for batch in tqdm(loader, desc="Validating"):
            left = batch["left"].to(device)
            center = batch["center"].to(device)
            right = batch["right"].to(device)

            with autocast():
                # Normal prediction
                out1 = model(left, center, right)
                pred1 = out1['pred']

                # L/R swapped prediction (flip horizontally)
                left_flip = torch.flip(right, dims=[-1])
                center_flip = torch.flip(center, dims=[-1])
                right_flip = torch.flip(left, dims=[-1])
                out2 = model(left_flip, center_flip, right_flip)
                pred2 = out2['pred']

                # Average predictions (TTA)
                pred = 0.5 * (pred1 + pred2)

            all_preds.append(pred.cpu().numpy())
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
            BiomassDataset3StreamGeometric(train_fold, data_path, CONFIG["img_size"], True, CONFIG["lr_swap_prob"]),
            CONFIG["batch_size"], shuffle=True, num_workers=4, pin_memory=True,
            collate_fn=collate_fn
        )
        val_loader = DataLoader(
            BiomassDataset3StreamGeometric(val_fold, data_path, CONFIG["img_size"], False, 0.0),
            CONFIG["batch_size"], shuffle=False, num_workers=4, pin_memory=True,
            collate_fn=collate_fn
        )

        model = ConvNeXt3StreamGeometric(
            CONFIG["model_name"],
            n_targets=CONFIG["n_targets"],
            hidden_dim=CONFIG["hidden_dim"],
            proj_dim=CONFIG["proj_dim"],
            dropout=CONFIG["dropout"],
            gem_p=CONFIG["gem_p"],
        ).to(device)

        # Backbone/head parameter groups
        backbone_params = list(model.backbone.parameters())
        head_params = [p for n, p in model.named_parameters() if not n.startswith("backbone")]

        print(f"Backbone params: {sum(p.numel() for p in backbone_params):,}")
        print(f"Head params: {sum(p.numel() for p in head_params):,}")
        print(f"Backbone LR: {CONFIG['backbone_lr']:.2e}")
        print(f"Head LR: {CONFIG['head_lr']:.2e}")

        optimizer = torch.optim.AdamW([
            {"params": backbone_params, "lr": CONFIG["backbone_lr"]},
            {"params": head_params, "lr": CONFIG["head_lr"]},
        ], weight_decay=CONFIG["weight_decay"])

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, CONFIG["epochs"], eta_min=1e-6)
        scaler = GradScaler()

        best_r2, best_state, patience_counter = -float("inf"), None, 0

        for epoch in range(CONFIG["epochs"]):
            print(f"\nEpoch {epoch+1}/{CONFIG['epochs']}")
            train_metrics = train_epoch(model, train_loader, optimizer, scaler, device, CONFIG)
            val_r2, val_details = validate(model, val_loader, device)
            scheduler.step()

            print(f"Train - Loss: {train_metrics['loss']:.4f}, NLL: {train_metrics['nll']:.4f}, "
                  f"Metric: {train_metrics['metric']:.4f}, Sigma: {train_metrics['sigma_reg']:.4f}")
            print(f"Val R2: {val_r2:.4f} (with L/R swap TTA)")
            print(f"  Details: {val_details}")

            if val_r2 > best_r2:
                best_r2 = val_r2
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
                print(f"  -> New best R2: {best_r2:.4f}")
            else:
                patience_counter += 1
                if patience_counter >= CONFIG["patience"]:
                    print(f"Early stopping at epoch {epoch+1}")
                    break

        if best_state:
            save_path = data_path / f"convnext_large_3stream_v11_geometric_fold{fold}.pth"
            try:
                md5_hash = save_weights_verified(best_state, save_path, vol)
                md5_manifest[f"fold{fold}"] = {
                    "file": f"convnext_large_3stream_v11_geometric_fold{fold}.pth",
                    "md5": md5_hash,
                    "r2": float(best_r2)
                }
                print(f"Fold {fold}: R2={best_r2:.4f}, MD5={md5_hash}")
                fold_results.append(best_r2)
            except Exception as e:
                print(f"Fold {fold} save FAILED: {e}")
                fold_results.append(-999)

        del model, optimizer, scheduler
        gc.collect()
        torch.cuda.empty_cache()

    # Save manifest
    manifest_path = data_path / "convnext_large_3stream_v11_geometric_manifest.json"
    manifest_data = {
        "model": "convnext_large_3stream_v11_geometric",
        "config": CONFIG,
        "fold_results": fold_results,
        "mean_r2": float(np.mean([r for r in fold_results if r > -100])),
        "std_r2": float(np.std([r for r in fold_results if r > -100])),
        "files": md5_manifest
    }
    with open(manifest_path, "w") as f:
        json.dump(manifest_data, f, indent=2)
    vol.commit()

    print("\n" + "=" * 60 + "\nTRAINING COMPLETE\n" + "=" * 60)
    print(f"Fold R2: {fold_results}")
    print(f"Mean R2: {manifest_data['mean_r2']:.4f} ± {manifest_data['std_r2']:.4f}")

    return manifest_data


@app.local_entrypoint()
def main():
    result = train_convnext_v11.remote()
    print(f"\nResults: {result}")
