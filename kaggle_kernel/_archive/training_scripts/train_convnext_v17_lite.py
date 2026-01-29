"""
ConvNeXt-Large V17-lite - Multi-Scale GAP with V15 Stability
=============================================================
Based on user feedback: V16 failed because it changed too many things at once.

V17-lite keeps V15's stability while adding multi-scale features:
1. V15 crop-stitch panorama (unchanged) - NOT warp-resize
2. Multi-scale features from stages 1/2/3 with GAP only (no attention yet)
3. V15's softplus head (stable non-negative outputs)
4. Soft Total auxiliary loss (not strict mass-conservation)

Key insight: Multi-scale GAP gives richer features without attention instability.
"""

import modal
import os

app = modal.App("convnext-large-v17-lite")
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
def train_convnext_v17():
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

    # CONFIG - same as V15 but with multi-scale
    CONFIG = {
        "seed": 42,
        "n_folds": 5,
        "epochs": 30,
        "batch_size": 10,  # Slightly smaller due to multi-scale features
        "backbone_lr": 5e-5,
        "head_lr": 1e-3,
        "weight_decay": 1e-4,
        "crop_size": 384,
        "patience": 15,
        "n_targets": 3,
        # Head dimensions
        "hidden_dim": 512,
        "dropout": 0.1,
        # ConvNeXt model
        "model_name": "convnext_large.fb_in22k_ft_in1k",
        # Loss weights (V15 style + soft Total)
        "lambda_metric": 0.1,
        "sigma_penalty": 0.01,
        "lambda_total": 0.2,  # Soft Total auxiliary loss weight
        # Warmup
        "warmup_epochs": 2,
    }

    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(DATA_DIR)

    print("=" * 60)
    print("ConvNeXt-Large V17-lite (Multi-Scale GAP + V15 Stability)")
    print("=" * 60)
    print(f"Model: {CONFIG['model_name']}")
    print("KEY CHANGES from V16:")
    print("  1. V15 crop-stitch panorama (NOT warp-resize)")
    print("  2. Multi-scale GAP only (NO attention pooling)")
    print("  3. V15's softplus head (stable non-negative outputs)")
    print("  4. Soft Total auxiliary loss (NOT strict mass-conservation)")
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

    class ConvNeXtMultiScaleGAP(nn.Module):
        """
        ConvNeXt with multi-scale GAP pooling (no attention).
        Uses V15's crop-stitch panorama and softplus outputs for stability.
        """
        def __init__(self, model_name, n_targets=3, hidden_dim=512, dropout=0.1):
            super().__init__()

            print(f"Loading ConvNeXt from timm (features_only): {model_name}...")
            self.backbone = timm.create_model(
                model_name,
                pretrained=True,
                features_only=True,
                out_indices=(1, 2, 3),  # stages 1, 2, 3 (0-indexed)
            )

            # Get feature dimensions for each stage
            # ConvNeXt-Large: stage1=192, stage2=384, stage3=768
            with torch.no_grad():
                dummy = torch.zeros(1, 3, 384, 1152)
                feats = self.backbone(dummy)
                self.stage_dims = [f.shape[1] for f in feats]
                print(f"Stage dimensions: {self.stage_dims}")

            self.n_targets = n_targets
            self.total_dim = sum(self.stage_dims)
            print(f"Total embedding dim (multi-scale): {self.total_dim}")
            print("Using GAP only (no attention) for stability")

            # V15-style head with softplus (stable)
            self.mean_head = nn.Sequential(
                nn.LayerNorm(self.total_dim),
                nn.Linear(self.total_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, n_targets)
            )

            self.logvar_head = nn.Sequential(
                nn.LayerNorm(self.total_dim),
                nn.Linear(self.total_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_targets)
            )

            trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
            total_params = sum(p.numel() for p in self.parameters())
            print(f"Trainable params: {trainable:,} / {total_params:,}")

        def forward(self, panorama):
            B = panorama.shape[0]

            # Get multi-scale features
            stage_feats = self.backbone(panorama)  # list of (B, C, H, W)

            # GAP pool each stage (simple, stable)
            pooled_feats = []
            for feat in stage_feats:
                pooled = feat.mean(dim=(2, 3))  # (B, C) - simple GAP
                pooled_feats.append(pooled)

            # Concatenate multi-scale features
            emb = torch.cat(pooled_feats, dim=1)  # (B, total_dim)

            # V15-style predictions with softplus (stable non-negative)
            mu_raw = self.mean_head(emb)
            mu = F.softplus(mu_raw)  # Always non-negative with smooth gradients

            logvar = torch.clamp(self.logvar_head(emb), -6, 3)

            return {
                'pred': mu,
                'logvar': logvar,
                'emb': emb,
            }

    class BiomassDatasetPanorama(Dataset):
        """
        V15-style crop-stitch panorama (NOT warp-resize like V16).
        Extracts L/C/R crops and stitches at pixel level.
        """
        def __init__(self, df, data_dir, crop_size=384, is_train=True):
            self.df = df.reset_index(drop=True)
            self.data_dir = Path(data_dir)
            self.crop_size = crop_size
            self.target_cols = ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]
            self.is_train = is_train

            self.mean = np.array([0.485, 0.456, 0.406])
            self.std = np.array([0.229, 0.224, 0.225])

            # Normal augmentations
            self.transforms = A.Compose([
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, p=0.3),
            ]) if is_train else None

        def __len__(self):
            return len(self.df)

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            img = cv2.cvtColor(cv2.imread(str(self.data_dir / row["image_path"])), cv2.COLOR_BGR2RGB)

            H, W = img.shape[:2]

            # Extract L/C/R crops (V15 style)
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

            # Resize each crop
            left_crop = cv2.resize(left_crop, (self.crop_size, self.crop_size))
            center_crop = cv2.resize(center_crop, (self.crop_size, self.crop_size))
            right_crop = cv2.resize(right_crop, (self.crop_size, self.crop_size))

            # Stitch at pixel level: (H, 3W, 3) - V15 style
            panorama = np.concatenate([left_crop, center_crop, right_crop], axis=1)

            # Apply augmentations to the whole panorama
            if self.transforms:
                panorama = self.transforms(image=panorama)["image"]

            # Normalize
            panorama = panorama.astype(np.float32) / 255.0
            panorama = (panorama - self.mean) / self.std
            panorama = torch.from_numpy(panorama).permute(2, 0, 1).float()  # (3, H, 3W)

            targets = torch.tensor([row[col] for col in self.target_cols], dtype=torch.float32)
            total_target = targets.sum()

            return {
                "panorama": panorama,
                "targets": targets,
                "total": total_target,
            }

    def collate_fn(batch):
        panorama = torch.stack([b["panorama"] for b in batch])
        targets = torch.stack([b["targets"] for b in batch])
        total = torch.stack([b["total"] for b in batch])
        return {"panorama": panorama, "targets": targets, "total": total}

    def gaussian_nll_loss(mu, logvar, target, reduction='mean'):
        var = torch.exp(logvar)
        loss = 0.5 * (logvar + (target - mu) ** 2 / (var + 1e-6))
        if reduction == 'mean':
            return loss.mean()
        return loss

    def metric_proxy_loss(pred, y):
        """V15's metric proxy loss - already has 50% weight on Total."""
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

    def soft_total_loss(pred, total_target):
        """
        Soft Total auxiliary loss - nudges sum toward Total without strict conservation.
        This is a "consistency penalty" that encourages pred.sum() ≈ total_target.
        """
        pred_total = pred.sum(dim=1)
        return F.mse_loss(torch.log1p(pred_total.clamp_min(1e-6)),
                         torch.log1p(total_target.clamp_min(1e-6)))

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

    def get_lr(optimizer):
        return optimizer.param_groups[0]['lr']

    def train_epoch(model, loader, optimizer, scaler, device, config):
        model.train()
        total_loss = 0
        total_nll = 0
        total_metric = 0
        total_aux = 0

        for batch in tqdm(loader, desc="Training"):
            panorama = batch["panorama"].to(device)
            targets = batch["targets"].to(device)
            total_targets = batch["total"].to(device)

            optimizer.zero_grad()

            with autocast():
                outputs = model(panorama)

                # V15-style losses
                nll_loss = gaussian_nll_loss(outputs['pred'], outputs['logvar'], targets)
                metric_loss = metric_proxy_loss(outputs['pred'], targets)
                sigma_reg = (outputs['logvar'] ** 2).mean() * config["sigma_penalty"]

                # V17's soft Total auxiliary loss (nudges, doesn't force)
                aux_total = soft_total_loss(outputs['pred'], total_targets)

                loss = nll_loss + config["lambda_metric"] * metric_loss + sigma_reg + config["lambda_total"] * aux_total

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            total_nll += nll_loss.item()
            total_metric += metric_loss.item()
            total_aux += aux_total.item()

        n = len(loader)
        return {
            "loss": total_loss / n,
            "nll": total_nll / n,
            "metric": total_metric / n,
            "aux_total": total_aux / n,
        }

    @torch.no_grad()
    def validate(model, loader, device):
        model.eval()
        all_preds, all_targets = [], []

        for batch in tqdm(loader, desc="Validating"):
            panorama = batch["panorama"].to(device)

            with autocast():
                out = model(panorama)
                pred = out['pred']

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
            BiomassDatasetPanorama(train_fold, data_path, CONFIG["crop_size"], True),
            CONFIG["batch_size"], shuffle=True, num_workers=4, pin_memory=True,
            collate_fn=collate_fn
        )
        val_loader = DataLoader(
            BiomassDatasetPanorama(val_fold, data_path, CONFIG["crop_size"], False),
            CONFIG["batch_size"], shuffle=False, num_workers=4, pin_memory=True,
            collate_fn=collate_fn
        )

        model = ConvNeXtMultiScaleGAP(
            CONFIG["model_name"],
            n_targets=CONFIG["n_targets"],
            hidden_dim=CONFIG["hidden_dim"],
            dropout=CONFIG["dropout"],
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

        # Warmup + cosine schedule
        def lr_lambda(epoch):
            if epoch < CONFIG["warmup_epochs"]:
                return (epoch + 1) / CONFIG["warmup_epochs"]
            else:
                progress = (epoch - CONFIG["warmup_epochs"]) / (CONFIG["epochs"] - CONFIG["warmup_epochs"])
                return 0.5 * (1 + np.cos(np.pi * progress))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        scaler = GradScaler()

        best_r2, best_state, patience_counter = -float("inf"), None, 0

        for epoch in range(CONFIG["epochs"]):
            print(f"\nEpoch {epoch+1}/{CONFIG['epochs']} (LR: {get_lr(optimizer):.2e})")
            train_metrics = train_epoch(model, train_loader, optimizer, scaler, device, CONFIG)
            val_r2, val_details = validate(model, val_loader, device)
            scheduler.step()

            print(f"Train - Loss: {train_metrics['loss']:.4f}, NLL: {train_metrics['nll']:.4f}, "
                  f"Metric: {train_metrics['metric']:.4f}, AuxTotal: {train_metrics['aux_total']:.4f}")
            print(f"Val R2: {val_r2:.4f}")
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
            save_path = data_path / f"convnext_large_v17_lite_fold{fold}.pth"
            try:
                md5_hash = save_weights_verified(best_state, save_path, vol)
                md5_manifest[f"fold{fold}"] = {
                    "file": f"convnext_large_v17_lite_fold{fold}.pth",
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
    manifest_path = data_path / "convnext_large_v17_lite_manifest.json"
    manifest_data = {
        "model": "convnext_large_v17_lite",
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
    print(f"Mean R2: {manifest_data['mean_r2']:.4f} +/- {manifest_data['std_r2']:.4f}")

    return manifest_data


@app.local_entrypoint()
def main():
    result = train_convnext_v17.remote()
    print(f"\nResults: {result}")
