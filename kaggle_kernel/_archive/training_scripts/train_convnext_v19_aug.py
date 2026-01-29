"""
ConvNeXt-Large V19 - V18-sane + V15 Augmentation + EMA
======================================================
Build on V18-sane (0.758 CV) with augmentation fixes and EMA:

Changes from V18-sane:
1. REMOVE per-crop Rot90 (orientation can be meaningful in vegetation)
2. ADD panorama-level HFlip + VFlip (after stitching, before normalize)
3. ADD EMA for validation stability (reduces epoch-to-epoch variance)

Keep from V18-sane:
- Vertical centering in crops
- softplus on predictions
- V15 optimizer: backbone_lr=5e-5, weight_decay=1e-4, no drop_path
- Log-space regression

Target: Push from 0.758 towards 0.77+ (closer to DINOv3's 0.80)
"""

import modal
import os

app = modal.App("convnext-large-v19-aug")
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
def train_convnext_v19():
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
    import gc
    import json
    import warnings
    warnings.filterwarnings("ignore")

    # CONFIG - V15 optimizer settings (reverted from over-regularized V18)
    CONFIG = {
        "seed": 42,
        "n_folds": 1,  # Only 1 fold for quick testing
        "epochs": 30,
        "batch_size": 12,
        # FIX 3: Revert to V15 optimizer settings
        "backbone_lr": 5e-5,  # Back to V15 (was 2e-5 in V18)
        "head_lr": 1e-3,
        "weight_decay": 1e-4,  # Back to V15 (was 5e-4 in V18)
        "crop_size": 384,
        "patience": 15,
        "n_targets": 3,
        # Head dimensions
        "hidden_dim": 512,
        "dropout": 0.1,
        # ConvNeXt model - NO drop_path (V18 had 0.2)
        "model_name": "convnext_large.fb_in22k_ft_in1k",
        "drop_path_rate": 0.0,  # Disabled (was 0.2 in V18)
        # No backbone warmup (V18 had 2 epochs freeze)
        "backbone_warmup_epochs": 0,
        # EMA for validation stability (per-batch updates)
        # With 24 batches/epoch * 30 epochs = 720 updates
        # decay=0.999: 0.999^720 ≈ 0.49 (still slow)
        # decay=0.99: 0.99^720 ≈ 0.0007 (good!)
        "ema_decay": 0.99,
    }

    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(DATA_DIR)

    print("=" * 60)
    print("ConvNeXt-Large V19 (V18-sane + V15 Aug + EMA)")
    print("=" * 60)
    print(f"Model: {CONFIG['model_name']}")
    print("CHANGES from V18-sane:")
    print("  1. REMOVE Rot90 (orientation is meaningful)")
    print("  2. ADD panorama-level HFlip + VFlip")
    print("  3. ADD EMA for validation stability")
    print("KEEP from V18-sane:")
    print("  - Vertical centering, softplus, V15 optimizer")
    print("  - Log-space regression")
    print(f"Training only {CONFIG['n_folds']} fold for quick test")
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

    class ConvNeXtLogSpace(nn.Module):
        """
        ConvNeXt with log-space regression.
        FIX 2: Use softplus on output so pred_log >= 0 (matches log1p(y) range).
        This prevents gradient killing from clamp_min(0) in loss.
        """
        def __init__(self, model_name, n_targets=3, hidden_dim=512, dropout=0.1, drop_path_rate=0.0):
            super().__init__()

            print(f"Loading ConvNeXt from timm: {model_name}...")
            print(f"  drop_path_rate: {drop_path_rate}")
            self.backbone = timm.create_model(
                model_name,
                pretrained=True,
                num_classes=0,
                global_pool="avg",
                drop_path_rate=drop_path_rate,
            )
            self.embed_dim = self.backbone.num_features
            self.n_targets = n_targets

            print(f"ConvNeXt embed_dim: {self.embed_dim}")
            print("Log-space regression with softplus (pred_log >= 0)")

            # Simple MLP head - outputs raw values
            self.head = nn.Sequential(
                nn.LayerNorm(self.embed_dim),
                nn.Linear(self.embed_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, n_targets)
            )

            trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
            total = sum(p.numel() for p in self.parameters())
            print(f"Trainable params: {trainable:,} / {total:,}")

        def forward(self, panorama):
            emb = self.backbone(panorama)  # (B, embed_dim)
            raw = self.head(emb)  # (B, n_targets)
            # FIX 2: softplus ensures pred_log >= 0 (matches log1p(y) >= 0)
            # This gives smooth gradients even when raw < 0
            pred_log = F.softplus(raw)
            return {'pred_log': pred_log, 'emb': emb}

    class EMA:
        """
        Exponential Moving Average for model weights.
        Reduces epoch-to-epoch variance and improves generalization.
        """
        def __init__(self, model, decay=0.999):
            self.model = model
            self.decay = decay
            self.shadow = {}
            self.backup = {}
            for name, param in model.named_parameters():
                if param.requires_grad:
                    self.shadow[name] = param.data.clone()

        def update(self):
            for name, param in self.model.named_parameters():
                if param.requires_grad:
                    self.shadow[name] = (
                        self.decay * self.shadow[name] + (1.0 - self.decay) * param.data
                    )

        def apply_shadow(self):
            """Apply EMA weights to model for evaluation."""
            for name, param in self.model.named_parameters():
                if param.requires_grad:
                    self.backup[name] = param.data.clone()
                    param.data = self.shadow[name]

        def restore(self):
            """Restore original weights after evaluation."""
            for name, param in self.model.named_parameters():
                if param.requires_grad:
                    param.data = self.backup[name]
            self.backup = {}

    class BiomassDatasetV19(Dataset):
        """
        V19 dataset: V18-sane + V15-style augmentation
        1. Always 3 crops (no duplication fallback)
        2. Vertical centering in crops
        3. REMOVE Rot90 (orientation is meaningful in vegetation)
        4. ADD panorama-level HFlip + VFlip (after stitching)
        5. No ColorJitter (color is signal)
        """
        def __init__(self, df, data_dir, crop_size=384, is_train=True):
            self.df = df.reset_index(drop=True)
            self.data_dir = Path(data_dir)
            self.crop_size = crop_size
            self.target_cols = ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]
            self.is_train = is_train

            self.mean = np.array([0.485, 0.456, 0.406])
            self.std = np.array([0.229, 0.224, 0.225])

        def __len__(self):
            return len(self.df)

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            img = cv2.cvtColor(cv2.imread(str(self.data_dir / row["image_path"])), cv2.COLOR_BGR2RGB)

            H, W = img.shape[:2]

            # Always generate 3 crops, even if overlapping
            crop = min(H, W)  # Square crop size

            # Center vertically
            y0 = max((H - crop) // 2, 0)
            y1 = y0 + crop

            # Left crop: start at 0
            left_start = 0
            left_crop = img[y0:y1, left_start:left_start + crop, :]

            # Center crop: centered
            center_start = max((W - crop) // 2, 0)
            center_crop = img[y0:y1, center_start:center_start + crop, :]

            # Right crop: end at W
            right_start = max(W - crop, 0)
            right_crop = img[y0:y1, right_start:right_start + crop, :]

            # Resize each crop to target size
            left_crop = cv2.resize(left_crop, (self.crop_size, self.crop_size))
            center_crop = cv2.resize(center_crop, (self.crop_size, self.crop_size))
            right_crop = cv2.resize(right_crop, (self.crop_size, self.crop_size))

            # Stitch at pixel level FIRST: (H, 3W, 3)
            panorama = np.concatenate([left_crop, center_crop, right_crop], axis=1)

            # V19: Panorama-level augmentation (after stitching, before normalize)
            # REMOVED Rot90 (orientation is meaningful)
            # ADDED HFlip + VFlip on the stitched panorama
            if self.is_train:
                # HorizontalFlip with p=0.5
                if np.random.random() < 0.5:
                    panorama = np.fliplr(panorama).copy()
                # VerticalFlip with p=0.5
                if np.random.random() < 0.5:
                    panorama = np.flipud(panorama).copy()

            # Normalize
            panorama = panorama.astype(np.float32) / 255.0
            panorama = (panorama - self.mean) / self.std
            panorama = torch.from_numpy(panorama).permute(2, 0, 1).float()  # (3, H, 3W)

            targets = torch.tensor([row[col] for col in self.target_cols], dtype=torch.float32)
            targets_log = torch.log1p(targets)
            total_log = torch.log1p(targets.sum())

            return {
                "panorama": panorama,
                "targets": targets,
                "targets_log": targets_log,
                "total_log": total_log,
            }

    def collate_fn(batch):
        panorama = torch.stack([b["panorama"] for b in batch])
        targets = torch.stack([b["targets"] for b in batch])
        targets_log = torch.stack([b["targets_log"] for b in batch])
        total_log = torch.stack([b["total_log"] for b in batch])
        return {"panorama": panorama, "targets": targets,
                "targets_log": targets_log, "total_log": total_log}

    def log_space_loss(pred_log, targets_log, total_log):
        """
        Simple log-space MSE loss.
        Matches the scoring metric directly (R² in log1p space).

        FIX 2: No clamp needed since softplus guarantees pred_log >= 0.
        expm1(pred_log) is always >= 0 when pred_log >= 0.
        """
        # Component loss
        comp_loss = F.mse_loss(pred_log, targets_log)

        # Total loss (soft auxiliary - nudges sum consistency)
        # No clamp needed: pred_log >= 0 from softplus, so expm1(pred_log) >= 0
        pred_total_log = torch.log1p(torch.expm1(pred_log).sum(dim=1))
        total_aux = F.mse_loss(pred_total_log, total_log)

        # GDM loss (clover + green)
        pred_gdm_log = torch.log1p(
            torch.expm1(pred_log[:, 0]) + torch.expm1(pred_log[:, 2])
        )
        true_gdm_log = torch.log1p(
            torch.expm1(targets_log[:, 0]) + torch.expm1(targets_log[:, 2])
        )
        gdm_aux = F.mse_loss(pred_gdm_log, true_gdm_log)

        # Weighted: match competition metric weights
        # 0.1 * each component + 0.2 * GDM + 0.5 * Total
        # Approx: 0.3 * comp + 0.2 * gdm + 0.5 * total
        loss = 0.3 * comp_loss + 0.2 * gdm_aux + 0.5 * total_aux

        return loss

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

    def train_epoch(model, loader, optimizer, scaler, device, ema=None, backbone_frozen=False):
        model.train()
        total_loss = 0

        for batch in tqdm(loader, desc="Training"):
            panorama = batch["panorama"].to(device)
            targets_log = batch["targets_log"].to(device)
            total_log = batch["total_log"].to(device)

            optimizer.zero_grad()

            with autocast():
                outputs = model(panorama)
                loss = log_space_loss(outputs['pred_log'], targets_log, total_log)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            # V19: Update EMA per batch (not per epoch!)
            if ema is not None:
                ema.update()

            total_loss += loss.item()

        return {"loss": total_loss / len(loader)}

    @torch.no_grad()
    def validate(model, loader, device):
        model.eval()
        all_preds, all_targets = [], []

        for batch in tqdm(loader, desc="Validating"):
            panorama = batch["panorama"].to(device)

            with autocast():
                out = model(panorama)
                # Convert log predictions back to original space
                pred = torch.expm1(out['pred_log']).clamp_min(0)

            all_preds.append(pred.cpu().numpy())
            all_targets.append(batch["targets"].numpy())

        return weighted_r2_score(np.vstack(all_targets), np.vstack(all_preds))

    # Training loop - only 1 fold
    kfold = KFold(n_splits=5, shuffle=True, random_state=CONFIG["seed"])
    fold_results = []
    md5_manifest = {}

    for fold, (train_idx, val_idx) in enumerate(kfold.split(train_df)):
        if fold >= CONFIG["n_folds"]:
            break

        print(f"\n{'='*60}\nFOLD {fold}\n{'='*60}")
        train_fold = train_df.iloc[train_idx]
        val_fold = train_df.iloc[val_idx]

        train_loader = DataLoader(
            BiomassDatasetV19(train_fold, data_path, CONFIG["crop_size"], True),
            CONFIG["batch_size"], shuffle=True, num_workers=4, pin_memory=True,
            collate_fn=collate_fn
        )
        val_loader = DataLoader(
            BiomassDatasetV19(val_fold, data_path, CONFIG["crop_size"], False),
            CONFIG["batch_size"], shuffle=False, num_workers=4, pin_memory=True,
            collate_fn=collate_fn
        )

        model = ConvNeXtLogSpace(
            CONFIG["model_name"],
            n_targets=CONFIG["n_targets"],
            hidden_dim=CONFIG["hidden_dim"],
            dropout=CONFIG["dropout"],
            drop_path_rate=CONFIG["drop_path_rate"],
        ).to(device)

        # Backbone/head parameter groups
        backbone_params = list(model.backbone.parameters())
        head_params = [p for n, p in model.named_parameters() if not n.startswith("backbone")]

        print(f"Backbone params: {sum(p.numel() for p in backbone_params):,}")
        print(f"Head params: {sum(p.numel() for p in head_params):,}")
        print(f"Backbone LR: {CONFIG['backbone_lr']:.2e}")
        print(f"Head LR: {CONFIG['head_lr']:.2e}")
        print(f"Weight decay: {CONFIG['weight_decay']:.0e}")
        print(f"Backbone warmup: {CONFIG['backbone_warmup_epochs']} epochs (frozen)")

        # FIX 5: Freeze backbone initially, then unfreeze with lower LR
        for p in backbone_params:
            p.requires_grad = False

        optimizer = torch.optim.AdamW([
            {"params": backbone_params, "lr": CONFIG["backbone_lr"]},
            {"params": head_params, "lr": CONFIG["head_lr"]},
        ], weight_decay=CONFIG["weight_decay"])

        # Cosine schedule (no warmup ramp - we use backbone freeze instead)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=CONFIG["epochs"], eta_min=1e-6
        )
        scaler = GradScaler()

        # V19: EMA for validation stability
        ema = EMA(model, decay=CONFIG["ema_decay"])
        print(f"EMA decay: {CONFIG['ema_decay']}")

        best_r2, best_state, patience_counter = -float("inf"), None, 0

        for epoch in range(CONFIG["epochs"]):
            # Unfreeze backbone after warmup
            if epoch == CONFIG["backbone_warmup_epochs"]:
                print(f"\n*** Unfreezing backbone at epoch {epoch+1} ***")
                for p in backbone_params:
                    p.requires_grad = True
                # Note: Don't reinitialize EMA - keep accumulating from initial weights

            backbone_frozen = epoch < CONFIG["backbone_warmup_epochs"]

            print(f"\nEpoch {epoch+1}/{CONFIG['epochs']} (LR: {get_lr(optimizer):.2e}, backbone_frozen: {backbone_frozen})")
            train_metrics = train_epoch(model, train_loader, optimizer, scaler, device, ema, backbone_frozen)

            # V19: Validate with EMA weights (EMA updated per-batch in train_epoch)
            ema.apply_shadow()
            val_r2, val_details = validate(model, val_loader, device)
            ema.restore()

            scheduler.step()

            print(f"Train Loss: {train_metrics['loss']:.4f}")
            print(f"Val R2: {val_r2:.4f}")
            print(f"  Details: {val_details}")

            if val_r2 > best_r2:
                best_r2 = val_r2
                # V19: Save EMA weights (they performed best on validation)
                ema.apply_shadow()
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                ema.restore()
                patience_counter = 0
                print(f"  -> New best R2: {best_r2:.4f} (EMA)")
            else:
                patience_counter += 1
                if patience_counter >= CONFIG["patience"]:
                    print(f"Early stopping at epoch {epoch+1}")
                    break

        if best_state:
            save_path = data_path / f"convnext_large_v19_fold{fold}.pth"
            try:
                md5_hash = save_weights_verified(best_state, save_path, vol)
                md5_manifest[f"fold{fold}"] = {
                    "file": f"convnext_large_v19_fold{fold}.pth",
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
    manifest_path = data_path / "convnext_large_v19_manifest.json"
    manifest_data = {
        "model": "convnext_large_v19",
        "config": CONFIG,
        "fold_results": fold_results,
        "mean_r2": float(np.mean([r for r in fold_results if r > -100])),
        "files": md5_manifest
    }
    with open(manifest_path, "w") as f:
        json.dump(manifest_data, f, indent=2)
    vol.commit()

    print("\n" + "=" * 60 + "\nTRAINING COMPLETE\n" + "=" * 60)
    print(f"Fold R2: {fold_results}")
    print(f"Best R2: {manifest_data['mean_r2']:.4f}")

    return manifest_data


@app.local_entrypoint()
def main():
    result = train_convnext_v19.remote()
    print(f"\nResults: {result}")
