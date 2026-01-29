"""
ConvNeXt-Large V21 - Residual Spatial Attention Pooling
========================================================
V20 base + Residual Attention Pooling:

emb = GAP + α * AttnPool, where α is initialized to 0

This is STABLE because:
- Model starts exactly as V20 (α=0 → pure GAP)
- Only learns to use attention if it helps
- Cannot collapse like V16's softmax attention

Architecture:
1. backbone with global_pool="" to get spatial features
2. GAP branch: feat.mean((2,3))
3. Attn branch: sigmoid(conv1x1(feat)) weighted pooling
4. Residual: emb = gap + α * attn (α learnable, init=0)

All V20 improvements kept: EMA, progressive resize, V15 aug
"""

import modal
import os

app = modal.App("convnext-large-v21-attn")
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
def train_convnext_v21():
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

    # CONFIG - V21: Residual Spatial Attention Pooling
    CONFIG = {
        "seed": 42,
        "n_folds": 1,  # Only 1 fold for quick testing
        "epochs": 35,  # 30 at 384px + 5 at 448px
        "batch_size": 12,
        # V15 optimizer settings
        "backbone_lr": 5e-5,
        "head_lr": 1e-3,
        "weight_decay": 1e-4,
        # Progressive resize: train at 384, fine-tune at 448
        "crop_size": 384,
        "crop_size_finetune": 448,
        "finetune_epochs": 5,  # Last 5 epochs at higher resolution
        "patience": 20,  # More patience for progressive training
        "n_targets": 3,
        # Head dimensions
        "hidden_dim": 512,
        "dropout": 0.1,
        # ConvNeXt model
        "model_name": "convnext_large.fb_in22k_ft_in1k",
        "drop_path_rate": 0.0,
        # No backbone warmup
        "backbone_warmup_epochs": 0,
        # EMA settings (using PyTorch AveragedModel)
        "ema_decay": 0.995,
        "ema_start_epoch": 3,  # Don't use EMA for validation until epoch 3
    }

    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(DATA_DIR)

    print("=" * 60)
    print("ConvNeXt-Large V21 - Residual Spatial Attention Pooling")
    print("=" * 60)
    print(f"Model: {CONFIG['model_name']}")
    print("IMPROVEMENTS:")
    print("  1. V20 base (V18-sane + V15 aug + EMA + progressive resize)")
    print("  2. Residual Attention Pooling: emb = GAP + α * AttnPool")
    print("  3. α initialized to 0 (starts as pure GAP, learns to use attention)")
    print(f"  4. Progressive resize: {CONFIG['crop_size']}→{CONFIG['crop_size_finetune']} (last {CONFIG['finetune_epochs']} epochs)")
    print(f"EMA: decay={CONFIG['ema_decay']}, start_epoch={CONFIG['ema_start_epoch']}")
    print(f"Training {CONFIG['n_folds']} fold, {CONFIG['epochs']} epochs")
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

    class ConvNeXtResidualAttn(nn.Module):
        """
        ConvNeXt with Residual Spatial Attention Pooling.

        emb = GAP + α * AttnPool, where α is initialized to 0

        This is STABLE because:
        - Model starts exactly like V20 (α=0 → pure GAP)
        - Only learns to use attention if it helps
        - Cannot collapse like V16's softmax attention
        """
        def __init__(self, model_name, n_targets=3, hidden_dim=512, dropout=0.1, drop_path_rate=0.0):
            super().__init__()

            print(f"Loading ConvNeXt from timm: {model_name}...")
            print(f"  drop_path_rate: {drop_path_rate}")
            # Use global_pool="" to get spatial features
            self.backbone = timm.create_model(
                model_name,
                pretrained=True,
                num_classes=0,
                global_pool="",  # No pooling - we'll do it ourselves
                drop_path_rate=drop_path_rate,
            )
            self.embed_dim = self.backbone.num_features
            self.n_targets = n_targets

            print(f"ConvNeXt embed_dim: {self.embed_dim}")
            print("Residual Attention Pooling: emb = GAP + α * AttnPool (α=0 init)")

            # Attention weight predictor (1x1 conv)
            self.attn_conv = nn.Conv2d(self.embed_dim, 1, kernel_size=1)

            # Residual weight α, initialized to 0 (starts as pure GAP)
            self.alpha = nn.Parameter(torch.zeros(1))

            # MLP head - outputs raw values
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
            # Get spatial features: (B, C, H, W)
            feat = self.backbone(panorama)

            # GAP branch
            gap = feat.mean(dim=(2, 3))  # (B, C)

            # Attention branch
            w = torch.sigmoid(self.attn_conv(feat))  # (B, 1, H, W)
            w_norm = w / (w.sum(dim=(2, 3), keepdim=True) + 1e-8)  # Normalize
            attn = (feat * w_norm).sum(dim=(2, 3))  # (B, C)

            # Residual combination: starts as pure GAP when α=0
            emb = gap + self.alpha * attn  # (B, C)

            raw = self.head(emb)  # (B, n_targets)
            pred_log = F.softplus(raw)

            return {'pred_log': pred_log, 'emb': emb, 'alpha': self.alpha.item()}

    class EMA:
        """
        Robust EMA implementation that handles freeze/unfreeze properly.
        - Tracks ALL floating-point params (not gated by requires_grad)
        - Decay warmup: responsive early, stable later
        """
        def __init__(self, model, decay=0.995, decay_start=0.90, warmup_updates=200):
            self.decay = decay
            self.decay_start = decay_start
            self.warmup_updates = warmup_updates
            self.num_updates = 0

            # Track ALL floating-point params (not gated by requires_grad)
            self.shadow = {}
            for name, p in model.named_parameters():
                if p.data.is_floating_point():
                    self.shadow[name] = p.data.detach().clone()

        @torch.no_grad()
        def update(self, model):
            self.num_updates += 1

            # Linear ramp of decay: responsive early, stable later
            if self.warmup_updates > 0 and self.num_updates < self.warmup_updates:
                t = self.num_updates / self.warmup_updates
                d = self.decay_start + t * (self.decay - self.decay_start)
            else:
                d = self.decay

            for name, p in model.named_parameters():
                if not p.data.is_floating_point():
                    continue
                # If new params appear (rare), register them
                if name not in self.shadow:
                    self.shadow[name] = p.data.detach().clone()
                self.shadow[name].mul_(d).add_(p.data, alpha=(1.0 - d))

        def apply_shadow(self, model):
            self.backup = {}
            for name, p in model.named_parameters():
                if not p.data.is_floating_point():
                    continue
                if name in self.shadow:
                    self.backup[name] = p.data.detach().clone()
                    p.data.copy_(self.shadow[name])

        def restore(self, model):
            for name, p in model.named_parameters():
                if name in self.backup:
                    p.data.copy_(self.backup[name])
            self.backup = {}

        def get_state_dict(self):
            """Get EMA weights as state dict (for saving)."""
            return {k: v.clone() for k, v in self.shadow.items()}

    class BiomassDatasetV20(Dataset):
        """
        V20 dataset: V18-sane + V15-style aug + progressive resize support
        1. Always 3 crops (no duplication fallback)
        2. Vertical centering in crops
        3. Panorama-level HFlip/VFlip (NO Rot90 - orientation matters)
        4. Dynamic crop_size for progressive resizing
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

        def set_crop_size(self, crop_size):
            """For progressive resizing - update crop size mid-training."""
            self.crop_size = crop_size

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

            # V20: Panorama-level augmentation (after stitching)
            # V15-style: HFlip + VFlip, NO Rot90 (orientation matters)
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
            # FIX 4: Store targets in log1p space for direct MSE training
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

            # V20: Update EMA per batch
            if ema is not None:
                ema.update(model)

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
            BiomassDatasetV20(train_fold, data_path, CONFIG["crop_size"], True),
            CONFIG["batch_size"], shuffle=True, num_workers=4, pin_memory=True,
            collate_fn=collate_fn
        )
        val_loader = DataLoader(
            BiomassDatasetV20(val_fold, data_path, CONFIG["crop_size"], False),
            CONFIG["batch_size"], shuffle=False, num_workers=4, pin_memory=True,
            collate_fn=collate_fn
        )

        model = ConvNeXtResidualAttn(
            CONFIG["model_name"],
            n_targets=CONFIG["n_targets"],
            hidden_dim=CONFIG["hidden_dim"],
            dropout=CONFIG["dropout"],
            drop_path_rate=CONFIG["drop_path_rate"],
        ).to(device)

        # Backbone/head parameter groups
        # head_params includes: attn_conv, alpha, head (everything non-backbone)
        backbone_params = list(model.backbone.parameters())
        head_params = [p for n, p in model.named_parameters() if not n.startswith("backbone")]

        print(f"Backbone params: {sum(p.numel() for p in backbone_params):,}")
        print(f"Head+Attn params: {sum(p.numel() for p in head_params):,}")
        print(f"Backbone LR: {CONFIG['backbone_lr']:.2e}")
        print(f"Head LR: {CONFIG['head_lr']:.2e}")
        print(f"Weight decay: {CONFIG['weight_decay']:.0e}")
        print(f"Backbone warmup: {CONFIG['backbone_warmup_epochs']} epochs (frozen)")

        # Only freeze backbone if warmup > 0
        if CONFIG["backbone_warmup_epochs"] > 0:
            for p in backbone_params:
                p.requires_grad = False

        optimizer = torch.optim.AdamW([
            {"params": backbone_params, "lr": CONFIG["backbone_lr"]},
            {"params": head_params, "lr": CONFIG["head_lr"]},
        ], weight_decay=CONFIG["weight_decay"])

        # Cosine schedule
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=CONFIG["epochs"], eta_min=1e-6
        )
        scaler = GradScaler()

        # V20: Robust EMA with decay warmup
        ema = EMA(model, decay=CONFIG["ema_decay"], decay_start=0.90, warmup_updates=200)
        print(f"EMA created (decay={CONFIG['ema_decay']}, warmup=200 updates)")

        best_r2, best_state, patience_counter = -float("inf"), None, 0
        finetune_start_epoch = CONFIG["epochs"] - CONFIG["finetune_epochs"]

        for epoch in range(CONFIG["epochs"]):
            # Unfreeze backbone after warmup
            if epoch == CONFIG["backbone_warmup_epochs"] and CONFIG["backbone_warmup_epochs"] > 0:
                print(f"\n*** Unfreezing backbone at epoch {epoch+1} ***")
                for p in backbone_params:
                    p.requires_grad = True

            # V20: Progressive resize - switch to higher resolution for fine-tuning
            if epoch == finetune_start_epoch:
                new_size = CONFIG["crop_size_finetune"]
                print(f"\n*** Progressive resize: {CONFIG['crop_size']} -> {new_size} ***")
                train_loader.dataset.set_crop_size(new_size)
                val_loader.dataset.set_crop_size(new_size)
                # Reduce LR for fine-tuning (backbone /3, head /2)
                for pg in optimizer.param_groups:
                    if pg["lr"] > 1e-4:  # head
                        pg["lr"] = pg["lr"] / 2
                    else:  # backbone
                        pg["lr"] = pg["lr"] / 3
                print(f"  LR reduced for fine-tuning")

            backbone_frozen = epoch < CONFIG["backbone_warmup_epochs"]
            use_ema = epoch >= CONFIG["ema_start_epoch"]

            print(f"\nEpoch {epoch+1}/{CONFIG['epochs']} (LR: {get_lr(optimizer):.2e}, EMA={use_ema})")
            train_metrics = train_epoch(model, train_loader, optimizer, scaler, device, ema, backbone_frozen)

            # V20: Validate with EMA weights after ema_start_epoch
            if use_ema:
                ema.apply_shadow(model)
                val_r2, val_details = validate(model, val_loader, device)
                ema.restore(model)
            else:
                val_r2, val_details = validate(model, val_loader, device)
            scheduler.step()

            print(f"Train Loss: {train_metrics['loss']:.4f}")
            print(f"Val R2: {val_r2:.4f} {'(EMA)' if use_ema else ''}")
            print(f"  Details: {val_details}")
            print(f"  α (attention weight): {model.alpha.item():.4f}")

            if val_r2 > best_r2:
                best_r2 = val_r2
                # Save EMA state if using EMA, otherwise model state
                if use_ema:
                    best_state = {k: v.cpu().clone() for k, v in ema.get_state_dict().items()}
                else:
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
                print(f"  -> New best R2: {best_r2:.4f}")
            else:
                patience_counter += 1
                if patience_counter >= CONFIG["patience"]:
                    print(f"Early stopping at epoch {epoch+1}")
                    break

        if best_state:
            save_path = data_path / f"convnext_large_v21_fold{fold}.pth"
            try:
                md5_hash = save_weights_verified(best_state, save_path, vol)
                md5_manifest[f"fold{fold}"] = {
                    "file": f"convnext_large_v21_fold{fold}.pth",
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
    manifest_path = data_path / "convnext_large_v21_manifest.json"
    manifest_data = {
        "model": "convnext_large_v21",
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
    result = train_convnext_v21.remote()
    print(f"\nResults: {result}")
