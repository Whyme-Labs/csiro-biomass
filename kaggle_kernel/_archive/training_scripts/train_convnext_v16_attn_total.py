"""
ConvNeXt-Large V16 - Attention Pooling + Mass-Conserving Head
=============================================================
Improvements over V15:
1. Attention pooling instead of GAP (spatial weighting)
2. Mass-conserving head: predict Total + proportions via softmax
3. Multi-scale features from stages 1/2/3 (last 3 of 4 stages)
4. Proper panorama: resize full image to 3:1 aspect ratio
"""

import modal
import os

app = modal.App("convnext-large-v16-attn-total")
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
def train_convnext_v16():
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
        "batch_size": 10,
        "backbone_lr": 5e-5,
        "head_lr": 1e-3,
        "weight_decay": 1e-4,
        "height": 384,
        "width": 1152,  # 3:1 aspect ratio
        "patience": 15,
        "n_targets": 3,
        # Head dimensions
        "hidden_dim": 512,
        "dropout": 0.1,
        # ConvNeXt model
        "model_name": "convnext_large.fb_in22k_ft_in1k",
        # Warmup
        "warmup_epochs": 2,
    }

    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(DATA_DIR)

    print("=" * 60)
    print("ConvNeXt-Large V16 (Attention Pooling + Mass-Conserving)")
    print("=" * 60)
    print(f"Model: {CONFIG['model_name']}")
    print("Improvements:")
    print("  1. Attention pooling (learned spatial weights)")
    print("  2. Mass-conserving head: Total + proportions")
    print("  3. Multi-scale features from stages 1/2/3 (last 3 stages)")
    print(f"  4. Proper panorama: ({CONFIG['height']}, {CONFIG['width']})")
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

    class ConvNeXtMultiScaleAttn(nn.Module):
        """
        ConvNeXt with:
        1. Multi-scale features from stages
        2. Attention pooling
        3. Mass-conserving head (Total + proportions)
        """
        def __init__(self, model_name, n_targets=3, hidden_dim=512, dropout=0.1):
            super().__init__()

            print(f"Loading ConvNeXt from timm (features_only): {model_name}...")
            self.backbone = timm.create_model(
                model_name,
                pretrained=True,
                features_only=True,
                out_indices=(1, 2, 3),  # stages 1, 2, 3 (0-indexed, so last 3 stages)
            )

            # Get feature dimensions for each stage
            # ConvNeXt-Large: stage1=192, stage2=384, stage3=768 (using last 3 stages)
            with torch.no_grad():
                dummy = torch.zeros(1, 3, 384, 1152)
                feats = self.backbone(dummy)
                self.stage_dims = [f.shape[1] for f in feats]
                print(f"Stage dimensions: {self.stage_dims}")

            self.n_targets = n_targets

            # Attention pooling for each stage
            self.attn_pools = nn.ModuleList([
                nn.Conv2d(dim, 1, kernel_size=1) for dim in self.stage_dims
            ])

            # Total embedding dimension after multi-scale pooling
            self.total_dim = sum(self.stage_dims)
            print(f"Total embedding dim: {self.total_dim}")
            print("Using ATTENTION POOLING (learned spatial weights)")

            # Mass-conserving head
            # Predict: log1p(total) and component proportions
            self.total_head = nn.Sequential(
                nn.LayerNorm(self.total_dim),
                nn.Linear(self.total_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1),  # log1p(total)
            )

            self.prop_head = nn.Sequential(
                nn.LayerNorm(self.total_dim),
                nn.Linear(self.total_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_targets),  # logits for proportions
            )

            # Uncertainty head
            self.logvar_head = nn.Sequential(
                nn.LayerNorm(self.total_dim),
                nn.Linear(self.total_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_targets),
            )

            trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
            total_params = sum(p.numel() for p in self.parameters())
            print(f"Trainable params: {trainable:,} / {total_params:,}")

        def forward(self, panorama):
            B = panorama.shape[0]

            # Get multi-scale features
            stage_feats = self.backbone(panorama)  # list of (B, C, H, W)

            # Attention pool each stage
            pooled_feats = []
            for feat, attn_conv in zip(stage_feats, self.attn_pools):
                # feat: (B, C, H, W)
                H, W = feat.shape[2], feat.shape[3]
                attn_logits = attn_conv(feat)  # (B, 1, H, W)
                attn_weights = torch.softmax(attn_logits.view(B, -1), dim=1).view(B, 1, H, W)
                pooled = (feat * attn_weights).sum(dim=(2, 3))  # (B, C)
                pooled_feats.append(pooled)

            # Concatenate multi-scale features
            emb = torch.cat(pooled_feats, dim=1)  # (B, total_dim)

            # Mass-conserving prediction
            total_log = self.total_head(emb)  # (B, 1) - predicts log1p(total)
            prop_logits = self.prop_head(emb)  # (B, 3) - logits for proportions
            props = torch.softmax(prop_logits, dim=1)  # (B, 3) - proportions sum to 1

            # Reconstruct components
            total = torch.expm1(total_log).clamp_min(0)  # (B, 1)
            pred = total * props  # (B, 3) - components

            logvar = torch.clamp(self.logvar_head(emb), -6, 3)

            return {
                'pred': pred,
                'total_log': total_log,
                'props': props,
                'logvar': logvar,
                'emb': emb,
            }

    class BiomassDatasetPanoramaV16(Dataset):
        """Dataset that resizes full image to 3:1 aspect ratio."""
        def __init__(self, df, data_dir, height=384, width=1152, is_train=True):
            self.df = df.reset_index(drop=True)
            self.data_dir = Path(data_dir)
            self.height = height
            self.width = width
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

            # Resize full image to 3:1 aspect ratio (proper panorama)
            # This preserves global continuity better than per-crop stitching
            panorama = cv2.resize(img, (self.width, self.height))

            # Apply augmentations
            if self.transforms:
                panorama = self.transforms(image=panorama)["image"]

            # Normalize
            panorama = panorama.astype(np.float32) / 255.0
            panorama = (panorama - self.mean) / self.std
            panorama = torch.from_numpy(panorama).permute(2, 0, 1).float()  # (3, H, W)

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

    def mass_conserving_loss(outputs, targets, total_targets):
        """
        Loss that explicitly optimizes Total (50% weight in metric).
        """
        pred = outputs['pred']
        total_log = outputs['total_log']

        # Component losses (log space)
        comp_loss = F.mse_loss(torch.log1p(pred.clamp_min(0)), torch.log1p(targets.clamp_min(0)))

        # Total loss (direct supervision on predicted total)
        pred_total_log = torch.log1p(pred.sum(dim=1, keepdim=True).clamp_min(0))
        true_total_log = torch.log1p(total_targets.unsqueeze(1).clamp_min(0))
        total_loss = F.mse_loss(pred_total_log, true_total_log)

        # Also supervise the total_log head directly
        total_head_loss = F.mse_loss(total_log, true_total_log)

        # GDM loss (clover + green)
        pred_gdm = pred[:, 0] + pred[:, 2]
        true_gdm = targets[:, 0] + targets[:, 2]
        gdm_loss = F.mse_loss(torch.log1p(pred_gdm.clamp_min(0)), torch.log1p(true_gdm.clamp_min(0)))

        # Weighted combination (emphasize Total since it's 50% of metric)
        loss = 0.3 * comp_loss + 0.4 * total_loss + 0.2 * total_head_loss + 0.1 * gdm_loss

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

    def train_epoch(model, loader, optimizer, scaler, device, config):
        model.train()
        total_loss = 0

        for batch in tqdm(loader, desc="Training"):
            panorama = batch["panorama"].to(device)
            targets = batch["targets"].to(device)
            total_targets = batch["total"].to(device)

            optimizer.zero_grad()

            with autocast():
                outputs = model(panorama)
                loss = mass_conserving_loss(outputs, targets, total_targets)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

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
            BiomassDatasetPanoramaV16(train_fold, data_path, CONFIG["height"], CONFIG["width"], True),
            CONFIG["batch_size"], shuffle=True, num_workers=4, pin_memory=True,
            collate_fn=collate_fn
        )
        val_loader = DataLoader(
            BiomassDatasetPanoramaV16(val_fold, data_path, CONFIG["height"], CONFIG["width"], False),
            CONFIG["batch_size"], shuffle=False, num_workers=4, pin_memory=True,
            collate_fn=collate_fn
        )

        model = ConvNeXtMultiScaleAttn(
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

            print(f"Train Loss: {train_metrics['loss']:.4f}")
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
            save_path = data_path / f"convnext_large_v16_attn_total_fold{fold}.pth"
            try:
                md5_hash = save_weights_verified(best_state, save_path, vol)
                md5_manifest[f"fold{fold}"] = {
                    "file": f"convnext_large_v16_attn_total_fold{fold}.pth",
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
    manifest_path = data_path / "convnext_large_v16_attn_total_manifest.json"
    manifest_data = {
        "model": "convnext_large_v16_attn_total",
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
    result = train_convnext_v16.remote()
    print(f"\nResults: {result}")
