"""
DINOv2 2-Stream V15d - Stable Corrected Implementation
======================================================
Fixes from V15 without destabilizing:
1. Independent token dropout masks per stream
2. Mask density output (not patches) to avoid bias leak
3. Renormalize saliency to non-dropped tokens
4. Proper norm1 before attention computation
5. Variance-weighted patch fusion

Keeps original representation flow (post-last-block) for stability.
"""

import modal
import os

app = modal.App("dinov2-v15d")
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
        "timm>=0.9.0", "opencv-python-headless", "pandas", "numpy<2",
        "tqdm", "scikit-learn", "albumentations"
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
def train_v15d():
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
        "patch_hidden": 128,
        "dropout": 0.1,
        "token_dropout": 0.3,
        "unfreeze_layers": 4,
        "sigma_penalty": 0.01,
        "grad_clip": 1.0,  # Gradient clipping for stability
        "model_name": "vit_large_patch14_dinov2.lvd142m",
    }

    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(DATA_DIR)

    print("=" * 60)
    print("DINOv2 2-STREAM V15d - STABLE CORRECTED")
    print("=" * 60)
    print("Fixes applied:")
    print("  1. Independent token dropout masks per stream")
    print("  2. Mask density output (not patches) to avoid bias leak")
    print("  3. Renormalize saliency to non-dropped tokens")
    print("  4. Proper norm1 before attention computation")
    print("  5. Variance-weighted patch fusion")
    print("  6. Gradient clipping for stability")
    print("=" * 60)
    print(f"Config: {CONFIG}")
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

    class DINOv2V15dStable(nn.Module):
        """
        Stable corrected V15 implementation:
        - Keeps original post-last-block representation flow
        - Fixes token dropout and fusion
        - Uses norm1 for attention
        """
        def __init__(self, model_name, n_targets=3, hidden_dim=512, patch_hidden=128,
                     dropout=0.1, token_dropout=0.3, unfreeze_layers=4):
            super().__init__()

            self.backbone = timm.create_model(
                model_name,
                pretrained=True,
                num_classes=0,
            )
            self.embed_dim = self.backbone.embed_dim
            self.n_targets = n_targets
            self.token_dropout = token_dropout

            # Freeze most layers
            for param in self.backbone.parameters():
                param.requires_grad = False

            # Unfreeze last N layers
            num_blocks = len(self.backbone.blocks)
            for i in range(num_blocks - unfreeze_layers, num_blocks):
                for param in self.backbone.blocks[i].parameters():
                    param.requires_grad = True

            if hasattr(self.backbone, 'norm'):
                for param in self.backbone.norm.parameters():
                    param.requires_grad = True

            print(f"DINOv2 embed_dim: {self.embed_dim}")
            print(f"Unfreezing last {unfreeze_layers} blocks")

            # Patchwise Density Heads (per stream)
            self.patch_density_left = nn.Sequential(
                nn.Linear(self.embed_dim, patch_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(patch_hidden, n_targets),
                nn.Softplus()
            )
            self.patch_density_right = nn.Sequential(
                nn.Linear(self.embed_dim, patch_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(patch_hidden, n_targets),
                nn.Softplus()
            )

            # Heteroscedastic Heads
            pooled_dim = self.embed_dim * 3

            self.mean_head_left = nn.Sequential(
                nn.Linear(pooled_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_targets)
            )
            self.logvar_head_left = nn.Sequential(
                nn.Linear(pooled_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_targets)
            )

            self.mean_head_right = nn.Sequential(
                nn.Linear(pooled_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_targets)
            )
            self.logvar_head_right = nn.Sequential(
                nn.Linear(pooled_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_targets)
            )

        def _compute_attention_weights(self, x):
            """
            FIX: Compute attention weights using norm1(x) like timm does.
            Uses the last block's attention but with proper normalization.
            """
            last_block = self.backbone.blocks[-1]
            attn = last_block.attn

            # FIX: Apply norm1 BEFORE qkv projection (this is what timm does!)
            x_normed = last_block.norm1(x)

            B, N, C = x_normed.shape
            qkv = attn.qkv(x_normed).reshape(B, N, 3, attn.num_heads, C // attn.num_heads)
            qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, heads, N, head_dim)
            q, k, v = qkv[0], qkv[1], qkv[2]

            scale = (C // attn.num_heads) ** -0.5
            attn_weights = (q @ k.transpose(-2, -1)) * scale
            attn_weights = attn_weights.softmax(dim=-1)

            # Get CLS→patch attention (average over heads)
            cls_to_patch_attn = attn_weights[:, :, 0, 1:].mean(dim=1)  # (B, N-1)

            return cls_to_patch_attn

        def _extract_features(self, pixel_values):
            """
            Extract features with attention pooling.
            Uses POST-last-block tokens for stability.
            """
            # Get patch embeddings through backbone
            x = self.backbone.patch_embed(pixel_values)
            x = self.backbone._pos_embed(x)
            x = self.backbone.patch_drop(x)
            x = self.backbone.norm_pre(x)

            # Pass through all blocks EXCEPT last
            for blk in self.backbone.blocks[:-1]:
                x = blk(x)

            # Compute attention weights with norm1 (FIX)
            attn_weights = self._compute_attention_weights(x)

            # Apply last block (standard flow for stability)
            x = self.backbone.blocks[-1](x)
            x = self.backbone.norm(x)

            # Extract CLS and patch tokens (POST-last-block)
            cls_token = x[:, 0]  # (B, D)
            patch_tokens = x[:, 1:]  # (B, N-1, D)

            # Pooling
            avg_pool = patch_tokens.mean(dim=1)
            attn_pool = torch.einsum('bn,bnd->bd', attn_weights, patch_tokens)

            pooled = torch.cat([cls_token, avg_pool, attn_pool], dim=1)  # (B, 3*D)

            return pooled, patch_tokens, attn_weights

        def forward(self, x_left, x_right, training=True):
            # Extract features
            pooled_left, patches_left, attn_left = self._extract_features(x_left)
            pooled_right, patches_right, attn_right = self._extract_features(x_right)

            # Compute density FIRST (before token dropout)
            density_left = self.patch_density_left(patches_left)  # (B, N, T)
            density_right = self.patch_density_right(patches_right)

            # FIX: Independent token dropout masks per stream
            # Also: Apply mask to DENSITY output (not patches) to avoid bias leak
            if training and self.token_dropout > 0:
                B, N, T = density_left.shape

                # Independent masks for each stream!
                mask_left = (torch.rand(B, N, 1, device=density_left.device) > self.token_dropout).float()
                mask_right = (torch.rand(B, N, 1, device=density_right.device) > self.token_dropout).float()

                # Zero out dropped tokens' density
                density_left = density_left * mask_left
                density_right = density_right * mask_right

                # Renormalize attention weights to non-dropped tokens
                sal_left = attn_left * mask_left.squeeze(-1)
                sal_left = sal_left / (sal_left.sum(dim=1, keepdim=True) + 1e-6)
                sal_right = attn_right * mask_right.squeeze(-1)
                sal_right = sal_right / (sal_right.sum(dim=1, keepdim=True) + 1e-6)
            else:
                sal_left = attn_left
                sal_right = attn_right

            # Attention-weighted aggregation of densities
            patch_pred_left = torch.einsum('bn,bnt->bt', sal_left, density_left)
            patch_pred_right = torch.einsum('bn,bnt->bt', sal_right, density_right)

            # Heteroscedastic predictions
            mu_left = self.mean_head_left(pooled_left)
            logvar_left = self.logvar_head_left(pooled_left)
            mu_right = self.mean_head_right(pooled_right)
            logvar_right = self.logvar_head_right(pooled_right)

            # Clamp logvar for numerical stability
            logvar_left = logvar_left.clamp(-10, 10)
            logvar_right = logvar_right.clamp(-10, 10)

            # Inverse-variance weighting
            w_left = torch.exp(-logvar_left)
            w_right = torch.exp(-logvar_right)

            eps = 1e-6
            mu_fused = (w_left * mu_left + w_right * mu_right) / (w_left + w_right + eps)

            # FIX: Variance-weighted patch fusion (same weights as mu)
            patch_pred_fused = (w_left * patch_pred_left + w_right * patch_pred_right) / (w_left + w_right + eps)

            # Final prediction
            final_pred = (mu_fused + patch_pred_fused) / 2

            return final_pred, mu_fused, logvar_left, logvar_right

    # Dataset
    class BiomassDataset(Dataset):
        def __init__(self, df, img_size, transform=None, is_train=True):
            self.df = df.reset_index(drop=True)
            self.img_size = img_size
            self.transform = transform
            self.is_train = is_train
            self.targets = ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]
            self.data_path = Path(DATA_DIR)

        def __len__(self):
            return len(self.df)

        def _create_two_stream_crops(self, img):
            """Create left and right crops with overlap."""
            h, w = img.shape[:2]
            crop_w = int(w * 0.6)
            left_img = img[:, :crop_w]
            right_img = img[:, w - crop_w:]

            left_img = cv2.resize(left_img, (self.img_size, self.img_size))
            right_img = cv2.resize(right_img, (self.img_size, self.img_size))

            return left_img, right_img

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            img_path = self.data_path / row["image_path"]
            img = cv2.imread(str(img_path))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            left_img, right_img = self._create_two_stream_crops(img)

            if self.transform:
                left_aug = self.transform(image=left_img)["image"]
                right_aug = self.transform(image=right_img)["image"]
            else:
                left_aug = left_img
                right_aug = right_img

            left_tensor = torch.tensor(left_aug.transpose(2, 0, 1), dtype=torch.float32) / 255.0
            right_tensor = torch.tensor(right_aug.transpose(2, 0, 1), dtype=torch.float32) / 255.0

            mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
            left_tensor = (left_tensor - mean) / std
            right_tensor = (right_tensor - mean) / std

            targets = torch.tensor([row[t] for t in self.targets], dtype=torch.float32)

            return left_tensor, right_tensor, targets

    # Augmentations
    train_transform = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5),
    ])

    # Training loop
    kfold = KFold(n_splits=CONFIG["n_folds"], shuffle=True, random_state=CONFIG["seed"])
    fold_results = []
    md5_manifest = {}

    for fold, (train_idx, val_idx) in enumerate(kfold.split(train_df)):
        print(f"\n{'='*60}")
        print(f"FOLD {fold}")
        print(f"{'='*60}")

        train_data = train_df.iloc[train_idx]
        val_data = train_df.iloc[val_idx]

        train_ds = BiomassDataset(train_data, CONFIG["img_size"], train_transform, is_train=True)
        val_ds = BiomassDataset(val_data, CONFIG["img_size"], None, is_train=False)

        train_loader = DataLoader(train_ds, batch_size=CONFIG["batch_size"],
                                  shuffle=True, num_workers=4, pin_memory=True)
        val_loader = DataLoader(val_ds, batch_size=CONFIG["batch_size"],
                                shuffle=False, num_workers=4, pin_memory=True)

        # Create model
        model = DINOv2V15dStable(
            CONFIG["model_name"],
            n_targets=CONFIG["n_targets"],
            hidden_dim=CONFIG["hidden_dim"],
            patch_hidden=CONFIG["patch_hidden"],
            dropout=CONFIG["dropout"],
            token_dropout=CONFIG["token_dropout"],
            unfreeze_layers=CONFIG["unfreeze_layers"]
        ).to(device)

        # Optimizer
        backbone_params = [p for n, p in model.named_parameters() if "backbone" in n and p.requires_grad]
        head_params = [p for n, p in model.named_parameters() if "backbone" not in n and p.requires_grad]

        optimizer = torch.optim.AdamW([
            {"params": backbone_params, "lr": CONFIG["backbone_lr"]},
            {"params": head_params, "lr": CONFIG["head_lr"]}
        ], weight_decay=CONFIG["weight_decay"])

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CONFIG["epochs"])
        scaler = GradScaler()

        best_r2 = -float('inf')
        best_model_state = None
        patience_counter = 0

        for epoch in range(CONFIG["epochs"]):
            print(f"\nEpoch {epoch + 1}/{CONFIG['epochs']}")

            # Training
            model.train()
            train_loss = 0
            nan_batches = 0

            for batch in tqdm(train_loader, desc="Training"):
                left, right, targets = [x.to(device) for x in batch]

                optimizer.zero_grad()
                with autocast():
                    pred, mu_fused, logvar_left, logvar_right = model(left, right, training=True)

                    # Check for NaN
                    if torch.isnan(pred).any():
                        nan_batches += 1
                        continue

                    # MSE loss
                    mse_loss = F.mse_loss(pred, targets)

                    # Sigma penalty
                    sigma_loss = CONFIG["sigma_penalty"] * (logvar_left.exp().mean() + logvar_right.exp().mean())

                    loss = mse_loss + sigma_loss

                    # Skip if loss is NaN or Inf
                    if torch.isnan(loss) or torch.isinf(loss):
                        nan_batches += 1
                        continue

                scaler.scale(loss).backward()

                # Gradient clipping for stability
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), CONFIG["grad_clip"])

                scaler.step(optimizer)
                scaler.update()

                train_loss += loss.item()

            scheduler.step()

            if nan_batches > 0:
                print(f"  Warning: {nan_batches} batches skipped due to NaN/Inf")

            # Validation
            model.eval()
            all_preds = []
            all_targets = []

            with torch.no_grad():
                for batch in tqdm(val_loader, desc="Validating"):
                    left, right, targets = [x.to(device) for x in batch]
                    with autocast():
                        pred, _, _, _ = model(left, right, training=False)

                    # Replace NaN with 0 (safe default)
                    pred = torch.nan_to_num(pred, nan=0.0)

                    all_preds.append(pred.cpu().numpy())
                    all_targets.append(targets.cpu().numpy())

            all_preds = np.concatenate(all_preds)
            all_targets = np.concatenate(all_targets)

            # Check for NaN in final predictions
            if np.isnan(all_preds).any():
                print("  Warning: NaN in predictions, replacing with 0")
                all_preds = np.nan_to_num(all_preds, nan=0.0)

            # Per-target R2
            target_names = ["clover", "dead", "green"]
            per_target_r2 = {}
            for i, name in enumerate(target_names):
                per_target_r2[name] = float(r2_score(all_targets[:, i], all_preds[:, i]))

            mean_r2 = float(np.mean([per_target_r2[n] for n in target_names]))

            print(f"Train Loss: {train_loss/max(1, len(train_loader) - nan_batches):.4f}, Val R\u00b2: {mean_r2:.4f}")
            print(f"  Details: {per_target_r2}")

            if mean_r2 > best_r2:
                best_r2 = mean_r2
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
                print(f"  -> New best R\u00b2: {best_r2:.4f}")
            else:
                patience_counter += 1
                if patience_counter >= CONFIG["patience"]:
                    print(f"Early stopping at epoch {epoch + 1}")
                    break

        # Save best model
        fold_results.append(best_r2)
        save_path = data_path / f"dinov2_v15d_fold{fold}.pth"
        md5_hash = save_weights_verified(best_model_state, save_path, vol)
        md5_manifest[f"fold{fold}"] = {"md5": md5_hash, "r2": float(best_r2)}
        print(f"Fold {fold}: R\u00b2={best_r2:.4f}, MD5={md5_hash}")

        del model, optimizer, scheduler, scaler
        gc.collect()
        torch.cuda.empty_cache()

    # Save results
    print(f"\n{'='*60}")
    print("TRAINING COMPLETE")
    print(f"{'='*60}")
    print(f"Fold R\u00b2: {fold_results}")
    print(f"Mean R\u00b2: {np.mean(fold_results):.4f}")

    results = {
        "model": "dinov2_v15d_stable",
        "config": CONFIG,
        "fold_results": fold_results,
        "mean_r2": float(np.mean(fold_results)),
        "files": md5_manifest
    }

    with open(data_path / "dinov2_v15d_results.json", "w") as f:
        json.dump(results, f, indent=2)
    vol.commit()

    return results


@app.local_entrypoint()
def main():
    result = train_v15d.remote()
    print(f"\nResults: {result}")
