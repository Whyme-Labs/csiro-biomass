"""
DINOv2 4-Stream Windowing - Panorama-Native View Diversity
===========================================================
Key innovation:
1. 4 overlapping windows: W0 (left), W1 (left-center), W2 (right-center), W3 (right)
2. ~20% overlap between adjacent windows
3. Each window produces (μ_k, logσ²_k) for heteroscedastic fusion
4. Generalized inverse-variance weighting across K=4 windows
5. Optional global low-res view for scene-wide context
"""

import modal
import os

app = modal.App("dinov2-4stream")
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
def train_dinov2_4stream():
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
        "seed": 42,
        "n_folds": 5,
        "epochs": 15,
        "batch_size": 4,  # Match V15 (was 2)
        "backbone_lr": 1e-5,  # Match V15 (was 5e-6)
        "head_lr": 1e-3,
        "weight_decay": 1e-5,
        "img_size": 518,  # Native DINOv2 size for patch 14
        "patience": 10,
        "n_targets": 3,
        "hidden_dim": 512,
        "proj_dim": 256,
        "patch_hidden": 128,
        "dropout": 0.1,
        "token_dropout": 0.3,
        "unfreeze_layers": 4,  # Match V15 (was 2)
        "sigma_penalty": 0.01,
        "saliency_temp": 0.1,
        "num_windows": 4,
        "window_overlap": 0.2,  # 20% overlap
        "model_name": "vit_large_patch14_dinov2.lvd142m",
    }

    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(DATA_DIR)

    print("=" * 60)
    print("DINOv2 4-STREAM WINDOWING - PANORAMA-NATIVE VIEW DIVERSITY")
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

    class DINOv2FourStreamModel(nn.Module):
        """
        DINOv2 with 4-stream windowing for panoramic images.
        Each window produces (μ_k, logσ²_k) for generalized heteroscedastic fusion.
        """
        def __init__(self, model_name, n_targets=3, hidden_dim=512, proj_dim=256,
                     patch_hidden=128, dropout=0.1, token_dropout=0.3,
                     unfreeze_layers=2, saliency_temp=0.1, num_windows=4):
            super().__init__()

            print(f"Loading DINOv2 from timm: {model_name}...")
            self.backbone = timm.create_model(model_name, pretrained=True, num_classes=0)
            self.embed_dim = self.backbone.embed_dim
            self.n_targets = n_targets
            self.token_dropout = token_dropout
            self.saliency_temp = saliency_temp
            self.num_windows = num_windows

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
            print(f"Number of windows: {num_windows}")

            # Create per-window heads (shared backbone, separate heads)
            self.proj_layers = nn.ModuleList([
                nn.Sequential(
                    nn.LayerNorm(self.embed_dim),
                    nn.Linear(self.embed_dim, proj_dim)
                ) for _ in range(num_windows)
            ])

            self.saliency_proj = nn.Linear(self.embed_dim, 1)

            # Per-window density heads
            self.density_heads = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(proj_dim, patch_hidden),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(patch_hidden, n_targets),
                    nn.Softplus()
                ) for _ in range(num_windows)
            ])

            # Pooled dim: CLS + avg + saliency = 3 * proj_dim
            pooled_dim = proj_dim * 3

            # Per-window heteroscedastic heads
            self.mean_heads = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(pooled_dim, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, n_targets)
                ) for _ in range(num_windows)
            ])

            self.logvar_heads = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(pooled_dim, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, n_targets)
                ) for _ in range(num_windows)
            ])

        def _compute_saliency(self, patch_tokens):
            """Learned saliency projection."""
            saliency_scores = self.saliency_proj(patch_tokens).squeeze(-1)
            saliency_weights = F.softmax(saliency_scores / self.saliency_temp, dim=-1)
            return saliency_weights

        def _extract_features(self, x, window_idx):
            """Extract features for one window using shared backbone."""
            # Forward through backbone
            features = self.backbone.forward_features(x)

            # Extract CLS and patches
            if hasattr(self.backbone, 'num_prefix_tokens'):
                cls_token = features[:, 0]
                patch_tokens = features[:, self.backbone.num_prefix_tokens:]
            else:
                cls_token = features[:, 0]
                patch_tokens = features[:, 1:]

            # Compute saliency
            saliency_weights = self._compute_saliency(patch_tokens)

            # Project with window-specific layer
            proj_layer = self.proj_layers[window_idx]
            patch_proj = proj_layer(patch_tokens)
            cls_proj = proj_layer(cls_token)

            # Pooling
            avg_pool = patch_proj.mean(dim=1)
            saliency_pool = torch.einsum('bn,bnd->bd', saliency_weights, patch_proj)

            # Concatenate
            pooled = torch.cat([cls_proj, avg_pool, saliency_pool], dim=1)

            return pooled, patch_proj, saliency_weights

        def forward(self, windows, training=True):
            """
            Forward pass for all windows.
            windows: List of K tensors, each (B, C, H, W)
            """
            assert len(windows) == self.num_windows

            all_mu = []
            all_logvar = []
            all_patch_pred = []

            for k, x in enumerate(windows):
                # Extract features for this window
                pooled, patches, saliency = self._extract_features(x, k)

                # Token dropout during training
                if training and self.token_dropout > 0:
                    B, N, D = patches.shape
                    mask = torch.rand(B, N, 1, device=patches.device) > self.token_dropout
                    patches = patches * mask / (1 - self.token_dropout)

                # Per-patch density prediction
                density = self.density_heads[k](patches)
                patch_pred = torch.einsum('bn,bnt->bt', saliency, density)

                # Heteroscedastic predictions
                mu = self.mean_heads[k](pooled)
                logvar = torch.clamp(self.logvar_heads[k](pooled), -6, 3)

                all_mu.append(mu)
                all_logvar.append(logvar)
                all_patch_pred.append(patch_pred)

            # Stack: (K, B, T)
            all_mu = torch.stack(all_mu, dim=0)  # (K, B, T)
            all_logvar = torch.stack(all_logvar, dim=0)
            all_patch_pred = torch.stack(all_patch_pred, dim=0)

            # Generalized inverse-variance weighting across K windows
            # w_k = exp(-logvar_k), normalized
            weights = torch.exp(-all_logvar)  # (K, B, T)
            weights_sum = weights.sum(dim=0, keepdim=True) + 1e-6  # (1, B, T)
            normalized_weights = weights / weights_sum  # (K, B, T)

            # Fused mean: sum_k w_k * mu_k
            mu_fused = (normalized_weights * all_mu).sum(dim=0)  # (B, T)

            # Average patch predictions
            patch_pred_fused = all_patch_pred.mean(dim=0)  # (B, T)

            # Final prediction
            final_pred = (mu_fused + patch_pred_fused) / 2

            return {
                'pred': final_pred,
                'mu_fused': mu_fused,
                'all_mu': all_mu,
                'all_logvar': all_logvar,
                'all_patch_pred': all_patch_pred,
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

    class BiomassDataset4Window(Dataset):
        """Dataset that extracts 4 overlapping windows from panoramic images."""
        def __init__(self, df, data_dir, img_size=518, overlap=0.2, is_train=True):
            self.df = df.reset_index(drop=True)
            self.data_dir = Path(data_dir)
            self.img_size = img_size
            self.overlap = overlap
            self.target_cols = ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]

            self.mean = np.array([0.485, 0.456, 0.406])
            self.std = np.array([0.229, 0.224, 0.225])

            self.transforms = A.Compose([
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
            ]) if is_train else None

        def __len__(self):
            return len(self.df)

        def extract_four_windows(self, img):
            """
            Extract 4 overlapping square windows from panoramic image.
            Windows: W0 (left), W1 (left-center), W2 (right-center), W3 (right)
            With ~20% overlap between adjacent windows.
            """
            H, W = img.shape[:2]
            window_size = H  # Use height as window size (square windows)

            # Calculate window positions with overlap
            # Total width covered = 4 * window_size - 3 * overlap * window_size
            # = window_size * (4 - 3 * overlap)
            effective_width = window_size * (4 - 3 * self.overlap)

            if W < effective_width:
                # Image too narrow, scale it or use simple split
                # Fall back to evenly spaced windows
                step = max(1, (W - window_size) // 3) if W > window_size else 0
                positions = [min(i * step, max(0, W - window_size)) for i in range(4)]
            else:
                # Calculate positions for overlapping windows
                step = window_size * (1 - self.overlap)
                # Scale step to fit image width
                total_step_range = W - window_size
                if total_step_range > 0:
                    actual_step = total_step_range / 3
                    positions = [int(i * actual_step) for i in range(4)]
                else:
                    positions = [0, 0, 0, 0]

            windows = []
            for pos in positions:
                x_start = int(pos)
                x_end = min(x_start + window_size, W)
                if x_end - x_start < window_size:
                    x_start = max(0, x_end - window_size)
                window = img[:, x_start:x_start+window_size, :]
                windows.append(window)

            return windows

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            img = cv2.cvtColor(cv2.imread(str(self.data_dir / row["image_path"])), cv2.COLOR_BGR2RGB)

            if self.transforms:
                img = self.transforms(image=img)["image"]

            # Extract 4 windows
            windows = self.extract_four_windows(img)

            # Process each window
            processed_windows = []
            for window in windows:
                window = cv2.resize(window, (self.img_size, self.img_size))
                window = (window.astype(np.float32) / 255.0 - self.mean) / self.std
                window = torch.from_numpy(window).permute(2, 0, 1).float()
                processed_windows.append(window)

            targets = torch.tensor([row[col] for col in self.target_cols], dtype=torch.float32)

            return {
                "windows": processed_windows,  # List of 4 tensors
                "targets": targets
            }

    def collate_fn(batch):
        """Custom collate to handle list of windows."""
        num_windows = len(batch[0]["windows"])
        windows = [
            torch.stack([b["windows"][k] for b in batch])
            for k in range(num_windows)
        ]
        targets = torch.stack([b["targets"] for b in batch])
        return {"windows": windows, "targets": targets}

    def gaussian_nll_loss(mu, logvar, target, reduction='mean'):
        var = torch.exp(logvar)
        loss = 0.5 * (logvar + (target - mu) ** 2 / (var + 1e-6))
        if reduction == 'mean':
            return loss.mean()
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

    def train_epoch(model, loader, optimizer, scaler, device, sigma_penalty, num_windows):
        model.train()
        total_loss = 0

        for batch in tqdm(loader, desc="Training"):
            windows = [w.to(device) for w in batch["windows"]]
            targets = batch["targets"].to(device)

            optimizer.zero_grad()

            with autocast():
                outputs = model(windows, training=True)

                # Loss from all windows
                nll_loss = 0
                mse_patch_loss = 0
                for k in range(num_windows):
                    nll_loss += gaussian_nll_loss(
                        outputs['all_mu'][k], outputs['all_logvar'][k], targets)
                    mse_patch_loss += F.mse_loss(outputs['all_patch_pred'][k], targets)

                nll_loss /= num_windows
                mse_patch_loss /= num_windows

                mse_fused = F.mse_loss(outputs['pred'], targets)

                # Sigma regularization
                sigma_reg = outputs['all_logvar'].mean() * sigma_penalty

                loss = nll_loss + mse_patch_loss + mse_fused + sigma_reg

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
            windows = [w.to(device) for w in batch["windows"]]
            with autocast():
                outputs = model(windows, training=False)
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
            BiomassDataset4Window(train_fold, data_path, CONFIG["img_size"],
                                   CONFIG["window_overlap"], True),
            CONFIG["batch_size"], shuffle=True, num_workers=4, pin_memory=True,
            collate_fn=collate_fn
        )
        val_loader = DataLoader(
            BiomassDataset4Window(val_fold, data_path, CONFIG["img_size"],
                                   CONFIG["window_overlap"], False),
            CONFIG["batch_size"], shuffle=False, num_workers=4, pin_memory=True,
            collate_fn=collate_fn
        )

        model = DINOv2FourStreamModel(
            CONFIG["model_name"],
            n_targets=CONFIG["n_targets"],
            hidden_dim=CONFIG["hidden_dim"],
            proj_dim=CONFIG["proj_dim"],
            patch_hidden=CONFIG["patch_hidden"],
            dropout=CONFIG["dropout"],
            token_dropout=CONFIG["token_dropout"],
            unfreeze_layers=CONFIG["unfreeze_layers"],
            saliency_temp=CONFIG["saliency_temp"],
            num_windows=CONFIG["num_windows"]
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
            train_loss = train_epoch(model, train_loader, optimizer, scaler, device,
                                     CONFIG["sigma_penalty"], CONFIG["num_windows"])
            val_r2, val_details = validate(model, val_loader, device)
            scheduler.step()

            print(f"Train Loss: {train_loss:.4f}, Val R²: {val_r2:.4f}")
            print(f"  Details: {val_details}")

            if val_r2 > best_r2:
                best_r2 = val_r2
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
                print(f"  -> New best R²: {best_r2:.4f}")
            else:
                patience_counter += 1
                if patience_counter >= CONFIG["patience"]:
                    print(f"Early stopping at epoch {epoch+1}")
                    break

        if best_state:
            save_path = data_path / f"dinov2_4stream_fold{fold}.pth"
            try:
                md5_hash = save_weights_verified(best_state, save_path, vol)
                md5_manifest[f"fold{fold}"] = {
                    "file": f"dinov2_4stream_fold{fold}.pth",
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
    manifest_path = data_path / "dinov2_4stream_manifest.json"
    manifest_data = {
        "model": "dinov2_4stream",
        "config": CONFIG,
        "fold_results": fold_results,
        "mean_r2": float(np.mean([r for r in fold_results if r > -100])),
        "files": md5_manifest
    }
    with open(manifest_path, "w") as f:
        json.dump(manifest_data, f, indent=2)
    vol.commit()

    print("\n" + "=" * 60 + "\nTRAINING COMPLETE\n" + "=" * 60)
    print(f"Fold R²: {fold_results}")
    print(f"Mean R²: {manifest_data['mean_r2']:.4f}")

    return manifest_data


@app.local_entrypoint()
def main():
    result = train_dinov2_4stream.remote()
    print(f"\nResults: {result}")
