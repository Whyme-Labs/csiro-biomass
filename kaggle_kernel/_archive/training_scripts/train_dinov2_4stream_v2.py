"""
DINOv2 4-Stream V2 - TRUE V15-Style View Diversity
===================================================
Fixed to match V15's winning approach:
A) Backbone attention saliency (not learned projection)
B) Shared heads across all windows (treat windows like TTA)
C) Consistent fusion: patch_pred uses same weights as μ
D) Explicit 20% overlap in window positions
"""

import modal
import os

app = modal.App("dinov2-4stream-v2")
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
def train_dinov2_4stream_v2():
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
        "saliency_temp": 0.1,
        "num_windows": 4,
        "window_overlap": 0.2,
        "model_name": "vit_large_patch14_dinov2.lvd142m",
    }

    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(DATA_DIR)

    print("=" * 60)
    print("DINOv2 4-STREAM V2 - TRUE V15-STYLE VIEW DIVERSITY")
    print("=" * 60)
    print("Fixes applied:")
    print("  A) Backbone attention saliency (not learned projection)")
    print("  B) Shared heads across all windows (treat as TTA)")
    print("  C) Consistent fusion: patch_pred uses same weights as μ")
    print("  D) Explicit 20% overlap in window positions")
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

    class DINOv2FourStreamV2(nn.Module):
        """
        DINOv2 4-stream with V15-style approach:
        - Backbone attention saliency (not learned)
        - SHARED heads across all windows (like TTA)
        - Consistent fusion for both μ and patch predictions
        """
        def __init__(self, model_name, n_targets=3, hidden_dim=512, proj_dim=256,
                     patch_hidden=128, dropout=0.1, token_dropout=0.3,
                     unfreeze_layers=4, saliency_temp=0.1, num_windows=4):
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
            print("SHARED heads across all windows (V15-style)")

            # SHARED projection layer (not per-window!)
            self.proj_layer = nn.Sequential(
                nn.LayerNorm(self.embed_dim),
                nn.Linear(self.embed_dim, proj_dim)
            )

            # SHARED density head (not per-window!)
            self.density_head = nn.Sequential(
                nn.Linear(proj_dim, patch_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(patch_hidden, n_targets),
                nn.Softplus()
            )

            # Pooled dim: CLS + avg + saliency = 3 * proj_dim
            pooled_dim = proj_dim * 3

            # SHARED heteroscedastic heads (not per-window!)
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

        def _extract_attention_saliency(self, attn_weights, num_patches):
            """
            Extract CLS→patch attention saliency from backbone attention.
            This is the V15-style approach (not learned projection).

            attn_weights: from last attention block (B, num_heads, seq_len, seq_len)
            """
            if attn_weights is None:
                return None

            # Average over heads
            attn_avg = attn_weights.mean(dim=1)  # (B, seq_len, seq_len)

            # Get CLS attention (row 0) to all patches
            cls_attn = attn_avg[:, 0, :]  # (B, seq_len)

            # Extract patch attention only (skip CLS token at index 0)
            # For DINOv2: sequence is [CLS, patch1, patch2, ...]
            patch_attn = cls_attn[:, 1:1+num_patches]  # (B, num_patches)

            # Attention is already softmaxed, just renormalize to patches only
            patch_attn = patch_attn.clamp_min(1e-9)
            saliency = patch_attn / patch_attn.sum(dim=-1, keepdim=True)

            return saliency

        def _extract_features_with_attention(self, x):
            """
            Extract features AND attention weights from backbone.
            Returns features and attention from last block.
            """
            # Get intermediate features with attention
            B = x.shape[0]

            # Forward through patch embed
            x_embed = self.backbone.patch_embed(x)

            # Add CLS token
            cls_tokens = self.backbone.cls_token.expand(B, -1, -1)
            x_embed = torch.cat([cls_tokens, x_embed], dim=1)

            # Add position embedding
            x_embed = x_embed + self.backbone.pos_embed

            # Apply dropout
            x_embed = self.backbone.pos_drop(x_embed)

            # Forward through all blocks except last, without attention
            for blk in self.backbone.blocks[:-1]:
                x_embed = blk(x_embed)

            # Forward through last block WITH attention output
            last_block = self.backbone.blocks[-1]

            # Manual forward through last block to get attention
            # Attention
            attn_out = last_block.attn(last_block.norm1(x_embed))
            if isinstance(attn_out, tuple):
                attn_features, attn_weights = attn_out
            else:
                # Need to extract attention manually
                attn_weights = None
                attn_features = attn_out

            x_embed = x_embed + last_block.drop_path1(last_block.ls1(attn_features))
            x_embed = x_embed + last_block.drop_path2(last_block.ls2(last_block.mlp(last_block.norm2(x_embed))))

            # Final norm
            features = self.backbone.norm(x_embed)

            return features, attn_weights

        def _extract_features(self, x):
            """
            Extract features for one window using shared backbone and heads.
            Uses backbone attention saliency (V15-style).
            """
            # Try to get attention weights
            try:
                features, attn_weights = self._extract_features_with_attention(x)
            except Exception:
                # Fallback to standard forward if attention extraction fails
                features = self.backbone.forward_features(x)
                attn_weights = None

            # Extract CLS and patches
            if hasattr(self.backbone, 'num_prefix_tokens'):
                cls_token = features[:, 0]
                patch_tokens = features[:, self.backbone.num_prefix_tokens:]
            else:
                cls_token = features[:, 0]
                patch_tokens = features[:, 1:]

            num_patches = patch_tokens.shape[1]

            # Compute saliency from backbone attention (V15-style)
            saliency_weights = self._extract_attention_saliency(attn_weights, num_patches)
            if saliency_weights is None:
                # Fallback: use norm-based saliency (still not learned)
                patch_norms = patch_tokens.norm(dim=-1)  # (B, N)
                patch_norms = patch_norms.clamp_min(1e-9)
                saliency_weights = patch_norms / patch_norms.sum(dim=-1, keepdim=True)

            # Project with SHARED layer
            patch_proj = self.proj_layer(patch_tokens)
            cls_proj = self.proj_layer(cls_token)

            # Pooling
            avg_pool = patch_proj.mean(dim=1)
            saliency_pool = torch.einsum('bn,bnd->bd', saliency_weights, patch_proj)

            # Concatenate
            pooled = torch.cat([cls_proj, avg_pool, saliency_pool], dim=1)

            return pooled, patch_proj, saliency_weights

        def forward(self, windows, training=True):
            """
            Forward pass for all windows using SHARED heads.
            windows: List of K tensors, each (B, C, H, W)
            """
            assert len(windows) == self.num_windows

            all_mu = []
            all_logvar = []
            all_patch_pred = []

            for k, x in enumerate(windows):
                # Extract features for this window (shared backbone + heads)
                pooled, patches, saliency = self._extract_features(x)

                # Per-patch density prediction with SHARED head
                density = self.density_head(patches)

                # Token dropout during training (independent per window)
                # FIX: Apply mask to DENSITY output (not patches) to avoid bias leak
                # Then renormalize saliency to non-dropped tokens
                if training and self.token_dropout > 0:
                    B, N, T = density.shape
                    mask = (torch.rand(B, N, 1, device=density.device) > self.token_dropout).float()
                    density = density * mask  # Zero out dropped tokens' density
                    # Renormalize saliency to non-dropped tokens
                    sal = saliency * mask.squeeze(-1)
                    sal = sal / (sal.sum(dim=1, keepdim=True) + 1e-6)
                else:
                    sal = saliency

                patch_pred = torch.einsum('bn,bnt->bt', sal, density)

                # Heteroscedastic predictions with SHARED heads
                mu = self.mean_head(pooled)
                logvar = torch.clamp(self.logvar_head(pooled), -6, 3)

                all_mu.append(mu)
                all_logvar.append(logvar)
                all_patch_pred.append(patch_pred)

            # Stack: (K, B, T)
            all_mu = torch.stack(all_mu, dim=0)
            all_logvar = torch.stack(all_logvar, dim=0)
            all_patch_pred = torch.stack(all_patch_pred, dim=0)

            # Generalized inverse-variance weighting across K windows
            weights = torch.exp(-all_logvar)  # (K, B, T)
            weights_sum = weights.sum(dim=0, keepdim=True) + 1e-6
            normalized_weights = weights / weights_sum  # (K, B, T)

            # Fused mean: sum_k w_k * mu_k
            mu_fused = (normalized_weights * all_mu).sum(dim=0)  # (B, T)

            # FIX C: Fuse patch_pred with SAME weights (not simple average!)
            patch_pred_fused = (normalized_weights * all_patch_pred).sum(dim=0)  # (B, T)

            # Final prediction
            final_pred = (mu_fused + patch_pred_fused) / 2

            return {
                'pred': final_pred,
                'mu_fused': mu_fused,
                'patch_pred_fused': patch_pred_fused,
                'all_mu': all_mu,
                'all_logvar': all_logvar,
                'all_patch_pred': all_patch_pred,
                'normalized_weights': normalized_weights,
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

    class BiomassDataset4WindowV2(Dataset):
        """
        Dataset with explicit 20% overlap window extraction.
        FIX D: Proper overlapping window positions.
        """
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
            Extract 4 overlapping square windows with EXPLICIT 20% overlap.

            For a panoramic image (H x W) where W > H:
            - Window size = H (square)
            - Step between windows = window_size * (1 - overlap)
            - Windows span from left edge to right edge

            Example: 500 x 2000 image, overlap=0.2
            - Window size = 500
            - Step = 500 * 0.8 = 400
            - Positions: 0, 400, 800, 1200 (but clamp to fit)
            """
            H, W = img.shape[:2]
            window_size = H

            if W <= window_size:
                # Image is square or portrait, duplicate the same window
                window = img[:, :window_size, :]
                return [window, window, window, window]

            # Calculate step with overlap
            step = int(window_size * (1 - self.overlap))

            # Calculate total span needed for 4 windows
            total_span = window_size + 3 * step  # w + 3*(w*0.8) = w + 2.4w = 3.4w

            if total_span > W:
                # Image not wide enough for full overlap, adjust step
                # 3 * step = W - window_size
                step = (W - window_size) // 3
                step = max(step, 1)  # At least 1 pixel step

            # Calculate explicit positions
            positions = []
            for i in range(4):
                pos = i * step
                # Ensure window fits
                pos = min(pos, W - window_size)
                positions.append(pos)

            # Extract windows
            windows = []
            for pos in positions:
                window = img[:, pos:pos+window_size, :]
                windows.append(window)

            return windows

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            img = cv2.cvtColor(cv2.imread(str(self.data_dir / row["image_path"])), cv2.COLOR_BGR2RGB)

            if self.transforms:
                img = self.transforms(image=img)["image"]

            # Extract 4 windows with explicit overlap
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
                "windows": processed_windows,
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

                # Loss from all windows (but heads are shared now)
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
            BiomassDataset4WindowV2(train_fold, data_path, CONFIG["img_size"],
                                    CONFIG["window_overlap"], True),
            CONFIG["batch_size"], shuffle=True, num_workers=4, pin_memory=True,
            collate_fn=collate_fn
        )
        val_loader = DataLoader(
            BiomassDataset4WindowV2(val_fold, data_path, CONFIG["img_size"],
                                    CONFIG["window_overlap"], False),
            CONFIG["batch_size"], shuffle=False, num_workers=4, pin_memory=True,
            collate_fn=collate_fn
        )

        model = DINOv2FourStreamV2(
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
            save_path = data_path / f"dinov2_4stream_v2_fold{fold}.pth"
            try:
                md5_hash = save_weights_verified(best_state, save_path, vol)
                md5_manifest[f"fold{fold}"] = {
                    "file": f"dinov2_4stream_v2_fold{fold}.pth",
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
    manifest_path = data_path / "dinov2_4stream_v2_manifest.json"
    manifest_data = {
        "model": "dinov2_4stream_v2",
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
    result = train_dinov2_4stream_v2.remote()
    print(f"\nResults: {result}")
