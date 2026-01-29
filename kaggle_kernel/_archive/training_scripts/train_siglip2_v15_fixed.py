"""
SigLIP2 V15-Fixed - Proper NaFlex Preprocessing + Mask-Aware Pooling
=====================================================================
Key fixes:
1. Use Siglip2ImageProcessor with native normalization (mean=std=0.5)
2. Handle NaFlex padding semantics (max_num_patches=256)
3. Mask-aware saliency pooling - ignore padded tokens
4. Use pooler_output as global, last_hidden_state as patch tokens
"""

import modal
import os

app = modal.App("siglip2-v15-fixed")
vol = modal.Volume.from_name("biomass-data", create_if_missing=True)
DATA_DIR = "/data"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1-mesa-glx", "libglib2.0-0")
    .pip_install(
        "torch==2.3.0", "torchvision",
        extra_options="--index-url https://download.pytorch.org/whl/cu121"
    )
    .pip_install(
        "transformers>=4.45.0", "opencv-python-headless",
        "pandas", "numpy<2", "tqdm", "scikit-learn", "albumentations",
        "safetensors", "huggingface_hub", "accelerate"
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
def train_siglip2_v15_fixed():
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
    import warnings
    warnings.filterwarnings("ignore")

    from transformers import AutoModel, AutoImageProcessor

    CONFIG = {
        "seed": 42,
        "n_folds": 5,
        "epochs": 15,
        "batch_size": 4,
        "backbone_lr": 1e-5,  # Match V15 (was 5e-6)
        "head_lr": 1e-3,
        "weight_decay": 1e-5,
        "img_size": 512,  # Will be handled by processor with NaFlex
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
        "model_name": "google/siglip2-large-patch16-512",
    }

    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(DATA_DIR)

    print("=" * 60)
    print("SIGLIP2 V15-FIXED - PROPER NAFLEX + MASK-AWARE POOLING")
    print("=" * 60)
    print(f"Config: {CONFIG}")
    print(f"Device: {device}")

    # Load processor - CRITICAL: Use native SigLIP2 preprocessing
    print("Loading SigLIP2 processor...")
    processor = AutoImageProcessor.from_pretrained(CONFIG["model_name"])
    print(f"Processor config: mean={processor.image_mean}, std={processor.image_std}")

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

    class SigLIP2MaskAwareModel(nn.Module):
        """
        SigLIP2 with proper NaFlex handling and mask-aware pooling.
        Key: Use processor's padding mask to ignore padded tokens in pooling.
        """
        def __init__(self, model_name, n_targets=3, hidden_dim=512, proj_dim=256,
                     patch_hidden=128, dropout=0.1, token_dropout=0.3,
                     unfreeze_layers=2, saliency_temp=0.1):
            super().__init__()

            print(f"Loading SigLIP2 from {model_name}...")
            self.backbone = AutoModel.from_pretrained(model_name)
            # SigLIP uses nested vision_config
            if hasattr(self.backbone.config, 'vision_config'):
                self.embed_dim = self.backbone.config.vision_config.hidden_size
            else:
                self.embed_dim = self.backbone.config.hidden_size
            self.n_targets = n_targets
            self.token_dropout = token_dropout
            self.saliency_temp = saliency_temp

            # Freeze all layers first
            for param in self.backbone.parameters():
                param.requires_grad = False

            # Unfreeze last N layers
            if hasattr(self.backbone, 'vision_model') and hasattr(self.backbone.vision_model, 'encoder'):
                encoder = self.backbone.vision_model.encoder
                num_layers = len(encoder.layers)
                layers_to_unfreeze = list(range(num_layers - unfreeze_layers, num_layers))
                print(f"Unfreezing layers: {layers_to_unfreeze} (of {num_layers} total)")
                for layer_idx in layers_to_unfreeze:
                    for param in encoder.layers[layer_idx].parameters():
                        param.requires_grad = True

            # Unfreeze final layernorm
            for name, param in self.backbone.named_parameters():
                if 'post_layernorm' in name.lower() or 'final_layer_norm' in name.lower():
                    param.requires_grad = True

            trainable = sum(p.numel() for p in self.backbone.parameters() if p.requires_grad)
            total = sum(p.numel() for p in self.backbone.parameters())
            print(f"SigLIP2 embed_dim: {self.embed_dim}")
            print(f"Trainable backbone params: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")

            # Project to fixed dimension
            self.proj_left = nn.Sequential(
                nn.LayerNorm(self.embed_dim),
                nn.Linear(self.embed_dim, proj_dim)
            )
            self.proj_right = nn.Sequential(
                nn.LayerNorm(self.embed_dim),
                nn.Linear(self.embed_dim, proj_dim)
            )

            # Saliency projection
            self.saliency_proj = nn.Linear(self.embed_dim, 1)

            # Patchwise Density Head
            self.patch_density_left = nn.Sequential(
                nn.Linear(proj_dim, patch_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(patch_hidden, n_targets),
                nn.Softplus()
            )
            self.patch_density_right = nn.Sequential(
                nn.Linear(proj_dim, patch_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(patch_hidden, n_targets),
                nn.Softplus()
            )

            # Pooled dim: global (pooler) + avg + saliency_weighted = 3 * proj_dim
            pooled_dim = proj_dim * 3

            # Heteroscedastic heads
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

            # Global projection for pooler output
            self.global_proj_left = nn.Sequential(
                nn.LayerNorm(self.embed_dim),
                nn.Linear(self.embed_dim, proj_dim)
            )
            self.global_proj_right = nn.Sequential(
                nn.LayerNorm(self.embed_dim),
                nn.Linear(self.embed_dim, proj_dim)
            )

        def _compute_mask_aware_saliency(self, patch_tokens, attention_mask=None):
            """
            Compute saliency weights with mask awareness.
            Padded tokens (mask=0) should not contribute to saliency.
            """
            saliency_scores = self.saliency_proj(patch_tokens).squeeze(-1)  # (B, N)

            if attention_mask is not None:
                # Mask out padded tokens with large negative value
                saliency_scores = saliency_scores.masked_fill(~attention_mask.bool(), float('-inf'))

            saliency_weights = F.softmax(saliency_scores / self.saliency_temp, dim=-1)
            return saliency_weights

        def _extract_features(self, pixel_values, proj_layer, global_proj, attention_mask=None):
            """
            Extract features with mask-aware pooling.
            SigLIP2 outputs: pooler_output (global), last_hidden_state (patch tokens)
            CRITICAL: Pass pixel_attention_mask to backbone so attention ignores padded tokens!
            """
            outputs = self.backbone.vision_model(
                pixel_values=pixel_values,
                pixel_attention_mask=attention_mask,  # CRITICAL for NaFlex!
                output_hidden_states=True,
                return_dict=True
            )

            # Get pooler output (global representation)
            if hasattr(outputs, 'pooler_output') and outputs.pooler_output is not None:
                global_feat = outputs.pooler_output  # (B, D)
            else:
                # Fallback: mean pool over all tokens
                global_feat = outputs.last_hidden_state.mean(dim=1)

            # Get patch tokens (excluding CLS if present)
            hidden_states = outputs.last_hidden_state  # (B, N, D)

            # For SigLIP2, typically no CLS token, all are patch tokens
            patch_tokens = hidden_states  # (B, N, D)

            # Compute mask-aware saliency
            saliency_weights = self._compute_mask_aware_saliency(patch_tokens, attention_mask)

            # Project
            patch_proj = proj_layer(patch_tokens)  # (B, N, proj_dim)
            global_proj_feat = global_proj(global_feat)  # (B, proj_dim)

            # Mask-aware average pooling
            if attention_mask is not None:
                mask_expanded = attention_mask.unsqueeze(-1).float()  # (B, N, 1)
                avg_pool = (patch_proj * mask_expanded).sum(dim=1) / (mask_expanded.sum(dim=1) + 1e-6)
            else:
                avg_pool = patch_proj.mean(dim=1)

            # Saliency-weighted pooling (already mask-aware via softmax)
            saliency_pool = torch.einsum('bn,bnd->bd', saliency_weights, patch_proj)

            # Concatenate: global + avg + saliency
            pooled = torch.cat([global_proj_feat, avg_pool, saliency_pool], dim=1)

            return pooled, patch_proj, saliency_weights, attention_mask

        def forward(self, x_left, x_right, mask_left=None, mask_right=None, training=True):
            # Extract features with mask awareness
            pooled_left, patches_left, saliency_left, _ = self._extract_features(
                x_left, self.proj_left, self.global_proj_left, mask_left)
            pooled_right, patches_right, saliency_right, _ = self._extract_features(
                x_right, self.proj_right, self.global_proj_right, mask_right)

            # Token dropout during training
            if training and self.token_dropout > 0:
                B, N, D = patches_left.shape
                mask = torch.rand(B, N, 1, device=patches_left.device) > self.token_dropout
                patches_left = patches_left * mask / (1 - self.token_dropout)
                patches_right = patches_right * mask / (1 - self.token_dropout)

            # Per-patch density prediction
            density_left = self.patch_density_left(patches_left)
            density_right = self.patch_density_right(patches_right)

            # Saliency-weighted aggregation (mask-aware)
            patch_pred_left = torch.einsum('bn,bnt->bt', saliency_left, density_left)
            patch_pred_right = torch.einsum('bn,bnt->bt', saliency_right, density_right)

            # Heteroscedastic predictions
            mu_left = self.mean_head_left(pooled_left)
            logvar_left = torch.clamp(self.logvar_head_left(pooled_left), -6, 3)

            mu_right = self.mean_head_right(pooled_right)
            logvar_right = torch.clamp(self.logvar_head_right(pooled_right), -6, 3)

            # Inverse-variance weighting
            w_left = torch.exp(-logvar_left)
            w_right = torch.exp(-logvar_right)

            eps = 1e-6
            mu_fused = (w_left * mu_left + w_right * mu_right) / (w_left + w_right + eps)

            # Combine predictions
            patch_pred = (patch_pred_left + patch_pred_right) / 2
            final_pred = (mu_fused + patch_pred) / 2

            return {
                'pred': final_pred,
                'mu_left': mu_left,
                'mu_right': mu_right,
                'logvar_left': logvar_left,
                'logvar_right': logvar_right,
                'patch_pred_left': patch_pred_left,
                'patch_pred_right': patch_pred_right,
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

    class BiomassDatasetSigLIP2(Dataset):
        """Dataset with proper SigLIP2 preprocessing using official processor."""
        def __init__(self, df, data_dir, processor, is_train=True):
            self.df = df.reset_index(drop=True)
            self.data_dir = Path(data_dir)
            self.processor = processor
            self.target_cols = ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]

            self.transforms = A.Compose([
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
            ]) if is_train else None

        def __len__(self):
            return len(self.df)

        def split_into_two_squares(self, img, overlap=0.2):
            """Split panoramic image into two overlapping squares."""
            H, W = img.shape[:2]
            if W <= H:
                # Portrait: top and bottom crops
                top = img[:W, :, :]
                bot = img[H-W:, :, :]
                return top, bot

            # Landscape: left and right crops with overlap
            side = H
            ov = int(side * overlap)
            left = img[:, :side+ov, :]
            right = img[:, W-(side+ov):, :]
            # Crop to square consistently
            left = left[:, :side, :]
            right = right[:, -side:, :]
            return left, right

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            img = cv2.cvtColor(cv2.imread(str(self.data_dir / row["image_path"])), cv2.COLOR_BGR2RGB)

            if self.transforms:
                img = self.transforms(image=img)["image"]

            left, right = self.split_into_two_squares(img)

            # Use processor for proper NaFlex preprocessing
            # This handles resizing, normalization (mean=std=0.5), and padding
            left_processed = self.processor(images=left, return_tensors="pt")
            right_processed = self.processor(images=right, return_tensors="pt")

            left_tensor = left_processed["pixel_values"].squeeze(0)
            right_tensor = right_processed["pixel_values"].squeeze(0)

            # Get attention masks if available (for NaFlex padding)
            # SigLIP2 NaFlex uses pixel_attention_mask, not attention_mask
            left_mask = left_processed.get("pixel_attention_mask") or left_processed.get("attention_mask")
            right_mask = right_processed.get("pixel_attention_mask") or right_processed.get("attention_mask")

            if left_mask is not None:
                left_mask = left_mask.squeeze(0)
            if right_mask is not None:
                right_mask = right_mask.squeeze(0)

            targets = torch.tensor([row[col] for col in self.target_cols], dtype=torch.float32)

            result = {
                "left": left_tensor,
                "right": right_tensor,
                "targets": targets
            }
            if left_mask is not None:
                result["left_mask"] = left_mask
            if right_mask is not None:
                result["right_mask"] = right_mask

            return result

    def collate_fn(batch):
        """Custom collate to handle optional masks safely."""
        left = torch.stack([b["left"] for b in batch])
        right = torch.stack([b["right"] for b in batch])
        targets = torch.stack([b["targets"] for b in batch])

        result = {"left": left, "right": right, "targets": targets}

        # Check if ANY sample has masks (not just first)
        has_left_mask = any(b.get("left_mask") is not None for b in batch)
        has_right_mask = any(b.get("right_mask") is not None for b in batch)

        if has_left_mask:
            # Stack masks, using ones for samples without masks
            masks = []
            for b in batch:
                if b.get("left_mask") is not None:
                    masks.append(b["left_mask"])
                else:
                    # Create all-ones mask as fallback
                    masks.append(torch.ones_like(batch[0]["left_mask"]) if batch[0].get("left_mask") is not None else None)
            if all(m is not None for m in masks):
                result["left_mask"] = torch.stack(masks)

        if has_right_mask:
            masks = []
            for b in batch:
                if b.get("right_mask") is not None:
                    masks.append(b["right_mask"])
                else:
                    masks.append(torch.ones_like(batch[0]["right_mask"]) if batch[0].get("right_mask") is not None else None)
            if all(m is not None for m in masks):
                result["right_mask"] = torch.stack(masks)

        return result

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

    def train_epoch(model, loader, optimizer, scaler, device, sigma_penalty):
        model.train()
        total_loss = 0

        for batch in tqdm(loader, desc="Training"):
            left = batch["left"].to(device)
            right = batch["right"].to(device)
            targets = batch["targets"].to(device)
            left_mask = batch.get("left_mask", None)
            right_mask = batch.get("right_mask", None)
            if left_mask is not None:
                left_mask = left_mask.to(device)
            if right_mask is not None:
                right_mask = right_mask.to(device)

            optimizer.zero_grad()

            with autocast():
                outputs = model(left, right, left_mask, right_mask, training=True)

                nll_left = gaussian_nll_loss(outputs['mu_left'], outputs['logvar_left'], targets)
                nll_right = gaussian_nll_loss(outputs['mu_right'], outputs['logvar_right'], targets)

                mse_patch_left = F.mse_loss(outputs['patch_pred_left'], targets)
                mse_patch_right = F.mse_loss(outputs['patch_pred_right'], targets)

                mse_fused = F.mse_loss(outputs['pred'], targets)

                sigma_reg = (outputs['logvar_left'].mean() + outputs['logvar_right'].mean()) * sigma_penalty

                loss = nll_left + nll_right + mse_patch_left + mse_patch_right + mse_fused + sigma_reg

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
            left_mask = batch.get("left_mask", None)
            right_mask = batch.get("right_mask", None)
            if left_mask is not None:
                left_mask = left_mask.to(device)
            if right_mask is not None:
                right_mask = right_mask.to(device)

            with autocast():
                outputs = model(
                    batch["left"].to(device),
                    batch["right"].to(device),
                    left_mask, right_mask,
                    training=False
                )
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
            BiomassDatasetSigLIP2(train_fold, data_path, processor, True),
            CONFIG["batch_size"], shuffle=True, num_workers=4, pin_memory=True,
            collate_fn=collate_fn
        )
        val_loader = DataLoader(
            BiomassDatasetSigLIP2(val_fold, data_path, processor, False),
            CONFIG["batch_size"], shuffle=False, num_workers=4, pin_memory=True,
            collate_fn=collate_fn
        )

        model = SigLIP2MaskAwareModel(
            CONFIG["model_name"],
            n_targets=CONFIG["n_targets"],
            hidden_dim=CONFIG["hidden_dim"],
            proj_dim=CONFIG["proj_dim"],
            patch_hidden=CONFIG["patch_hidden"],
            dropout=CONFIG["dropout"],
            token_dropout=CONFIG["token_dropout"],
            unfreeze_layers=CONFIG["unfreeze_layers"],
            saliency_temp=CONFIG["saliency_temp"]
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
            train_loss = train_epoch(model, train_loader, optimizer, scaler, device, CONFIG["sigma_penalty"])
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
            save_path = data_path / f"siglip2_v15fixed_fold{fold}.pth"
            try:
                md5_hash = save_weights_verified(best_state, save_path, vol)
                md5_manifest[f"fold{fold}"] = {
                    "file": f"siglip2_v15fixed_fold{fold}.pth",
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
    manifest_path = data_path / "siglip2_v15fixed_manifest.json"
    manifest_data = {
        "model": "siglip2_v15_fixed",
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
    result = train_siglip2_v15_fixed.remote()
    print(f"\nResults: {result}")
