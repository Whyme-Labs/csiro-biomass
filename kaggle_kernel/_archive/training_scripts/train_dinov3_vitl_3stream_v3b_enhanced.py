"""
DINOv3 ViT-L 3-Stream V3b - FROZEN + Enhanced Head Architecture
================================================================
Based on DINOv3 paper recommendations + sophisticated head:

1. FROZEN backbone (paper: "Fine-tuning is discouraged")
2. Intermediate layer features with LEARNABLE WEIGHTING
3. Spatial self-attention on patch tokens
4. Deeper projection head (4096 → 1024 → 512 → 256)
5. Batch normalization on features

References:
- DINOv3 Paper: https://arxiv.org/abs/2508.10104
- HuggingFace: https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m
"""

import modal
import os

app = modal.App("dinov3-vitl-3stream-v3b-enhanced")
vol = modal.Volume.from_name("biomass-data", create_if_missing=True)
DATA_DIR = "/data"

hf_secret = modal.Secret.from_name("huggingface-secret")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1-mesa-glx", "libglib2.0-0", "git")
    .pip_install(
        "torch==2.5.0", "torchvision",
        extra_options="--index-url https://download.pytorch.org/whl/cu121"
    )
    .pip_install(
        "accelerate", "transformers>=4.56.0", "opencv-python-headless",
        "pandas", "numpy<2", "tqdm", "scikit-learn", "albumentations",
        "safetensors", "huggingface_hub"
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
    timeout=21600,
    volumes={DATA_DIR: vol},
    secrets=[hf_secret]
)
def train_dinov3_vitl_3stream_v3b_enhanced():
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
    from transformers import AutoModel
    import albumentations as A
    import gc
    import json
    import warnings
    import os
    warnings.filterwarnings("ignore")

    # Login to HuggingFace
    from huggingface_hub import login
    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        login(token=hf_token)
        print("Logged in to HuggingFace")

    # CONFIG - V3b: FROZEN backbone + Enhanced head
    CONFIG = {
        "seed": 42,
        "n_folds": 5,
        "epochs": 30,
        "batch_size": 6,  # Slightly smaller due to attention layers
        "head_lr": 1e-3,
        "weight_decay": 1e-4,
        "img_size": 576,
        "patience": 15,
        "n_targets": 3,
        # Enhanced head dimensions
        "hidden_dim": 512,
        "proj_dim": 256,
        "intermediate_dim": 1024,  # New: intermediate projection
        "patch_hidden": 128,
        "dropout": 0.1,
        "token_dropout": 0.3,
        "sigma_penalty": 0.01,
        "model_name": "facebook/dinov3-vitl16-pretrain-lvd1689m",
        "num_register_tokens": 4,
        "patch_size": 16,
        # Intermediate layers
        "intermediate_layers": [5, 11, 17, 23],
        # Spatial attention config
        "num_attn_heads": 4,
        "attn_dropout": 0.1,
    }

    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(DATA_DIR)

    print("=" * 60)
    print("DINOv3 ViT-L 3-STREAM V3b (FROZEN + ENHANCED HEAD)")
    print("=" * 60)
    print("V3b Enhancements:")
    print("  1. FROZEN backbone (paper recommendation)")
    print("  2. Learnable layer weighting for intermediate features")
    print("  3. Spatial self-attention on patch tokens")
    print("  4. Deeper projection: 4096 → 1024 → 512 → 256")
    print(f"  Intermediate layers: {CONFIG['intermediate_layers']}")
    print(f"  Attention heads: {CONFIG['num_attn_heads']}")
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

    class DINOv3EnhancedHead(nn.Module):
        """
        DINOv3 ViT-L 3-stream with FROZEN backbone and enhanced head:
        - Learnable layer weighting
        - Spatial self-attention
        - Deeper projection head
        """
        def __init__(self, model_name, n_targets=3, hidden_dim=512, proj_dim=256,
                     intermediate_dim=1024, patch_hidden=128, dropout=0.1,
                     token_dropout=0.3, num_register_tokens=4,
                     intermediate_layers=[5, 11, 17, 23],
                     num_attn_heads=4, attn_dropout=0.1):
            super().__init__()

            print(f"Loading DINOv3 from {model_name}...")
            self.backbone = AutoModel.from_pretrained(
                model_name,
                torch_dtype=torch.float32,
                output_hidden_states=True,
            )
            self.embed_dim = self.backbone.config.hidden_size
            self.n_targets = n_targets
            self.token_dropout = token_dropout
            self.num_register_tokens = num_register_tokens
            self.tokens_to_skip = 1 + num_register_tokens
            self.intermediate_layers = intermediate_layers
            self.num_layers = len(intermediate_layers)

            print(f"DINOv3 embed_dim: {self.embed_dim}")
            print(f"Intermediate layers: {intermediate_layers}")

            # FREEZE entire backbone
            for param in self.backbone.parameters():
                param.requires_grad = False
            print("Backbone FROZEN")

            # ============================================
            # LEARNABLE LAYER WEIGHTING
            # ============================================
            # Learn importance of each intermediate layer
            self.layer_weights = nn.Parameter(torch.ones(self.num_layers) / self.num_layers)
            print(f"Learnable layer weights initialized: {self.num_layers} layers")

            # ============================================
            # DEEPER PROJECTION HEAD
            # ============================================
            # 1024 (weighted sum) → 1024 → 512 → 256
            self.deep_proj = nn.Sequential(
                nn.LayerNorm(self.embed_dim),
                nn.Linear(self.embed_dim, intermediate_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(intermediate_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, proj_dim),
            )
            print(f"Deep projection: {self.embed_dim} → {intermediate_dim} → {hidden_dim} → {proj_dim}")

            # ============================================
            # SPATIAL SELF-ATTENTION
            # ============================================
            self.spatial_attn = nn.MultiheadAttention(
                embed_dim=proj_dim,
                num_heads=num_attn_heads,
                dropout=attn_dropout,
                batch_first=True
            )
            self.attn_norm = nn.LayerNorm(proj_dim)
            print(f"Spatial attention: {num_attn_heads} heads, dim={proj_dim}")

            # ============================================
            # DENSITY HEAD (per-patch predictions)
            # ============================================
            self.density_head = nn.Sequential(
                nn.Linear(proj_dim, patch_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(patch_hidden, n_targets),
                nn.Softplus()
            )

            # Pooled dim: CLS + avg + saliency = 3 * proj_dim
            pooled_dim = proj_dim * 3

            # ============================================
            # HETEROSCEDASTIC HEADS
            # ============================================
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

            trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
            total = sum(p.numel() for p in self.parameters())
            print(f"Trainable params: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")

        def _extract_features(self, pixel_values):
            """
            Extract features with learnable layer weighting and spatial attention.
            """
            outputs = self.backbone(pixel_values=pixel_values, output_hidden_states=True)
            hidden_states = outputs.hidden_states

            # ============================================
            # LEARNABLE LAYER WEIGHTING
            # ============================================
            # Softmax to get proper weights
            weights = F.softmax(self.layer_weights, dim=0)

            # Weighted sum of intermediate layers
            weighted_features = None
            for i, layer_idx in enumerate(self.intermediate_layers):
                layer_output = hidden_states[layer_idx + 1]  # +1 because [0] is embeddings
                if weighted_features is None:
                    weighted_features = weights[i] * layer_output
                else:
                    weighted_features = weighted_features + weights[i] * layer_output

            # Extract CLS and patches
            cls_token = weighted_features[:, 0]
            patch_tokens = weighted_features[:, self.tokens_to_skip:]

            # ============================================
            # DEEP PROJECTION
            # ============================================
            patch_proj = self.deep_proj(patch_tokens)
            cls_proj = self.deep_proj(cls_token)

            # ============================================
            # SPATIAL SELF-ATTENTION
            # ============================================
            # Patches attend to each other
            attended_patches, _ = self.spatial_attn(patch_proj, patch_proj, patch_proj)
            # Residual connection + norm
            patch_proj = self.attn_norm(patch_proj + attended_patches)

            # ============================================
            # SALIENCY-BASED POOLING
            # ============================================
            patch_norms = patch_proj.norm(dim=-1)
            patch_norms = patch_norms.clamp_min(1e-9)
            saliency_weights = patch_norms / patch_norms.sum(dim=-1, keepdim=True)

            # Pooling
            avg_pool = patch_proj.mean(dim=1)
            saliency_pool = torch.einsum('bn,bnd->bd', saliency_weights, patch_proj)

            # Concatenate: CLS + avg + saliency
            pooled = torch.cat([cls_proj, avg_pool, saliency_pool], dim=1)

            return pooled, patch_proj, saliency_weights

        def forward(self, left_img, center_img, right_img, training=True):
            """Forward pass for left, center, and right crops."""
            # Extract features for all three crops
            pooled_left, patches_left, saliency_left = self._extract_features(left_img)
            pooled_center, patches_center, saliency_center = self._extract_features(center_img)
            pooled_right, patches_right, saliency_right = self._extract_features(right_img)

            # Per-patch density predictions
            density_left = self.density_head(patches_left)
            density_center = self.density_head(patches_center)
            density_right = self.density_head(patches_right)

            # Token dropout during training
            if training and self.token_dropout > 0:
                B, N, T = density_left.shape

                mask_left = (torch.rand(B, N, 1, device=density_left.device) > self.token_dropout).float()
                mask_center = (torch.rand(B, N, 1, device=density_center.device) > self.token_dropout).float()
                mask_right = (torch.rand(B, N, 1, device=density_right.device) > self.token_dropout).float()

                density_left = density_left * mask_left
                density_center = density_center * mask_center
                density_right = density_right * mask_right

                sal_left = saliency_left * mask_left.squeeze(-1)
                sal_left = sal_left / (sal_left.sum(dim=1, keepdim=True) + 1e-6)

                sal_center = saliency_center * mask_center.squeeze(-1)
                sal_center = sal_center / (sal_center.sum(dim=1, keepdim=True) + 1e-6)

                sal_right = saliency_right * mask_right.squeeze(-1)
                sal_right = sal_right / (sal_right.sum(dim=1, keepdim=True) + 1e-6)
            else:
                sal_left = saliency_left
                sal_center = saliency_center
                sal_right = saliency_right

            # Patch predictions
            patch_pred_left = torch.einsum('bn,bnt->bt', sal_left, density_left)
            patch_pred_center = torch.einsum('bn,bnt->bt', sal_center, density_center)
            patch_pred_right = torch.einsum('bn,bnt->bt', sal_right, density_right)

            # Heteroscedastic predictions
            mu_left = self.mean_head(pooled_left)
            mu_center = self.mean_head(pooled_center)
            mu_right = self.mean_head(pooled_right)

            logvar_left = torch.clamp(self.logvar_head(pooled_left), -6, 3)
            logvar_center = torch.clamp(self.logvar_head(pooled_center), -6, 3)
            logvar_right = torch.clamp(self.logvar_head(pooled_right), -6, 3)

            # Variance-weighted fusion
            w_left = torch.exp(-logvar_left)
            w_center = torch.exp(-logvar_center)
            w_right = torch.exp(-logvar_right)
            w_sum = w_left + w_center + w_right + 1e-6

            mu_fused = (w_left * mu_left + w_center * mu_center + w_right * mu_right) / w_sum
            patch_pred_fused = (w_left * patch_pred_left + w_center * patch_pred_center + w_right * patch_pred_right) / w_sum

            final_pred = (mu_fused + patch_pred_fused) / 2

            return {
                'pred': final_pred,
                'mu_fused': mu_fused,
                'patch_pred_fused': patch_pred_fused,
                'mu_left': mu_left,
                'mu_center': mu_center,
                'mu_right': mu_right,
                'logvar_left': logvar_left,
                'logvar_center': logvar_center,
                'logvar_right': logvar_right,
                'patch_pred_left': patch_pred_left,
                'patch_pred_center': patch_pred_center,
                'patch_pred_right': patch_pred_right,
                'layer_weights': F.softmax(self.layer_weights, dim=0),  # For logging
            }

    class BiomassDataset3Stream(Dataset):
        """Dataset for 3-stream approach."""
        def __init__(self, df, data_dir, img_size=576, is_train=True):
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

            if self.do_hflip and np.random.random() < 0.5:
                left_crop, center_crop, right_crop = (
                    right_crop[:, ::-1, :].copy(),
                    center_crop[:, ::-1, :].copy(),
                    left_crop[:, ::-1, :].copy()
                )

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
        layer_weights_sum = None

        for batch in tqdm(loader, desc="Training"):
            left = batch["left"].to(device)
            center = batch["center"].to(device)
            right = batch["right"].to(device)
            targets = batch["targets"].to(device)

            optimizer.zero_grad()

            with autocast():
                outputs = model(left, center, right, training=True)

                nll_left = gaussian_nll_loss(outputs['mu_left'], outputs['logvar_left'], targets)
                nll_center = gaussian_nll_loss(outputs['mu_center'], outputs['logvar_center'], targets)
                nll_right = gaussian_nll_loss(outputs['mu_right'], outputs['logvar_right'], targets)

                mse_patch_left = F.mse_loss(outputs['patch_pred_left'], targets)
                mse_patch_center = F.mse_loss(outputs['patch_pred_center'], targets)
                mse_patch_right = F.mse_loss(outputs['patch_pred_right'], targets)

                mse_fused = F.mse_loss(outputs['pred'], targets)

                sigma_reg = (outputs['logvar_left'].mean() + outputs['logvar_center'].mean() + outputs['logvar_right'].mean()) / 3 * sigma_penalty

                loss = (nll_left + nll_center + nll_right) / 3 + (mse_patch_left + mse_patch_center + mse_patch_right) / 3 + mse_fused + sigma_reg

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()

            # Track layer weights
            if layer_weights_sum is None:
                layer_weights_sum = outputs['layer_weights'].detach().cpu()
            else:
                layer_weights_sum = layer_weights_sum + outputs['layer_weights'].detach().cpu()

        # Print learned layer weights
        avg_weights = layer_weights_sum / len(loader)
        print(f"  Layer weights: {avg_weights.numpy().round(3)}")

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
                outputs = model(left, center, right, training=False)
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
            BiomassDataset3Stream(train_fold, data_path, CONFIG["img_size"], True),
            CONFIG["batch_size"], shuffle=True, num_workers=4, pin_memory=True,
            collate_fn=collate_fn
        )
        val_loader = DataLoader(
            BiomassDataset3Stream(val_fold, data_path, CONFIG["img_size"], False),
            CONFIG["batch_size"], shuffle=False, num_workers=4, pin_memory=True,
            collate_fn=collate_fn
        )

        model = DINOv3EnhancedHead(
            CONFIG["model_name"],
            n_targets=CONFIG["n_targets"],
            hidden_dim=CONFIG["hidden_dim"],
            proj_dim=CONFIG["proj_dim"],
            intermediate_dim=CONFIG["intermediate_dim"],
            patch_hidden=CONFIG["patch_hidden"],
            dropout=CONFIG["dropout"],
            token_dropout=CONFIG["token_dropout"],
            num_register_tokens=CONFIG["num_register_tokens"],
            intermediate_layers=CONFIG["intermediate_layers"],
            num_attn_heads=CONFIG["num_attn_heads"],
            attn_dropout=CONFIG["attn_dropout"],
        ).to(device)

        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=CONFIG["head_lr"],
            weight_decay=CONFIG["weight_decay"]
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, CONFIG["epochs"], eta_min=1e-6)
        scaler = GradScaler()

        best_r2, best_state, patience_counter = -float("inf"), None, 0

        for epoch in range(CONFIG["epochs"]):
            print(f"\nEpoch {epoch+1}/{CONFIG['epochs']}")
            train_loss = train_epoch(model, train_loader, optimizer, scaler, device,
                                     CONFIG["sigma_penalty"])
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
            save_path = data_path / f"dinov3_vitl_3stream_v3b_enhanced_fold{fold}.pth"
            try:
                md5_hash = save_weights_verified(best_state, save_path, vol)
                md5_manifest[f"fold{fold}"] = {
                    "file": f"dinov3_vitl_3stream_v3b_enhanced_fold{fold}.pth",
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
    manifest_path = data_path / "dinov3_vitl_3stream_v3b_enhanced_manifest.json"
    manifest_data = {
        "model": "dinov3_vitl_3stream_v3b_enhanced",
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
    result = train_dinov3_vitl_3stream_v3b_enhanced.remote()
    print(f"\nResults: {result}")
