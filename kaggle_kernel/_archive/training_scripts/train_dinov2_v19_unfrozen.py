"""
DINOv2 V19 - Saliency Cross-Attention Refinement (Full Training)
=================================================================
Based on successful litmus test (0.7668 R² with frozen backbone).
Now training with unfrozen last 4 layers for full performance.

Key insight: Instead of cross-attending features (changes representation space),
we cross-attend to refine saliency weights based on neighbor views.

Implementation:
1. Compute patch tokens T_i for each view (left, center, right)
2. Compute initial norm-saliency s_i
3. Cross-attend to get "neighbor support score" c_i
4. Update saliency: s_i' = normalize(s_i * (1 + α * c_i))
5. Use refined saliency for pooling

Safety features:
- Doesn't change representation space
- Only adjusts where to look
- Tiny parameter count (two 64-dim linear layers)
- α initialized near 0, constrained via sigmoid
"""

import modal
import os
import hashlib

app = modal.App("dinov2-v19-unfrozen")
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
        temp_path.unlink()
        raise

    if save_path.exists():
        save_path.unlink()
    shutil.move(str(temp_path), str(save_path))
    vol.commit()
    print(f"    Volume committed")

    md5_after = compute_md5(save_path)
    if md5_after != md5_hash:
        raise ValueError(f"MD5 changed after commit!")

    return md5_hash


@app.function(
    image=image,
    gpu="A100",
    timeout=18000,  # 5 hours for 5 folds
    volumes={DATA_DIR: vol}
)
def train_v19_unfrozen():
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
        "n_folds": 5,  # FULL TRAINING: 5 folds
        "epochs": 15,
        "batch_size": 4,
        "backbone_lr": 1e-5,  # UNFROZEN: finetune last 4 layers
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
        "unfreeze_layers": 4,  # Unfreeze last 4 layers
        "sigma_penalty": 0.01,
        "model_name": "vit_large_patch14_dinov2.lvd142m",
        # V19: Saliency cross-attention
        "crossattn_dim": 64,  # Tiny dimension
        "crossattn_heads": 1,  # Single head
        "alpha_init": 0.0,    # Start near zero
        "alpha_max": 0.3,     # Maximum influence
    }

    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(DATA_DIR)

    print("=" * 60)
    print("DINOv2 V19 - SALIENCY CROSS-ATTENTION (FULL TRAINING)")
    print("=" * 60)
    print("Key idea: Cross-attend to refine WHERE TO LOOK, not WHAT TO SEE")
    print("  - Based on litmus test: 0.7668 R² with frozen backbone")
    print("  - Now unfreezing last 4 layers for full performance")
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

    class SaliencyCrossAttention(nn.Module):
        """
        Cross-attention that refines saliency weights, NOT features.
        """
        def __init__(self, embed_dim, crossattn_dim=64, n_heads=1, alpha_init=0.0, alpha_max=0.3):
            super().__init__()
            self.crossattn_dim = crossattn_dim
            self.n_heads = n_heads
            self.head_dim = crossattn_dim // n_heads
            self.scale = self.head_dim ** -0.5
            self.alpha_max = alpha_max

            # Tiny projections (embed_dim -> crossattn_dim)
            self.q_proj = nn.Linear(embed_dim, crossattn_dim, bias=False)
            self.k_proj = nn.Linear(embed_dim, crossattn_dim, bias=False)

            # Learnable α, initialized near 0, constrained via sigmoid
            if alpha_init > 0:
                alpha_raw_init = torch.tensor(alpha_init / alpha_max).logit()
            else:
                alpha_raw_init = torch.tensor(-3.0)  # sigmoid(-3) ≈ 0.05
            self.alpha_raw = nn.Parameter(alpha_raw_init)

        @property
        def alpha(self):
            """Constrained α in [0, alpha_max]"""
            return self.alpha_max * torch.sigmoid(self.alpha_raw)

        def forward(self, query_patches, key_patches):
            B, N, D = query_patches.shape

            # Project to tiny dimension
            Q = self.q_proj(query_patches)  # (B, N, crossattn_dim)
            K = self.k_proj(key_patches)    # (B, N, crossattn_dim)

            # Reshape for attention
            Q = Q.view(B, N, self.n_heads, self.head_dim).transpose(1, 2)
            K = K.view(B, N, self.n_heads, self.head_dim).transpose(1, 2)

            # Attention scores
            attn = torch.matmul(Q, K.transpose(-2, -1)) * self.scale
            attn = F.softmax(attn, dim=-1)

            # Support score = mean attention across key patches
            support = attn.mean(dim=-1)  # (B, h, N)
            support = support.mean(dim=1)  # (B, N)

            return support

    class DINOv2V19(nn.Module):
        """
        DINOv2 V19: 3-stream with saliency cross-attention refinement.
        """
        def __init__(self, model_name, n_targets=3, hidden_dim=512, proj_dim=256,
                     patch_hidden=128, dropout=0.1, token_dropout=0.3,
                     unfreeze_layers=4, crossattn_dim=64, crossattn_heads=1,
                     alpha_init=0.0, alpha_max=0.3):
            super().__init__()

            print(f"Loading DINOv2 from timm: {model_name}...")
            self.backbone = timm.create_model(model_name, pretrained=True, num_classes=0)
            self.embed_dim = self.backbone.embed_dim
            self.n_targets = n_targets
            self.token_dropout = token_dropout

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

            # SHARED projection layer
            self.proj_layer = nn.Sequential(
                nn.LayerNorm(self.embed_dim),
                nn.Linear(self.embed_dim, proj_dim)
            )

            # SHARED density head
            self.density_head = nn.Sequential(
                nn.Linear(proj_dim, patch_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(patch_hidden, n_targets),
                nn.Softplus()
            )

            # Pooled dim: CLS + avg + saliency = 3 * proj_dim
            pooled_dim = proj_dim * 3

            # SHARED heteroscedastic heads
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

            # V19: Saliency Cross-Attention
            self.crossattn_left_center = SaliencyCrossAttention(
                self.embed_dim, crossattn_dim, crossattn_heads, alpha_init, alpha_max
            )
            self.crossattn_center_left = SaliencyCrossAttention(
                self.embed_dim, crossattn_dim, crossattn_heads, alpha_init, alpha_max
            )
            self.crossattn_center_right = SaliencyCrossAttention(
                self.embed_dim, crossattn_dim, crossattn_heads, alpha_init, alpha_max
            )
            self.crossattn_right_center = SaliencyCrossAttention(
                self.embed_dim, crossattn_dim, crossattn_heads, alpha_init, alpha_max
            )

            crossattn_params = sum(p.numel() for n, p in self.named_parameters()
                                   if 'crossattn' in n)
            print(f"Cross-attention params: {crossattn_params:,}")

        def _extract_features(self, x):
            """Extract features WITHOUT saliency."""
            features = self.backbone.forward_features(x)

            if hasattr(self.backbone, 'num_prefix_tokens'):
                cls_token = features[:, 0]
                patch_tokens = features[:, self.backbone.num_prefix_tokens:]
            else:
                cls_token = features[:, 0]
                patch_tokens = features[:, 1:]

            patch_proj = self.proj_layer(patch_tokens)
            cls_proj = self.proj_layer(cls_token)

            return cls_proj, patch_tokens, patch_proj

        def _compute_saliency(self, patch_tokens):
            """Compute norm-based saliency."""
            patch_norms = patch_tokens.norm(dim=-1)
            patch_norms = patch_norms.clamp_min(1e-9)
            saliency = patch_norms / patch_norms.sum(dim=-1, keepdim=True)
            return saliency

        def _refine_saliency(self, saliency, support, alpha):
            """Refine saliency with neighbor support."""
            refined = saliency * (1 + alpha * support)
            refined = refined / (refined.sum(dim=-1, keepdim=True) + 1e-9)
            return refined

        def forward(self, left_img, center_img, right_img, training=True):
            """Forward with saliency cross-attention refinement."""
            # Extract features
            cls_left, patches_left, proj_left = self._extract_features(left_img)
            cls_center, patches_center, proj_center = self._extract_features(center_img)
            cls_right, patches_right, proj_right = self._extract_features(right_img)

            # Compute initial norm-saliency
            sal_left = self._compute_saliency(patches_left)
            sal_center = self._compute_saliency(patches_center)
            sal_right = self._compute_saliency(patches_right)

            # V19: Cross-attention saliency refinement
            support_left_from_center = self.crossattn_left_center(patches_left, patches_center)
            support_center_from_left = self.crossattn_center_left(patches_center, patches_left)
            support_center_from_right = self.crossattn_center_right(patches_center, patches_right)
            support_right_from_center = self.crossattn_right_center(patches_right, patches_center)

            alpha_lc = self.crossattn_left_center.alpha
            alpha_cl = self.crossattn_center_left.alpha
            alpha_cr = self.crossattn_center_right.alpha
            alpha_rc = self.crossattn_right_center.alpha

            sal_left = self._refine_saliency(sal_left, support_left_from_center, alpha_lc)
            support_center = (support_center_from_left + support_center_from_right) / 2
            sal_center = self._refine_saliency(sal_center, support_center, (alpha_cl + alpha_cr) / 2)
            sal_right = self._refine_saliency(sal_right, support_right_from_center, alpha_rc)

            # Density predictions
            density_left = self.density_head(proj_left)
            density_center = self.density_head(proj_center)
            density_right = self.density_head(proj_right)

            # Token dropout during training
            if training and self.token_dropout > 0:
                B, N, T = density_left.shape
                mask_left = (torch.rand(B, N, 1, device=density_left.device) > self.token_dropout).float()
                mask_center = (torch.rand(B, N, 1, device=density_center.device) > self.token_dropout).float()
                mask_right = (torch.rand(B, N, 1, device=density_right.device) > self.token_dropout).float()

                density_left = density_left * mask_left
                density_center = density_center * mask_center
                density_right = density_right * mask_right

                sal_left = sal_left * mask_left.squeeze(-1)
                sal_left = sal_left / (sal_left.sum(dim=1, keepdim=True) + 1e-6)
                sal_center = sal_center * mask_center.squeeze(-1)
                sal_center = sal_center / (sal_center.sum(dim=1, keepdim=True) + 1e-6)
                sal_right = sal_right * mask_right.squeeze(-1)
                sal_right = sal_right / (sal_right.sum(dim=1, keepdim=True) + 1e-6)

            # Pooling
            avg_left = proj_left.mean(dim=1)
            avg_center = proj_center.mean(dim=1)
            avg_right = proj_right.mean(dim=1)

            sal_pool_left = torch.einsum('bn,bnd->bd', sal_left, proj_left)
            sal_pool_center = torch.einsum('bn,bnd->bd', sal_center, proj_center)
            sal_pool_right = torch.einsum('bn,bnd->bd', sal_right, proj_right)

            pooled_left = torch.cat([cls_left, avg_left, sal_pool_left], dim=1)
            pooled_center = torch.cat([cls_center, avg_center, sal_pool_center], dim=1)
            pooled_right = torch.cat([cls_right, avg_right, sal_pool_right], dim=1)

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
                'mu_left': mu_left, 'mu_center': mu_center, 'mu_right': mu_right,
                'logvar_left': logvar_left, 'logvar_center': logvar_center, 'logvar_right': logvar_right,
                'patch_pred_left': patch_pred_left, 'patch_pred_center': patch_pred_center, 'patch_pred_right': patch_pred_right,
                'alpha_values': {'lc': alpha_lc.item(), 'cl': alpha_cl.item(), 'cr': alpha_cr.item(), 'rc': alpha_rc.item()}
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

    class BiomassDataset3Stream(Dataset):
        def __init__(self, df, data_dir, img_size=518, is_train=True):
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
                left_crop = center_crop = right_crop = img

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
                return torch.from_numpy(crop).permute(2, 0, 1).float()

            return {
                "left": process_crop(left_crop),
                "center": process_crop(center_crop),
                "right": process_crop(right_crop),
                "targets": torch.tensor([row[col] for col in self.target_cols], dtype=torch.float32)
            }

    def collate_fn(batch):
        return {
            "left": torch.stack([b["left"] for b in batch]),
            "center": torch.stack([b["center"] for b in batch]),
            "right": torch.stack([b["right"] for b in batch]),
            "targets": torch.stack([b["targets"] for b in batch]),
        }

    def gaussian_nll_loss(mu, logvar, target, reduction='mean'):
        var = torch.exp(logvar)
        loss = 0.5 * (logvar + (target - mu) ** 2 / (var + 1e-6))
        return loss.mean() if reduction == 'mean' else loss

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
        model.train()
        total_loss = 0
        alpha_sum = {"lc": 0, "cl": 0, "cr": 0, "rc": 0}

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

                sigma_reg = (outputs['logvar_left'].mean() + outputs['logvar_center'].mean() +
                            outputs['logvar_right'].mean()) / 3 * config["sigma_penalty"]

                loss = ((nll_left + nll_center + nll_right) / 3 +
                        (mse_patch_left + mse_patch_center + mse_patch_right) / 3 +
                        mse_fused + sigma_reg)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            for k, v in outputs['alpha_values'].items():
                alpha_sum[k] += v

        n = len(loader)
        alpha_avg = {k: v / n for k, v in alpha_sum.items()}
        return total_loss / n, alpha_avg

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

    # FULL TRAINING: 5 folds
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
            BiomassDataset3Stream(train_fold, data_path, CONFIG["img_size"], True),
            CONFIG["batch_size"], shuffle=True, num_workers=4, pin_memory=True,
            collate_fn=collate_fn
        )
        val_loader = DataLoader(
            BiomassDataset3Stream(val_fold, data_path, CONFIG["img_size"], False),
            CONFIG["batch_size"], shuffle=False, num_workers=4, pin_memory=True,
            collate_fn=collate_fn
        )

        model = DINOv2V19(
            CONFIG["model_name"],
            n_targets=CONFIG["n_targets"],
            hidden_dim=CONFIG["hidden_dim"],
            proj_dim=CONFIG["proj_dim"],
            patch_hidden=CONFIG["patch_hidden"],
            dropout=CONFIG["dropout"],
            token_dropout=CONFIG["token_dropout"],
            unfreeze_layers=CONFIG["unfreeze_layers"],
            crossattn_dim=CONFIG["crossattn_dim"],
            crossattn_heads=CONFIG["crossattn_heads"],
            alpha_init=CONFIG["alpha_init"],
            alpha_max=CONFIG["alpha_max"],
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
            train_loss, alpha_values = train_epoch(model, train_loader, optimizer, scaler, device, CONFIG)
            val_r2, val_details = validate(model, val_loader, device)
            scheduler.step()

            print(f"Train Loss: {train_loss:.4f}, Val R²: {val_r2:.4f}")
            print(f"  Alpha values: {alpha_values}")
            print(f"  Val details: {val_details}")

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

        fold_results.append(best_r2)
        print(f"\nFold {fold} best R²: {best_r2:.4f}")

        # Save weights
        save_path = data_path / f"dinov2_v19_fold{fold}.pth"
        md5_hash = save_weights_verified(best_state, save_path, vol)
        md5_manifest[f"fold{fold}"] = {"file": f"dinov2_v19_fold{fold}.pth", "md5": md5_hash, "r2": best_r2}

        del model, optimizer, scheduler, best_state
        gc.collect()
        torch.cuda.empty_cache()

    # Save manifest
    manifest = {
        "model": "dinov2_v19_saliency_crossattn",
        "config": CONFIG,
        "fold_results": fold_results,
        "mean_r2": float(np.mean(fold_results)),
        "files": md5_manifest
    }
    with open(data_path / "dinov2_v19_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    vol.commit()

    print("\n" + "=" * 60)
    print("V19 FULL TRAINING COMPLETE")
    print("=" * 60)
    for i, r2 in enumerate(fold_results):
        print(f"Fold {i} R²: {r2:.4f}")
    print(f"Mean R²: {np.mean(fold_results):.4f}")
    print(f"Std R²:  {np.std(fold_results):.4f}")

    return manifest


@app.local_entrypoint()
def main():
    result = train_v19_unfrozen.remote()
    print(f"\nFinal Result: {result}")
