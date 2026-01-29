"""
DINOv3 V5 + NDVI as Privileged Information
==========================================
Combines the V5 architecture (register tokens, patch gating, query tokens,
cross-attention, uncertainty-weighted fusion) with NDVI as auxiliary task.

Key idea: NDVI is available in training but NOT in test.
Use it as an auxiliary task to force backbone to learn vegetation features.
"""

import modal
import os

app = modal.App("dinov3-v5-ndvi")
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
def train_dinov3_v5_ndvi():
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

    # CONFIG - Match V5 exactly + add NDVI
    CONFIG = {
        "seed": 42,
        "n_folds": 5,
        "epochs": 25,  # Same as V5
        "batch_size": 6,  # Same as V5
        "backbone_lr": 5e-6,  # Same as V5
        "head_lr": 1e-3,  # Same as V5
        "weight_decay": 1e-4,  # Same as V5
        "img_size": 576,  # Same as V5
        "patience": 10,
        "n_biomass_targets": 3,
        "n_ndvi_targets": 1,  # Auxiliary task
        "hidden_dim": 512,
        "proj_dim": 256,
        "dropout": 0.1,
        "model_name": "facebook/dinov3-vitl16-pretrain-lvd1689m",
        "num_register_tokens": 4,  # Same as V5
        "num_query_tokens": 4,  # Same as V5
        "num_attn_heads": 4,  # Same as V5
        "attn_dropout": 0.1,  # Same as V5
        "gate_temp": 1.0,  # Same as V5
        "ndvi_weight": 0.5,  # Weight for NDVI auxiliary loss
    }

    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(DATA_DIR)

    print("=" * 60)
    print("DINOv3 V5 + NDVI as Privileged Information")
    print("=" * 60)
    print("Strategy: Use V5 architecture + NDVI auxiliary task")
    print(f"Device: {device}")
    print(f"Config: {json.dumps(CONFIG, indent=2)}")

    # ========================================================================
    # Model - V5 Architecture + NDVI Head
    # ========================================================================
    class DINOv3V5WithNDVI(nn.Module):
        """
        DINOv3 V5 architecture with NDVI auxiliary head.
        - Register tokens extraction
        - Patch gating with temperature
        - Query tokens with cross-attention
        - Uncertainty-weighted view fusion
        - NDVI head for auxiliary task (privileged info)
        """
        def __init__(self, model_name, n_biomass=3, n_ndvi=1, hidden_dim=512, proj_dim=256,
                     dropout=0.1, num_register_tokens=4, num_query_tokens=4,
                     num_attn_heads=4, attn_dropout=0.1, gate_temp=1.0):
            super().__init__()

            print(f"Loading DINOv3 from {model_name}...")
            self.backbone = AutoModel.from_pretrained(
                model_name,
                torch_dtype=torch.float32,
                output_hidden_states=True,
            )
            self.embed_dim = self.backbone.config.hidden_size
            self.n_biomass = n_biomass
            self.n_ndvi = n_ndvi
            self.num_register_tokens = num_register_tokens
            self.gate_temp = gate_temp

            print(f"DINOv3 embed_dim: {self.embed_dim}")

            # Feature projection
            self.proj = nn.Sequential(
                nn.LayerNorm(self.embed_dim),
                nn.Linear(self.embed_dim, proj_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )

            # Patch gating
            self.patch_gate = nn.Sequential(
                nn.Linear(proj_dim, proj_dim // 4),
                nn.GELU(),
                nn.Linear(proj_dim // 4, 1),
            )

            # Query tokens + cross-attention
            self.query_tokens = nn.Parameter(torch.randn(1, num_query_tokens, proj_dim) * 0.02)
            self.cross_attn = nn.MultiheadAttention(
                embed_dim=proj_dim,
                num_heads=num_attn_heads,
                dropout=attn_dropout,
                batch_first=True
            )
            self.cross_attn_norm = nn.LayerNorm(proj_dim)

            # Pooled dim: [cls, reg_mean, patch_attn, query_mean]
            pooled_dim = proj_dim * 4

            # BIOMASS HEAD (main task) - mean and logvar for uncertainty
            self.biomass_mean_head = nn.Sequential(
                nn.Linear(pooled_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_biomass)
            )
            self.biomass_logvar_head = nn.Sequential(
                nn.Linear(pooled_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_biomass)
            )

            # NDVI HEAD (auxiliary task - privileged info)
            self.ndvi_head = nn.Sequential(
                nn.Linear(pooled_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, n_ndvi)
            )

            trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
            total = sum(p.numel() for p in self.parameters())
            print(f"Trainable params: {trainable:,} / {total:,}")

        def get_param_groups(self, backbone_lr, head_lr):
            backbone_params = list(self.backbone.parameters())
            head_params = [p for n, p in self.named_parameters() if not n.startswith("backbone")]
            return [
                {"params": backbone_params, "lr": backbone_lr},
                {"params": head_params, "lr": head_lr}
            ]

        def _extract_features(self, pixel_values):
            """Extract features with register tokens, patch gating, and cross-attention."""
            outputs = self.backbone(pixel_values=pixel_values, output_hidden_states=True)
            hidden = outputs.last_hidden_state
            B = hidden.shape[0]
            R = self.num_register_tokens

            # Split tokens
            cls_token = hidden[:, 0]
            reg_tokens = hidden[:, 1:1+R]
            patch_tokens = hidden[:, 1+R:]

            # Project all
            cls_proj = self.proj(cls_token)
            reg_proj = self.proj(reg_tokens)
            patch_proj = self.proj(patch_tokens)

            # Register mean
            reg_mean = reg_proj.mean(dim=1)

            # Patch gating with temperature
            gate_logits = self.patch_gate(patch_proj)
            gate_weights = F.softmax(gate_logits / self.gate_temp, dim=1)
            patch_attn = (gate_weights * patch_proj).sum(dim=1)

            # Cross-attention with query tokens
            kv_tokens = torch.cat([reg_proj, patch_proj], dim=1)
            queries = self.query_tokens.expand(B, -1, -1)
            attn_out, _ = self.cross_attn(queries, kv_tokens, kv_tokens)
            attn_out = self.cross_attn_norm(queries + attn_out)
            query_mean = attn_out.mean(dim=1)

            # Concatenate all pooled features
            pooled = torch.cat([cls_proj, reg_mean, patch_attn, query_mean], dim=1)
            return pooled

        def forward(self, left_img, center_img, right_img, training=True):
            """Forward pass with 3 views and uncertainty-weighted fusion."""
            # Extract features for each view
            pooled_left = self._extract_features(left_img)
            pooled_center = self._extract_features(center_img)
            pooled_right = self._extract_features(right_img)

            # Biomass predictions per view
            mu_left = self.biomass_mean_head(pooled_left)
            mu_center = self.biomass_mean_head(pooled_center)
            mu_right = self.biomass_mean_head(pooled_right)

            logvar_left = torch.clamp(self.biomass_logvar_head(pooled_left), -6, 3)
            logvar_center = torch.clamp(self.biomass_logvar_head(pooled_center), -6, 3)
            logvar_right = torch.clamp(self.biomass_logvar_head(pooled_right), -6, 3)

            # Uncertainty-weighted fusion
            w_left = torch.exp(-logvar_left)
            w_center = torch.exp(-logvar_center)
            w_right = torch.exp(-logvar_right)
            w_sum = w_left + w_center + w_right + 1e-6

            mu_fused = (w_left * mu_left + w_center * mu_center + w_right * mu_right) / w_sum

            # NDVI prediction (from center view - best quality)
            ndvi_pred = self.ndvi_head(pooled_center)

            return {
                'pred': mu_fused,
                'ndvi_pred': ndvi_pred,
                'mu_left': mu_left,
                'mu_center': mu_center,
                'mu_right': mu_right,
                'logvar_left': logvar_left,
                'logvar_center': logvar_center,
                'logvar_right': logvar_right,
            }

    # ========================================================================
    # Dataset with NDVI
    # ========================================================================
    class BiomassNDVIDataset3Stream(Dataset):
        def __init__(self, df, data_dir, img_size=576, is_train=True):
            self.df = df.reset_index(drop=True)
            self.data_dir = Path(data_dir)
            self.img_size = img_size
            self.target_cols = ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]

            self.mean = np.array([0.485, 0.456, 0.406])
            self.std = np.array([0.229, 0.224, 0.225])

            # Same augmentations as V5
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

            # Same HFlip as V5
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

            # Biomass targets
            targets = torch.tensor([row[col] for col in self.target_cols], dtype=torch.float32)

            # NDVI (privileged information)
            ndvi = torch.tensor([row["Pre_GSHH_NDVI"]], dtype=torch.float32)

            return {
                "left": left_tensor,
                "center": center_tensor,
                "right": right_tensor,
                "targets": targets,
                "ndvi": ndvi,
            }

    def collate_fn(batch):
        left = torch.stack([b["left"] for b in batch])
        center = torch.stack([b["center"] for b in batch])
        right = torch.stack([b["right"] for b in batch])
        targets = torch.stack([b["targets"] for b in batch])
        ndvi = torch.stack([b["ndvi"] for b in batch])
        return {"left": left, "center": center, "right": right, "targets": targets, "ndvi": ndvi}

    # ========================================================================
    # Loss Functions
    # ========================================================================
    def gaussian_nll_loss(mu, logvar, target, reduction='mean'):
        """Same as V5."""
        var = torch.exp(logvar)
        loss = 0.5 * (logvar + (target - mu) ** 2 / (var + 1e-6))
        if reduction == 'mean':
            return loss.mean()
        return loss

    def compute_loss(outputs, targets, ndvi_targets, ndvi_weight=0.5, sigma_penalty=0.01):
        """
        Combined loss: Gaussian NLL (biomass) + MSE (NDVI auxiliary).
        Same as V5 for biomass + additional NDVI loss.
        """
        # Biomass loss (same as V5)
        nll_left = gaussian_nll_loss(outputs['mu_left'], outputs['logvar_left'], targets)
        nll_center = gaussian_nll_loss(outputs['mu_center'], outputs['logvar_center'], targets)
        nll_right = gaussian_nll_loss(outputs['mu_right'], outputs['logvar_right'], targets)
        mse_fused = F.mse_loss(outputs['pred'], targets)

        sigma_reg = (outputs['logvar_left'].mean() + outputs['logvar_center'].mean() +
                    outputs['logvar_right'].mean()) / 3 * sigma_penalty

        biomass_loss = (nll_left + nll_center + nll_right) / 3 + mse_fused + sigma_reg

        # NDVI auxiliary loss
        ndvi_loss = F.mse_loss(outputs['ndvi_pred'], ndvi_targets)

        # Combined loss
        total_loss = biomass_loss + ndvi_weight * ndvi_loss

        return total_loss, biomass_loss, ndvi_loss

    # ========================================================================
    # Training Functions
    # ========================================================================
    def train_epoch(model, loader, optimizer, scaler, device, ndvi_weight):
        model.train()
        total_loss = 0
        total_biomass_loss = 0
        total_ndvi_loss = 0

        for batch in tqdm(loader, desc="Training"):
            left = batch["left"].to(device)
            center = batch["center"].to(device)
            right = batch["right"].to(device)
            targets = batch["targets"].to(device)
            ndvi = batch["ndvi"].to(device)

            optimizer.zero_grad()

            with autocast():
                outputs = model(left, center, right, training=True)
                loss, bio_loss, ndvi_loss = compute_loss(
                    outputs, targets, ndvi, ndvi_weight=ndvi_weight
                )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            total_biomass_loss += bio_loss.item()
            total_ndvi_loss += ndvi_loss.item()

        n = len(loader)
        return total_loss / n, total_biomass_loss / n, total_ndvi_loss / n

    @torch.no_grad()
    def validate(model, loader, device):
        """Validate on BIOMASS only (ignore NDVI at inference)."""
        model.eval()
        all_preds = []
        all_targets = []

        for batch in tqdm(loader, desc="Validating"):
            left = batch["left"].to(device)
            center = batch["center"].to(device)
            right = batch["right"].to(device)
            targets = batch["targets"]

            with autocast():
                outputs = model(left, center, right, training=False)
                preds = outputs['pred'].cpu()

            all_preds.append(preds)
            all_targets.append(targets)

        preds = torch.cat(all_preds, dim=0).numpy()
        targets = torch.cat(all_targets, dim=0).numpy()

        # R² in log space (competition metric)
        preds_log = np.log1p(np.clip(preds, 0, None))
        targets_log = np.log1p(targets)

        r2 = r2_score(targets_log.flatten(), preds_log.flatten())
        return r2

    # ========================================================================
    # Load Data with NDVI
    # ========================================================================
    raw_df = pd.read_csv(data_path / "train.csv")
    img_data = []
    for img_path in raw_df["image_path"].unique():
        img_rows = raw_df[raw_df["image_path"] == img_path]
        first_row = img_rows.iloc[0]
        row_data = {
            "image_path": img_path,
            "State": first_row["State"],
            "Pre_GSHH_NDVI": first_row["Pre_GSHH_NDVI"],
        }
        for _, row in img_rows.iterrows():
            row_data[row["target_name"]] = row["target"]
        if all(t in row_data for t in ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]):
            img_data.append(row_data)
    train_df = pd.DataFrame(img_data)
    print(f"Total training images: {len(train_df)}")
    print(f"NDVI range: {train_df['Pre_GSHH_NDVI'].min():.3f} - {train_df['Pre_GSHH_NDVI'].max():.3f}")

    # ========================================================================
    # K-Fold Cross Validation
    # ========================================================================
    kf = KFold(n_splits=CONFIG["n_folds"], shuffle=True, random_state=CONFIG["seed"])
    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(train_df)):
        print(f"\n{'='*60}")
        print(f"Fold {fold + 1}/{CONFIG['n_folds']}")
        print(f"{'='*60}")

        fold_train_df = train_df.iloc[train_idx]
        fold_val_df = train_df.iloc[val_idx]
        print(f"Train: {len(fold_train_df)}, Val: {len(fold_val_df)}")

        # Dataloaders
        train_loader = DataLoader(
            BiomassNDVIDataset3Stream(fold_train_df, data_path, CONFIG["img_size"], True),
            CONFIG["batch_size"], shuffle=True, num_workers=4, pin_memory=True,
            collate_fn=collate_fn
        )
        val_loader = DataLoader(
            BiomassNDVIDataset3Stream(fold_val_df, data_path, CONFIG["img_size"], False),
            CONFIG["batch_size"], shuffle=False, num_workers=4, pin_memory=True,
            collate_fn=collate_fn
        )

        # Model
        model = DINOv3V5WithNDVI(
            CONFIG["model_name"],
            n_biomass=CONFIG["n_biomass_targets"],
            n_ndvi=CONFIG["n_ndvi_targets"],
            hidden_dim=CONFIG["hidden_dim"],
            proj_dim=CONFIG["proj_dim"],
            dropout=CONFIG["dropout"],
            num_register_tokens=CONFIG["num_register_tokens"],
            num_query_tokens=CONFIG["num_query_tokens"],
            num_attn_heads=CONFIG["num_attn_heads"],
            attn_dropout=CONFIG["attn_dropout"],
            gate_temp=CONFIG["gate_temp"],
        ).to(device)

        optimizer = torch.optim.AdamW(
            model.get_param_groups(CONFIG["backbone_lr"], CONFIG["head_lr"]),
            weight_decay=CONFIG["weight_decay"]
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, CONFIG["epochs"], eta_min=1e-6)
        scaler = GradScaler()

        best_r2 = -float("inf")
        best_state = None
        patience_counter = 0

        for epoch in range(CONFIG["epochs"]):
            print(f"\nEpoch {epoch + 1}/{CONFIG['epochs']}")

            total_loss, bio_loss, ndvi_loss = train_epoch(
                model, train_loader, optimizer, scaler, device, CONFIG["ndvi_weight"]
            )
            val_r2 = validate(model, val_loader, device)
            scheduler.step()

            print(f"  Loss: {total_loss:.4f} (Bio: {bio_loss:.4f}, NDVI: {ndvi_loss:.4f})")
            print(f"  Val R² (biomass): {val_r2:.4f}")

            if val_r2 > best_r2:
                best_r2 = val_r2
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
                print(f"  New best! R² = {val_r2:.4f}")
            else:
                patience_counter += 1
                if patience_counter >= CONFIG["patience"]:
                    print(f"  Early stopping at epoch {epoch + 1}")
                    break

        fold_results.append(best_r2)
        print(f"Fold {fold + 1} Best R²: {best_r2:.4f}")

        # Save fold weights
        save_path = data_path / f"dinov3_v5_ndvi_fold{fold}.pth"
        save_weights_verified(best_state, save_path, vol)

        # Clear memory
        del model, optimizer, scheduler, scaler
        gc.collect()
        torch.cuda.empty_cache()

    # Summary
    mean_r2 = np.mean(fold_results)
    print(f"\n{'='*60}")
    print("DINOv3 V5 + NDVI RESULTS")
    print(f"{'='*60}")
    print(f"Fold R²s: {fold_results}")
    print(f"Mean CV R²: {mean_r2:.4f}")
    print(f"{'='*60}")

    # Save manifest
    manifest_path = data_path / "dinov3_v5_ndvi_manifest.json"
    manifest_data = {
        "model": "dinov3_v5_ndvi",
        "config": CONFIG,
        "fold_results": fold_results,
        "mean_r2": float(mean_r2),
    }
    with open(manifest_path, "w") as f:
        json.dump(manifest_data, f, indent=2)
    vol.commit()

    return fold_results, mean_r2


@app.local_entrypoint()
def main():
    result = train_dinov3_v5_ndvi.remote()
    print(f"\nResults: {result}")
