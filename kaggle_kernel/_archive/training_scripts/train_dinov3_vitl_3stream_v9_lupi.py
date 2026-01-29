"""
DINOv3 ViT-L 3-Stream V9 - LUPI (Learning Using Privileged Information)
=======================================================================
Key insight from competition research:
- NDVI and Height are available during training but EXCLUDED from test
- This is the LUPI paradigm (Vapnik et al.)

V9 Strategy:
- Use NDVI/Height as INPUTS during training (not prediction targets like V18)
- Apply FiLM conditioning: modulate head features with privileged info
- Use 50% dropout on privileged features during training
- At inference: always dropout (model works without privileged info)

This is fundamentally different from V18 which tried to PREDICT NDVI/Height.
V9 uses them to GUIDE learning, then removes them at test time.
"""

import modal
import os

app = modal.App("dinov3-vitl-3stream-v9-lupi")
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
def train_dinov3_v9_lupi():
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

    # CONFIG - V9: LUPI with privileged information conditioning
    CONFIG = {
        "seed": 42,
        "n_folds": 5,
        "epochs": 30,
        "batch_size": 6,
        # Learning rates (same as V8/V5)
        "backbone_lr": 5e-6,
        "head_lr": 1e-3,
        "weight_decay": 1e-4,
        "img_size": 576,
        "patience": 15,
        "n_targets": 3,
        # Head dimensions
        "hidden_dim": 512,
        "proj_dim": 256,
        "dropout": 0.1,
        # DINOv3 model
        "model_name": "facebook/dinov3-vitl16-pretrain-lvd1689m",
        "num_register_tokens": 4,
        # Cross-attention probe
        "num_query_tokens": 4,
        "num_attn_heads": 4,
        "attn_dropout": 0.1,
        # Learned gating temperature
        "gate_temp": 1.0,
        # V9 NEW: LUPI settings
        "priv_dim": 64,           # Privileged feature projection dim
        "priv_dropout": 0.5,      # Dropout on privileged features during training
        "lambda_metric": 0.1,     # Metric-proxy loss weight
        "sigma_penalty": 0.01,    # Sigma regularization
    }

    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(DATA_DIR)

    print("=" * 60)
    print("DINOv3 ViT-L 3-STREAM V9 (LUPI)")
    print("=" * 60)
    print("V9 LUPI Innovation:")
    print("  - Uses NDVI/Height as INPUTS during training (not prediction targets)")
    print("  - FiLM conditioning: modulates features with privileged info")
    print(f"  - Privileged dropout: {CONFIG['priv_dropout']} (model learns to work without)")
    print("  - At inference: always dropout privileged features")
    print(f"Device: {device}")

    # Load Data with NDVI and Height
    raw_df = pd.read_csv(data_path / "train.csv")
    img_data = []
    for img_path in raw_df["image_path"].unique():
        img_rows = raw_df[raw_df["image_path"] == img_path]
        first_row = img_rows.iloc[0]
        row_data = {
            "image_path": img_path,
            "State": first_row["State"],
            # V9 NEW: Load privileged information
            "Height_Ave_cm": first_row["Height_Ave_cm"],
            "Pre_GSHH_NDVI": first_row["Pre_GSHH_NDVI"],
        }
        for _, row in img_rows.iterrows():
            row_data[row["target_name"]] = row["target"]
        if all(t in row_data for t in ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]):
            img_data.append(row_data)
    train_df = pd.DataFrame(img_data)
    print(f"Total training images: {len(train_df)}")

    # Compute normalization stats for privileged features
    height_mean = train_df["Height_Ave_cm"].mean()
    height_std = train_df["Height_Ave_cm"].std()
    ndvi_mean = train_df["Pre_GSHH_NDVI"].mean()
    ndvi_std = train_df["Pre_GSHH_NDVI"].std()
    print(f"Height: mean={height_mean:.2f}, std={height_std:.2f}")
    print(f"NDVI: mean={ndvi_mean:.3f}, std={ndvi_std:.3f}")

    class FiLMLayer(nn.Module):
        """Feature-wise Linear Modulation (FiLM) layer.

        Modulates features using learned scale (gamma) and shift (beta)
        from conditioning input.
        """
        def __init__(self, input_dim, cond_dim):
            super().__init__()
            self.gamma_proj = nn.Linear(cond_dim, input_dim)
            self.beta_proj = nn.Linear(cond_dim, input_dim)

            # Initialize to identity transform (gamma=1, beta=0)
            nn.init.zeros_(self.gamma_proj.weight)
            nn.init.zeros_(self.gamma_proj.bias)
            nn.init.zeros_(self.beta_proj.weight)
            nn.init.zeros_(self.beta_proj.bias)

        def forward(self, x, cond):
            """
            Args:
                x: (B, D) features to modulate
                cond: (B, cond_dim) conditioning features
            Returns:
                (B, D) modulated features
            """
            gamma = 1 + self.gamma_proj(cond)  # Scale (centered at 1)
            beta = self.beta_proj(cond)         # Shift (centered at 0)
            return gamma * x + beta

    class DINOv3LUPIHead(nn.Module):
        """
        V9: DINOv3 with LUPI (Learning Using Privileged Information).

        Uses NDVI and Height as conditioning inputs during training.
        The privileged features are dropped during inference.
        """
        def __init__(self, model_name, n_targets=3, hidden_dim=512, proj_dim=256,
                     priv_dim=64, dropout=0.1, priv_dropout=0.5,
                     num_register_tokens=4, num_query_tokens=4,
                     num_attn_heads=4, attn_dropout=0.1, gate_temp=1.0):
            super().__init__()

            print(f"Loading DINOv3 from {model_name}...")
            self.backbone = AutoModel.from_pretrained(
                model_name,
                torch_dtype=torch.float32,
                output_hidden_states=True,
            )
            self.embed_dim = self.backbone.config.hidden_size
            self.n_targets = n_targets
            self.num_register_tokens = num_register_tokens
            self.gate_temp = gate_temp
            self.priv_dropout = priv_dropout

            print(f"DINOv3 embed_dim: {self.embed_dim}")
            print(f"Register tokens: {num_register_tokens}")
            print(f"Privileged dropout: {priv_dropout}")

            # Backbone is TRAINABLE
            print("Backbone TRAINABLE (fine-tuning with backbone_lr)")

            # ============================================
            # PRIVILEGED FEATURE ENCODER (V9 NEW!)
            # ============================================
            # Encodes NDVI + Height into a conditioning vector
            self.priv_encoder = nn.Sequential(
                nn.Linear(2, priv_dim),  # 2 inputs: NDVI, Height
                nn.LayerNorm(priv_dim),
                nn.GELU(),
                nn.Linear(priv_dim, priv_dim),
                nn.LayerNorm(priv_dim),
            )
            print(f"Privileged encoder: 2 -> {priv_dim}")

            # ============================================
            # PROJECTION LAYER
            # ============================================
            self.proj = nn.Sequential(
                nn.LayerNorm(self.embed_dim),
                nn.Linear(self.embed_dim, proj_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )

            # ============================================
            # LEARNED PATCH GATING
            # ============================================
            self.patch_gate = nn.Sequential(
                nn.Linear(proj_dim, proj_dim // 4),
                nn.GELU(),
                nn.Linear(proj_dim // 4, 1),
            )
            print("Learned patch gating enabled")

            # ============================================
            # CROSS-ATTENTION PROBE
            # ============================================
            self.query_tokens = nn.Parameter(torch.randn(1, num_query_tokens, proj_dim) * 0.02)
            self.cross_attn = nn.MultiheadAttention(
                embed_dim=proj_dim,
                num_heads=num_attn_heads,
                dropout=attn_dropout,
                batch_first=True
            )
            self.cross_attn_norm = nn.LayerNorm(proj_dim)
            print(f"Cross-attention probe: {num_query_tokens} query tokens")

            # Pooled dim: CLS + reg_mean + patch_attn + query_mean = 4 * proj_dim
            pooled_dim = proj_dim * 4

            # ============================================
            # FiLM LAYERS FOR PRIVILEGED CONDITIONING (V9 NEW!)
            # ============================================
            self.film_layer = FiLMLayer(pooled_dim, priv_dim)
            print(f"FiLM layer: {pooled_dim} features, {priv_dim} conditioning")

            # ============================================
            # REGRESSION HEADS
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
            """Extract features with DINOv3-native pooling."""
            outputs = self.backbone(pixel_values=pixel_values, output_hidden_states=True)
            hidden = outputs.last_hidden_state

            B = hidden.shape[0]
            R = self.num_register_tokens

            # Split tokens
            cls_token = hidden[:, 0]
            reg_tokens = hidden[:, 1:1+R]
            patch_tokens = hidden[:, 1+R:]

            # Project all tokens
            cls_proj = self.proj(cls_token)
            reg_proj = self.proj(reg_tokens)
            patch_proj = self.proj(patch_tokens)

            # Register pooling
            reg_mean = reg_proj.mean(dim=1)

            # Learned patch weighting
            gate_logits = self.patch_gate(patch_proj)
            gate_weights = F.softmax(gate_logits / self.gate_temp, dim=1)
            patch_attn = (gate_weights * patch_proj).sum(dim=1)

            # Cross-attention probe
            kv_tokens = torch.cat([reg_proj, patch_proj], dim=1)
            queries = self.query_tokens.expand(B, -1, -1)
            attn_out, _ = self.cross_attn(queries, kv_tokens, kv_tokens)
            attn_out = self.cross_attn_norm(queries + attn_out)
            query_mean = attn_out.mean(dim=1)

            # Final pooling
            pooled = torch.cat([cls_proj, reg_mean, patch_attn, query_mean], dim=1)

            return pooled

        def forward(self, left_img, center_img, right_img, priv_features=None, training=True):
            """
            Forward pass with privileged information conditioning.

            Args:
                left_img, center_img, right_img: Image crops
                priv_features: (B, 2) normalized [NDVI, Height] - ONLY during training
                training: bool
            """
            pooled_left = self._extract_features(left_img)
            pooled_center = self._extract_features(center_img)
            pooled_right = self._extract_features(right_img)

            # ============================================
            # V9 NEW: PRIVILEGED FEATURE CONDITIONING
            # ============================================
            if priv_features is not None and training:
                # Apply dropout on privileged features during training
                # This forces the model to learn to work without them
                if self.priv_dropout > 0:
                    priv_mask = (torch.rand(priv_features.shape[0], 1, device=priv_features.device) > self.priv_dropout).float()
                    priv_features = priv_features * priv_mask

                # Encode privileged features
                priv_cond = self.priv_encoder(priv_features)  # (B, priv_dim)

                # Apply FiLM conditioning
                pooled_left = self.film_layer(pooled_left, priv_cond)
                pooled_center = self.film_layer(pooled_center, priv_cond)
                pooled_right = self.film_layer(pooled_right, priv_cond)

            # Raw predictions
            mu_raw_left = self.mean_head(pooled_left)
            mu_raw_center = self.mean_head(pooled_center)
            mu_raw_right = self.mean_head(pooled_right)

            # Apply softplus for non-negative outputs
            mu_left = F.softplus(mu_raw_left)
            mu_center = F.softplus(mu_raw_center)
            mu_right = F.softplus(mu_raw_right)

            # Log-variance (clamped)
            logvar_left = torch.clamp(self.logvar_head(pooled_left), -6, 3)
            logvar_center = torch.clamp(self.logvar_head(pooled_center), -6, 3)
            logvar_right = torch.clamp(self.logvar_head(pooled_right), -6, 3)

            # Variance-weighted fusion
            w_left = torch.exp(-logvar_left)
            w_center = torch.exp(-logvar_center)
            w_right = torch.exp(-logvar_right)
            w_sum = w_left + w_center + w_right + 1e-6

            mu_fused = (w_left * mu_left + w_center * mu_center + w_right * mu_right) / w_sum

            return {
                'pred': mu_fused,
                'mu_left': mu_left,
                'mu_center': mu_center,
                'mu_right': mu_right,
                'logvar_left': logvar_left,
                'logvar_center': logvar_center,
                'logvar_right': logvar_right,
            }

    class BiomassDatasetLUPI(Dataset):
        """Dataset for 3-stream approach with privileged features (NDVI, Height)."""
        def __init__(self, df, data_dir, img_size=576, is_train=True,
                     height_mean=0, height_std=1, ndvi_mean=0, ndvi_std=1):
            self.df = df.reset_index(drop=True)
            self.data_dir = Path(data_dir)
            self.img_size = img_size
            self.is_train = is_train
            self.target_cols = ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]

            # Privileged feature normalization
            self.height_mean = height_mean
            self.height_std = height_std
            self.ndvi_mean = ndvi_mean
            self.ndvi_std = ndvi_std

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

            # V9 NEW: Normalize privileged features
            height_norm = (row["Height_Ave_cm"] - self.height_mean) / (self.height_std + 1e-6)
            ndvi_norm = (row["Pre_GSHH_NDVI"] - self.ndvi_mean) / (self.ndvi_std + 1e-6)
            priv_features = torch.tensor([ndvi_norm, height_norm], dtype=torch.float32)

            return {
                "left": left_tensor,
                "center": center_tensor,
                "right": right_tensor,
                "targets": targets,
                "priv_features": priv_features,  # V9 NEW
            }

    def collate_fn(batch):
        left = torch.stack([b["left"] for b in batch])
        center = torch.stack([b["center"] for b in batch])
        right = torch.stack([b["right"] for b in batch])
        targets = torch.stack([b["targets"] for b in batch])
        priv_features = torch.stack([b["priv_features"] for b in batch])  # V9 NEW
        return {
            "left": left, "center": center, "right": right,
            "targets": targets, "priv_features": priv_features
        }

    def gaussian_nll_loss(mu, logvar, target, reduction='mean'):
        """Gaussian NLL loss."""
        var = torch.exp(logvar)
        loss = 0.5 * (logvar + (target - mu) ** 2 / (var + 1e-6))
        if reduction == 'mean':
            return loss.mean()
        return loss

    def metric_proxy_loss(pred, y):
        """Loss aligned with LB scoring metric."""
        pred = pred.clamp_min(1e-6)
        y = y.clamp_min(1e-6)

        p_c, p_d, p_g = pred[:, 0], pred[:, 1], pred[:, 2]
        y_c, y_d, y_g = y[:, 0], y[:, 1], y[:, 2]

        p_gdm = p_g + p_c
        y_gdm = y_g + y_c
        p_total = p_g + p_d + p_c
        y_total = y_g + y_d + y_c

        def mse_log(a, b):
            return F.mse_loss(torch.log1p(a), torch.log1p(b))

        return (
            0.1 * mse_log(p_c, y_c) +
            0.1 * mse_log(p_d, y_d) +
            0.1 * mse_log(p_g, y_g) +
            0.2 * mse_log(p_gdm, y_gdm) +
            0.5 * mse_log(p_total, y_total)
        )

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
        """V9: Training with LUPI conditioning."""
        model.train()
        total_loss = 0
        total_nll = 0
        total_metric = 0
        total_sigma = 0

        for batch in tqdm(loader, desc="Training"):
            left = batch["left"].to(device)
            center = batch["center"].to(device)
            right = batch["right"].to(device)
            targets = batch["targets"].to(device)
            priv_features = batch["priv_features"].to(device)  # V9 NEW

            optimizer.zero_grad()

            with autocast():
                # V9: Pass privileged features during training
                outputs = model(left, center, right, priv_features=priv_features, training=True)

                # NLL loss for each stream
                nll_left = gaussian_nll_loss(outputs['mu_left'], outputs['logvar_left'], targets)
                nll_center = gaussian_nll_loss(outputs['mu_center'], outputs['logvar_center'], targets)
                nll_right = gaussian_nll_loss(outputs['mu_right'], outputs['logvar_right'], targets)
                nll_loss = (nll_left + nll_center + nll_right) / 3

                # Metric-proxy loss
                metric_loss = metric_proxy_loss(outputs['pred'], targets)

                # Sigma regularization
                sigma_reg = (
                    (outputs['logvar_left'] ** 2).mean() +
                    (outputs['logvar_center'] ** 2).mean() +
                    (outputs['logvar_right'] ** 2).mean()
                ) / 3 * config["sigma_penalty"]

                # Total loss
                loss = nll_loss + config["lambda_metric"] * metric_loss + sigma_reg

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            total_nll += nll_loss.item()
            total_metric += metric_loss.item()
            total_sigma += sigma_reg.item()

        n = len(loader)
        return {
            "loss": total_loss / n,
            "nll": total_nll / n,
            "metric": total_metric / n,
            "sigma_reg": total_sigma / n,
        }

    @torch.no_grad()
    def validate(model, loader, device):
        """V9: Validation WITHOUT privileged features (simulates test time)."""
        model.eval()
        all_preds, all_targets = [], []

        for batch in tqdm(loader, desc="Validating"):
            left = batch["left"].to(device)
            center = batch["center"].to(device)
            right = batch["right"].to(device)
            with autocast():
                # V9: NO privileged features during validation (simulates test time)
                outputs = model(left, center, right, priv_features=None, training=False)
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
            BiomassDatasetLUPI(train_fold, data_path, CONFIG["img_size"], True,
                               height_mean, height_std, ndvi_mean, ndvi_std),
            CONFIG["batch_size"], shuffle=True, num_workers=4, pin_memory=True,
            collate_fn=collate_fn
        )
        val_loader = DataLoader(
            BiomassDatasetLUPI(val_fold, data_path, CONFIG["img_size"], False,
                               height_mean, height_std, ndvi_mean, ndvi_std),
            CONFIG["batch_size"], shuffle=False, num_workers=4, pin_memory=True,
            collate_fn=collate_fn
        )

        model = DINOv3LUPIHead(
            CONFIG["model_name"],
            n_targets=CONFIG["n_targets"],
            hidden_dim=CONFIG["hidden_dim"],
            proj_dim=CONFIG["proj_dim"],
            priv_dim=CONFIG["priv_dim"],
            dropout=CONFIG["dropout"],
            priv_dropout=CONFIG["priv_dropout"],
            num_register_tokens=CONFIG["num_register_tokens"],
            num_query_tokens=CONFIG["num_query_tokens"],
            num_attn_heads=CONFIG["num_attn_heads"],
            attn_dropout=CONFIG["attn_dropout"],
            gate_temp=CONFIG["gate_temp"],
        ).to(device)

        # Parameter groups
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

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, CONFIG["epochs"], eta_min=1e-6)
        scaler = GradScaler()

        best_r2, best_state, patience_counter = -float("inf"), None, 0

        for epoch in range(CONFIG["epochs"]):
            print(f"\nEpoch {epoch+1}/{CONFIG['epochs']}")
            train_metrics = train_epoch(model, train_loader, optimizer, scaler, device, CONFIG)
            val_r2, val_details = validate(model, val_loader, device)
            scheduler.step()

            print(f"Train - Loss: {train_metrics['loss']:.4f}, NLL: {train_metrics['nll']:.4f}, "
                  f"Metric: {train_metrics['metric']:.4f}, Sigma: {train_metrics['sigma_reg']:.4f}")
            print(f"Val R2: {val_r2:.4f} (WITHOUT privileged features)")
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
            save_path = data_path / f"dinov3_vitl_3stream_v9_lupi_fold{fold}.pth"
            try:
                md5_hash = save_weights_verified(best_state, save_path, vol)
                md5_manifest[f"fold{fold}"] = {
                    "file": f"dinov3_vitl_3stream_v9_lupi_fold{fold}.pth",
                    "md5": md5_hash,
                    "r2": float(best_r2)
                }
                print(f"Fold {fold}: R2={best_r2:.4f}, MD5={md5_hash}")
                fold_results.append(best_r2)
            except Exception as e:
                print(f"ERROR saving fold {fold}: {e}")
                raise

        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Summary
    print("\n" + "=" * 60)
    print("V9 LUPI TRAINING COMPLETE")
    print("=" * 60)
    print(f"Fold R² scores: {fold_results}")
    print(f"Mean R² (5-fold CV): {np.mean(fold_results):.4f} ± {np.std(fold_results):.4f}")

    # Save manifest
    manifest = {
        "model": "dinov3-vitl-3stream-v9-lupi",
        "version": "v9",
        "config": CONFIG,
        "priv_feature_stats": {
            "height_mean": height_mean,
            "height_std": height_std,
            "ndvi_mean": ndvi_mean,
            "ndvi_std": ndvi_std,
        },
        "fold_results": fold_results,
        "mean_r2": float(np.mean(fold_results)),
        "std_r2": float(np.std(fold_results)),
        "files": md5_manifest
    }
    with open(data_path / "dinov3_vitl_3stream_v9_lupi_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    vol.commit()
    print("Manifest saved")

    return fold_results


@app.local_entrypoint()
def main():
    print("Starting DINOv3 V9 LUPI training...")
    print("This uses LUPI (Learning Using Privileged Information)")
    print("NDVI and Height condition the model during training")
    print("At inference, privileged features are NOT used")
    results = train_dinov3_v9_lupi.remote()
    print(f"\nFinal results: {results}")
    print(f"Mean R²: {np.mean(results):.4f}")
