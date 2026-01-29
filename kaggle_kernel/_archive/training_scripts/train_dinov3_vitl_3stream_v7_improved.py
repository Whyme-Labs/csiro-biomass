"""
DINOv3 ViT-L 3-Stream V7 - Bug Fixes + Metric-Aligned Training
===============================================================
Fixes from V5/V6:
1. FIXED: Sigma regularizer now penalizes magnitude (was encouraging collapse)
2. NEW: Metric-proxy loss aligned with LB scoring (log1p R²)
3. NEW: Softplus activation for non-negative outputs
4. NEW: Token dropout + gate entropy regularization
5. NEW: Layer-wise LR decay (LLRD) + warmup

V5 (LVD-1689M): 0.72 LB
V6 (SAT-493M): Running
V7 (Bug fixes + metric-aligned): Should be significantly better
"""

import modal
import os

app = modal.App("dinov3-vitl-3stream-v7-improved")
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
def train_dinov3_v7_improved():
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
    import math
    warnings.filterwarnings("ignore")

    # Login to HuggingFace
    from huggingface_hub import login
    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        login(token=hf_token)
        print("Logged in to HuggingFace")

    # CONFIG - V7: All bug fixes + metric-aligned training
    CONFIG = {
        "seed": 42,
        "n_folds": 5,
        "epochs": 30,
        "batch_size": 6,
        # Fine-tune backbone with LLRD
        "base_lr": 1e-4,  # Base LR for head
        "backbone_lr_multiplier": 0.05,  # backbone_lr = base_lr * 0.05 = 5e-6
        "llrd_decay": 0.8,  # Layer-wise LR decay factor
        "warmup_epochs": 2,  # Warmup for backbone
        "weight_decay": 1e-4,
        "img_size": 576,
        "patience": 15,
        "n_targets": 3,
        # Head dimensions
        "hidden_dim": 512,
        "proj_dim": 256,
        "dropout": 0.1,
        # Use LVD-1689M (web images) - V5's pretrain worked better than expected
        "model_name": "facebook/dinov3-vitl16-pretrain-lvd1689m",
        "num_register_tokens": 4,
        # Cross-attention probe
        "num_query_tokens": 4,
        "num_attn_heads": 4,
        "attn_dropout": 0.1,
        # Learned gating temperature
        "gate_temp": 1.0,
        # NEW V7: Token dropout + entropy regularization
        "token_dropout": 0.2,
        "lambda_entropy": 1e-3,
        # NEW V7: Sigma regularization (penalize magnitude, not mean)
        "sigma_penalty": 0.01,
        # NEW V7: Metric-proxy loss weight
        "lambda_metric": 0.5,
    }

    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(DATA_DIR)

    print("=" * 60)
    print("DINOv3 ViT-L 3-STREAM V7 (BUG FIXES + METRIC-ALIGNED)")
    print("=" * 60)
    print("V7 improvements over V5/V6:")
    print("  1. FIXED: Sigma reg penalizes magnitude (was causing collapse)")
    print("  2. NEW: Metric-proxy loss aligned with LB scoring")
    print("  3. NEW: Softplus for non-negative outputs")
    print("  4. NEW: Token dropout + gate entropy regularization")
    print("  5. NEW: Layer-wise LR decay (LLRD) + warmup")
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

    class DINOv3NativeHeadV7(nn.Module):
        """
        V7: Fixed DINOv3 with proper regularization and non-negative outputs.
        """
        def __init__(self, model_name, n_targets=3, hidden_dim=512, proj_dim=256,
                     dropout=0.1, num_register_tokens=4, num_query_tokens=4,
                     num_attn_heads=4, attn_dropout=0.1, gate_temp=1.0,
                     token_dropout=0.2):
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
            self.token_dropout = token_dropout

            print(f"DINOv3 embed_dim: {self.embed_dim}")
            print(f"Register tokens: {num_register_tokens}")
            print(f"Token dropout: {token_dropout}")

            # Backbone is TRAINABLE (fine-tuning enabled)
            print("Backbone TRAINABLE (fine-tuning with LLRD)")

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
            # REGRESSION HEADS (output raw logits, apply softplus in forward)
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

        def get_param_groups_llrd(self, base_lr, backbone_lr_multiplier, llrd_decay):
            """
            Return parameter groups with Layer-wise LR Decay (LLRD).
            Lower layers get smaller LR, higher layers get larger LR.
            Works with DINOv3's model structure (dinov3.encoder.layer).
            """
            param_groups = []

            # DINOv3 structure: backbone.dinov3.encoder.layer[i]
            # Find the encoder layers
            encoder_layers = None
            if hasattr(self.backbone, 'dinov3') and hasattr(self.backbone.dinov3, 'encoder'):
                encoder_layers = self.backbone.dinov3.encoder.layer
            elif hasattr(self.backbone, 'encoder') and hasattr(self.backbone.encoder, 'layer'):
                encoder_layers = self.backbone.encoder.layer

            if encoder_layers is not None:
                num_layers = len(encoder_layers)
                print(f"Found {num_layers} encoder layers for LLRD")

                # Backbone embeddings and non-encoder params (lowest LR)
                embed_lr = base_lr * backbone_lr_multiplier * (llrd_decay ** num_layers)
                embed_params = []
                for name, param in self.backbone.named_parameters():
                    if '.encoder.layer.' not in name:  # embeddings, etc.
                        embed_params.append(param)
                if embed_params:
                    param_groups.append({"params": embed_params, "lr": embed_lr, "name": "backbone_embed"})

                # Backbone encoder layers (LLRD)
                for layer_idx, layer in enumerate(encoder_layers):
                    layer_lr = base_lr * backbone_lr_multiplier * (llrd_decay ** (num_layers - layer_idx - 1))
                    param_groups.append({
                        "params": list(layer.parameters()),
                        "lr": layer_lr,
                        "name": f"backbone_layer_{layer_idx}"
                    })
            else:
                # Fallback: simple backbone/head split
                print("LLRD fallback: simple backbone/head split")
                backbone_lr = base_lr * backbone_lr_multiplier
                backbone_params = list(self.backbone.parameters())
                param_groups.append({"params": backbone_params, "lr": backbone_lr, "name": "backbone"})

            # Head parameters (full base_lr)
            head_params = [p for n, p in self.named_parameters() if not n.startswith("backbone")]
            param_groups.append({"params": head_params, "lr": base_lr, "name": "head"})

            return param_groups

        def _extract_features(self, pixel_values):
            """
            Extract features with DINOv3-native pooling + token dropout.
            Returns pooled features AND gate weights for entropy regularization.
            """
            outputs = self.backbone(pixel_values=pixel_values, output_hidden_states=True)
            hidden = outputs.last_hidden_state  # (B, 1+R+N, D)

            B = hidden.shape[0]
            R = self.num_register_tokens

            # Split tokens properly
            cls_token = hidden[:, 0]                    # (B, D) - CLS
            reg_tokens = hidden[:, 1:1+R]               # (B, R, D) - Registers
            patch_tokens = hidden[:, 1+R:]              # (B, N, D) - Patches

            # Project all tokens
            cls_proj = self.proj(cls_token)             # (B, proj_dim)
            reg_proj = self.proj(reg_tokens)            # (B, R, proj_dim)
            patch_proj = self.proj(patch_tokens)        # (B, N, proj_dim)

            # ============================================
            # TOKEN DROPOUT (V7 NEW!)
            # ============================================
            if self.training and self.token_dropout > 0:
                mask = (torch.rand(B, patch_proj.size(1), 1, device=patch_proj.device) > self.token_dropout).float()
                # Scale up to maintain expected value
                patch_proj = patch_proj * mask / (1 - self.token_dropout + 1e-8)

            # ============================================
            # REGISTER POOLING (DINOv3-specific!)
            # ============================================
            reg_mean = reg_proj.mean(dim=1)             # (B, proj_dim)

            # ============================================
            # LEARNED PATCH WEIGHTING
            # ============================================
            gate_logits = self.patch_gate(patch_proj)   # (B, N, 1)
            gate_weights = F.softmax(gate_logits / self.gate_temp, dim=1)  # (B, N, 1)
            patch_attn = (gate_weights * patch_proj).sum(dim=1)  # (B, proj_dim)

            # ============================================
            # CROSS-ATTENTION PROBE
            # ============================================
            kv_tokens = torch.cat([reg_proj, patch_proj], dim=1)  # (B, R+N, proj_dim)
            queries = self.query_tokens.expand(B, -1, -1)  # (B, Q, proj_dim)
            attn_out, _ = self.cross_attn(queries, kv_tokens, kv_tokens)
            attn_out = self.cross_attn_norm(queries + attn_out)
            query_mean = attn_out.mean(dim=1)  # (B, proj_dim)

            # ============================================
            # FINAL POOLING
            # ============================================
            pooled = torch.cat([cls_proj, reg_mean, patch_attn, query_mean], dim=1)

            return pooled, gate_weights

        def forward(self, left_img, center_img, right_img, training=True):
            """Forward pass with softplus for non-negative outputs."""
            pooled_left, gw_left = self._extract_features(left_img)
            pooled_center, gw_center = self._extract_features(center_img)
            pooled_right, gw_right = self._extract_features(right_img)

            # Raw predictions
            mu_raw_left = self.mean_head(pooled_left)
            mu_raw_center = self.mean_head(pooled_center)
            mu_raw_right = self.mean_head(pooled_right)

            # V7 KEY: Apply softplus for non-negative outputs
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
                'gate_weights_left': gw_left,
                'gate_weights_center': gw_center,
                'gate_weights_right': gw_right,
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
        """Gaussian NLL loss."""
        var = torch.exp(logvar)
        loss = 0.5 * (logvar + (target - mu) ** 2 / (var + 1e-6))
        if reduction == 'mean':
            return loss.mean()
        return loss

    def metric_proxy_loss(pred, y):
        """
        V7 NEW: Loss aligned with LB scoring metric.
        Weights match the competition scoring: 0.1 each for clover/dead/green,
        0.2 for GDM, 0.5 for Total.
        """
        pred = pred.clamp_min(1e-6)  # Avoid log(0)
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

    def compute_gate_entropy(gate_weights):
        """
        V7 NEW: Compute entropy of gate weights to encourage diversity.
        Higher entropy = more uniform attention = less overfitting to specific patches.
        """
        # gate_weights: (B, N, 1)
        gw = gate_weights.squeeze(-1).clamp_min(1e-8)  # (B, N)
        entropy = -(gw * gw.log()).sum(dim=1).mean()  # Mean entropy across batch
        return entropy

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

    def train_epoch(model, loader, optimizer, scaler, device, epoch, config):
        """V7: Training with fixed sigma reg + metric-proxy loss + entropy reg."""
        model.train()
        total_loss = 0
        total_nll = 0
        total_metric = 0
        total_sigma = 0
        total_entropy = 0

        # Warmup: reduce backbone LR for first N epochs
        if epoch < config["warmup_epochs"]:
            warmup_factor = (epoch + 1) / config["warmup_epochs"]
            for pg in optimizer.param_groups:
                if "backbone" in pg.get("name", ""):
                    pg["lr"] = pg["lr"] * warmup_factor

        for batch in tqdm(loader, desc="Training"):
            left = batch["left"].to(device)
            center = batch["center"].to(device)
            right = batch["right"].to(device)
            targets = batch["targets"].to(device)

            optimizer.zero_grad()

            with autocast():
                outputs = model(left, center, right, training=True)

                # NLL loss for each stream
                nll_left = gaussian_nll_loss(outputs['mu_left'], outputs['logvar_left'], targets)
                nll_center = gaussian_nll_loss(outputs['mu_center'], outputs['logvar_center'], targets)
                nll_right = gaussian_nll_loss(outputs['mu_right'], outputs['logvar_right'], targets)
                nll_loss = (nll_left + nll_center + nll_right) / 3

                # V7 NEW: Metric-proxy loss (aligned with LB scoring)
                metric_loss = metric_proxy_loss(outputs['pred'], targets)

                # V7 FIXED: Sigma regularization - penalize MAGNITUDE, not mean!
                # This prevents variance collapse
                sigma_reg = (
                    (outputs['logvar_left'] ** 2).mean() +
                    (outputs['logvar_center'] ** 2).mean() +
                    (outputs['logvar_right'] ** 2).mean()
                ) / 3 * config["sigma_penalty"]

                # V7 NEW: Gate entropy regularization (encourage diversity)
                entropy_left = compute_gate_entropy(outputs['gate_weights_left'])
                entropy_center = compute_gate_entropy(outputs['gate_weights_center'])
                entropy_right = compute_gate_entropy(outputs['gate_weights_right'])
                entropy_avg = (entropy_left + entropy_center + entropy_right) / 3
                # Subtract entropy to encourage higher entropy (more uniform attention)
                entropy_reg = -config["lambda_entropy"] * entropy_avg

                # Total loss
                loss = nll_loss + config["lambda_metric"] * metric_loss + sigma_reg + entropy_reg

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            total_nll += nll_loss.item()
            total_metric += metric_loss.item()
            total_sigma += sigma_reg.item()
            total_entropy += entropy_avg.item()

        n = len(loader)
        return {
            "loss": total_loss / n,
            "nll": total_nll / n,
            "metric": total_metric / n,
            "sigma_reg": total_sigma / n,
            "entropy": total_entropy / n,
        }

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

        model = DINOv3NativeHeadV7(
            CONFIG["model_name"],
            n_targets=CONFIG["n_targets"],
            hidden_dim=CONFIG["hidden_dim"],
            proj_dim=CONFIG["proj_dim"],
            dropout=CONFIG["dropout"],
            num_register_tokens=CONFIG["num_register_tokens"],
            num_query_tokens=CONFIG["num_query_tokens"],
            num_attn_heads=CONFIG["num_attn_heads"],
            attn_dropout=CONFIG["attn_dropout"],
            gate_temp=CONFIG["gate_temp"],
            token_dropout=CONFIG["token_dropout"],
        ).to(device)

        # V7: Use LLRD parameter groups
        param_groups = model.get_param_groups_llrd(
            CONFIG["base_lr"],
            CONFIG["backbone_lr_multiplier"],
            CONFIG["llrd_decay"]
        )

        # Log LR distribution
        print("Learning rate distribution:")
        for pg in param_groups[:3]:  # First 3 groups
            print(f"  {pg['name']}: {pg['lr']:.2e}")
        print(f"  ... (total {len(param_groups)} groups)")
        print(f"  head: {param_groups[-1]['lr']:.2e}")

        optimizer = torch.optim.AdamW(param_groups, weight_decay=CONFIG["weight_decay"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, CONFIG["epochs"], eta_min=1e-6)
        scaler = GradScaler()

        best_r2, best_state, patience_counter = -float("inf"), None, 0

        for epoch in range(CONFIG["epochs"]):
            print(f"\nEpoch {epoch+1}/{CONFIG['epochs']}")
            train_metrics = train_epoch(model, train_loader, optimizer, scaler, device, epoch, CONFIG)
            val_r2, val_details = validate(model, val_loader, device)
            scheduler.step()

            print(f"Train - Loss: {train_metrics['loss']:.4f}, NLL: {train_metrics['nll']:.4f}, "
                  f"Metric: {train_metrics['metric']:.4f}, Sigma: {train_metrics['sigma_reg']:.4f}, "
                  f"Entropy: {train_metrics['entropy']:.4f}")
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
            save_path = data_path / f"dinov3_vitl_3stream_v7_improved_fold{fold}.pth"
            try:
                md5_hash = save_weights_verified(best_state, save_path, vol)
                md5_manifest[f"fold{fold}"] = {
                    "file": f"dinov3_vitl_3stream_v7_improved_fold{fold}.pth",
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
    manifest_path = data_path / "dinov3_vitl_3stream_v7_improved_manifest.json"
    manifest_data = {
        "model": "dinov3_vitl_3stream_v7_improved",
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
    print(f"Mean R2: {manifest_data['mean_r2']:.4f}")

    return manifest_data


@app.local_entrypoint()
def main():
    result = train_dinov3_v7_improved.remote()
    print(f"\nResults: {result}")
