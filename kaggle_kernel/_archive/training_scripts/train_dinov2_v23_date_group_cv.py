"""
DINOv2 V23 - Date-Group CV Training
====================================
Based on V23 with VI/EM Responsibilities gating.

KEY CHANGE: Date-Group Cross-Validation
- Uses GroupKFold with groups = Sampling_Date (month-bucket)
- Removes "same field trip / same lighting / same pasture state" leakage
- NSW-only species still appear in train for all folds (unlike State-GroupKFold)
- Better CV-LB correlation than random KFold

CV Strategy:
- GroupKFold by Sampling_Date month-bucket
- Should produce more honest CV score that correlates with LB
- Random KFold CV ~0.78 vs LB ~0.72 = 0.06 gap
- Date-Group CV should reduce this gap
"""

import modal
import os

app = modal.App("dinov2-v23-date-group-cv")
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
def train_dinov2_v22c():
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
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import r2_score
    from sklearn.preprocessing import LabelEncoder
    import albumentations as A
    import gc
    import json
    import timm
    import warnings
    warnings.filterwarnings("ignore")

    CONFIG = {
        "seed": 42,
        "n_folds": 5,
        "epochs": 20,
        "batch_size": 4,
        "backbone_lr": 1e-5,
        "head_lr": 1e-3,
        "weight_decay": 1e-5,
        "img_size": 518,
        "patience": 12,
        "n_targets": 3,
        "hidden_dim": 512,
        "proj_dim": 256,
        "patch_hidden": 128,
        "dropout": 0.1,
        "token_dropout": 0.3,
        "unfreeze_layers": 4,
        "model_name": "vit_large_patch14_dinov2.lvd142m",
        "patch_size": 14,
        # V21 metric-aligned weights
        "w_clover": 0.1,
        "w_dead": 0.1,
        "w_green": 0.1,
        "w_gdm": 0.2,
        "w_total": 0.5,
        # V21b fixes
        "lambda_overlap": 0.05,  # Reduced from 0.5
        "lambda_height": 0.1,
        "lambda_ndvi": 0.05,
        "lambda_species": 0.01,  # Reduced
        "lambda_state": 0.0,  # Disabled
        # V23: VI/EM parameters
        "route_weight_start": 0.1,  # Start small, increase
        "route_weight_end": 0.5,
        "balance_weight": 0.02,  # Much smaller (EMA-based)
        "balance_ema": 0.98,  # EMA momentum
        "beta_start": 0.0,  # Gate residual strength: start 0
        "beta_end": 1.0,  # Ramp to full
        "responsibility_tau": 0.5,  # Temperature for responsibility softmax
    }

    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(DATA_DIR)

    print("=" * 60)
    print("DINOv2 V23 - DATE-GROUP CV TRAINING")
    print("(Based on V22c VI/EM Responsibilities + GroupKFold by Sampling_Date)")
    print("=" * 60)
    print("Key changes from V22b:")
    print("  1. NO entropy maximization (was forcing uniform)")
    print("  2. Responsibilities r = softmax(log_pi + log_lik)")
    print("  3. Gate trains with KL(pi || r.detach())")
    print(f"  4. EMA balance (momentum={CONFIG['balance_ema']})")
    print(f"  5. Logit residual β: {CONFIG['beta_start']} → {CONFIG['beta_end']}")
    print(f"  6. Route weight: {CONFIG['route_weight_start']} → {CONFIG['route_weight_end']}")
    print(f"Device: {device}")

    # Load Data
    raw_df = pd.read_csv(data_path / "train.csv")

    species_encoder = LabelEncoder()
    state_encoder = LabelEncoder()
    species_encoder.fit(raw_df["Species"].unique())
    state_encoder.fit(raw_df["State"].unique())

    n_species = len(species_encoder.classes_)
    n_states = len(state_encoder.classes_)
    print(f"Species classes: {n_species}, State classes: {n_states}")

    img_data = []
    for img_path in raw_df["image_path"].unique():
        img_rows = raw_df[raw_df["image_path"] == img_path]
        first_row = img_rows.iloc[0]
        row_data = {
            "image_path": img_path,
            "State": first_row["State"],
            "Species": first_row["Species"],
            "Sampling_Date": first_row["Sampling_Date"],  # V23: Add date for grouping
            "Height_Ave_cm": first_row["Height_Ave_cm"],
            "Pre_GSHH_NDVI": first_row["Pre_GSHH_NDVI"],
            "state_idx": state_encoder.transform([first_row["State"]])[0],
            "species_idx": species_encoder.transform([first_row["Species"]])[0],
        }
        for _, row in img_rows.iterrows():
            row_data[row["target_name"]] = row["target"]
        if all(t in row_data for t in ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]):
            img_data.append(row_data)
    train_df = pd.DataFrame(img_data)
    print(f"Total training images: {len(train_df)}")

    # V23: Create date_group for GroupKFold (month-bucket)
    train_df["Sampling_Date"] = pd.to_datetime(train_df["Sampling_Date"])
    train_df["date_group"] = train_df["Sampling_Date"].dt.to_period("M").astype(str)
    n_date_groups = train_df["date_group"].nunique()
    print(f"Date groups (month-buckets): {n_date_groups}")
    print(f"Date group distribution:\n{train_df['date_group'].value_counts().head(10)}")

    height_mean = train_df["Height_Ave_cm"].mean()
    height_std = train_df["Height_Ave_cm"].std()
    ndvi_mean = train_df["Pre_GSHH_NDVI"].mean()
    ndvi_std = train_df["Pre_GSHH_NDVI"].std()

    class DINOv2V23(nn.Module):
        """
        DINOv2 V23: VI/EM Responsibilities-based gating.

        Key: Gate learns to approximate posterior q(z|x,y), not just prior π(z|x).
        """
        def __init__(self, model_name, n_targets=3, n_species=15, n_states=4,
                     hidden_dim=512, proj_dim=256, patch_hidden=128,
                     dropout=0.1, token_dropout=0.3, unfreeze_layers=4):
            super().__init__()

            self.backbone = timm.create_model(model_name, pretrained=True, num_classes=0)
            self.embed_dim = self.backbone.embed_dim
            self.n_targets = n_targets
            self.token_dropout = token_dropout
            self.K = 3  # Number of experts/streams

            # Freeze/unfreeze
            for param in self.backbone.parameters():
                param.requires_grad = False
            num_blocks = len(self.backbone.blocks)
            for block_idx in range(num_blocks - unfreeze_layers, num_blocks):
                for param in self.backbone.blocks[block_idx].parameters():
                    param.requires_grad = True
            for param in self.backbone.norm.parameters():
                param.requires_grad = True

            # Shared layers
            self.proj_layer = nn.Sequential(
                nn.LayerNorm(self.embed_dim),
                nn.Linear(self.embed_dim, proj_dim)
            )

            self.density_head = nn.Sequential(
                nn.Linear(proj_dim, patch_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(patch_hidden, n_targets),
                nn.Softplus()
            )

            pooled_dim = proj_dim * 3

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

            # Gating network - outputs logits for residual
            self.gating_net = nn.Sequential(
                nn.Linear(pooled_dim * 3, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 3)
            )

            # Auxiliary heads
            self.height_head = nn.Sequential(
                nn.Linear(pooled_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, 1)
            )

            self.ndvi_head = nn.Sequential(
                nn.Linear(pooled_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, 1)
            )

            self.species_head = nn.Sequential(
                nn.Linear(pooled_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, n_species)
            )

        def _extract_features(self, x):
            features = self.backbone.forward_features(x)
            if hasattr(self.backbone, 'num_prefix_tokens'):
                cls_token = features[:, 0]
                patch_tokens = features[:, self.backbone.num_prefix_tokens:]
            else:
                cls_token = features[:, 0]
                patch_tokens = features[:, 1:]

            patch_norms = patch_tokens.norm(dim=-1).clamp_min(1e-9)
            saliency_weights = patch_norms / patch_norms.sum(dim=-1, keepdim=True)

            patch_proj = self.proj_layer(patch_tokens)
            cls_proj = self.proj_layer(cls_token)
            avg_pool = patch_proj.mean(dim=1)
            saliency_pool = torch.einsum('bn,bnd->bd', saliency_weights, patch_proj)
            pooled = torch.cat([cls_proj, avg_pool, saliency_pool], dim=1)

            return pooled, patch_proj, saliency_weights

        def forward(self, left_img, center_img, right_img, training=True, beta=0.5):
            """
            Forward pass with logit-space residual gating.

            Args:
                beta: Strength of gate residual (0 = pure variance weights)
            """
            # Extract features
            pooled_left, patches_left, sal_left = self._extract_features(left_img)
            pooled_center, patches_center, sal_center = self._extract_features(center_img)
            pooled_right, patches_right, sal_right = self._extract_features(right_img)

            # Density predictions
            density_left = self.density_head(patches_left)
            density_center = self.density_head(patches_center)
            density_right = self.density_head(patches_right)

            # Token dropout during training
            if training and self.token_dropout > 0:
                B, N, T = density_left.shape
                for density, sal in [(density_left, sal_left), (density_center, sal_center), (density_right, sal_right)]:
                    mask = (torch.rand(B, N, 1, device=density.device) > self.token_dropout).float()
                    density.mul_(mask)

            # Patch predictions
            patch_pred_left = torch.einsum('bn,bnt->bt', sal_left, density_left)
            patch_pred_center = torch.einsum('bn,bnt->bt', sal_center, density_center)
            patch_pred_right = torch.einsum('bn,bnt->bt', sal_right, density_right)

            # Heteroscedastic predictions per stream
            mu_left = self.mean_head(pooled_left)
            mu_center = self.mean_head(pooled_center)
            mu_right = self.mean_head(pooled_right)

            logvar_left = torch.clamp(self.logvar_head(pooled_left), -6, 3)
            logvar_center = torch.clamp(self.logvar_head(pooled_center), -6, 3)
            logvar_right = torch.clamp(self.logvar_head(pooled_right), -6, 3)

            # Combined predictions per stream (mean + patch)
            mu_combined_left = (mu_left + patch_pred_left) / 2
            mu_combined_center = (mu_center + patch_pred_center) / 2
            mu_combined_right = (mu_right + patch_pred_right) / 2

            # Stack for fusion: (B, K, T)
            mu_streams = torch.stack([mu_combined_left, mu_combined_center, mu_combined_right], dim=1)
            logvar_streams = torch.stack([logvar_left, logvar_center, logvar_right], dim=1)

            # === VARIANCE WEIGHTS (proven to work) ===
            logvar_avg = logvar_streams.mean(dim=-1)  # (B, K)
            w_var = torch.exp(-logvar_avg)  # (B, K)
            w_var = w_var / (w_var.sum(dim=-1, keepdim=True) + 1e-6)

            # === GATE LOGITS (residual on log w_var) ===
            gating_input = torch.cat([pooled_left, pooled_center, pooled_right], dim=1)
            gate_logits = self.gating_net(gating_input)  # (B, K)

            # Log w_var as prior in logit space
            log_wvar = torch.log(w_var + 1e-6)  # (B, K)

            # w_final = softmax(log_wvar + beta * gate_logits)
            # When beta=0: w_final = w_var (pure variance)
            # When beta>0: gate can adjust weights
            w_final = F.softmax(log_wvar + beta * gate_logits, dim=-1)

            # Also compute raw gate π for routing loss
            pi_raw = F.softmax(gate_logits, dim=-1)

            # Final prediction
            pred = torch.einsum('bk,bkt->bt', w_final, mu_streams)

            # Auxiliary predictions
            pooled_avg = (pooled_left + pooled_center + pooled_right) / 3
            height_pred = self.height_head(pooled_avg).squeeze(-1)
            ndvi_pred = self.ndvi_head(pooled_avg).squeeze(-1)
            species_logits = self.species_head(pooled_avg)

            return {
                'pred': pred,
                'mu_streams': mu_streams,  # (B, K, T) - raw outputs before softplus
                'logvar_streams': logvar_streams,  # (B, K, T)
                'w_var': w_var,  # (B, K)
                'w_final': w_final,  # (B, K)
                'pi_raw': pi_raw,  # (B, K) - gate's π before blending
                'gate_logits': gate_logits,  # (B, K)
                'density_left': density_left,
                'density_center': density_center,
                'density_right': density_right,
                'height_pred': height_pred,
                'ndvi_pred': ndvi_pred,
                'species_logits': species_logits,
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

    class BiomassDataset(Dataset):
        def __init__(self, df, data_dir, img_size=518, is_train=True,
                     height_mean=0, height_std=1, ndvi_mean=0, ndvi_std=1):
            self.df = df.reset_index(drop=True)
            self.data_dir = Path(data_dir)
            self.img_size = img_size
            self.target_cols = ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]
            self.height_mean, self.height_std = height_mean, height_std
            self.ndvi_mean, self.ndvi_std = ndvi_mean, ndvi_std
            self.mean = np.array([0.485, 0.456, 0.406])
            self.std = np.array([0.229, 0.224, 0.225])
            # V21b FIX: No RandomRotate90 (breaks overlap assumption)
            self.spatial_transforms = A.Compose([
                A.VerticalFlip(p=0.5),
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
                left_crop, right_crop = right_crop[:, ::-1, :].copy(), left_crop[:, ::-1, :].copy()
                center_crop = center_crop[:, ::-1, :].copy()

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

            targets = torch.tensor([row[col] for col in self.target_cols], dtype=torch.float32)
            height_norm = (row["Height_Ave_cm"] - self.height_mean) / (self.height_std + 1e-6)
            ndvi_norm = (row["Pre_GSHH_NDVI"] - self.ndvi_mean) / (self.ndvi_std + 1e-6)

            return {
                "left": process_crop(left_crop),
                "center": process_crop(center_crop),
                "right": process_crop(right_crop),
                "targets": targets,
                "height": torch.tensor(height_norm, dtype=torch.float32),
                "ndvi": torch.tensor(ndvi_norm, dtype=torch.float32),
                "species_idx": torch.tensor(row["species_idx"], dtype=torch.long),
            }

    def collate_fn(batch):
        return {k: torch.stack([b[k] for b in batch]) for k in batch[0].keys()}

    def get_schedule_value(epoch, total_epochs, start, end):
        """Linear schedule from start to end."""
        progress = epoch / max(total_epochs - 1, 1)
        return start + (end - start) * progress

    def metric_aligned_mse(pred, targets, config, eps=1e-6):
        """Metric-aligned MSE loss in log1p space."""
        pred = F.softplus(pred)

        pred_clover, pred_dead, pred_green = pred[:, 0], pred[:, 1], pred[:, 2]
        true_clover, true_dead, true_green = targets[:, 0], targets[:, 1], targets[:, 2]

        pred_gdm = pred_clover + pred_green
        pred_total = pred_clover + pred_dead + pred_green
        true_gdm = true_clover + true_green
        true_total = true_clover + true_dead + true_green

        def log_mse(p, t):
            return F.mse_loss(torch.log1p(p + eps), torch.log1p(t + eps))

        loss = (config["w_clover"] * log_mse(pred_clover, true_clover) +
                config["w_dead"] * log_mse(pred_dead, true_dead) +
                config["w_green"] * log_mse(pred_green, true_green) +
                config["w_gdm"] * log_mse(pred_gdm, true_gdm) +
                config["w_total"] * log_mse(pred_total, true_total))
        return loss

    def compute_responsibilities(pi_raw, mu_streams, logvar_streams, targets, tau=0.5, eps=1e-6):
        """
        Compute responsibilities r = q(z|x,y) using per-expert likelihoods.

        r_k ∝ π_k * N(y; μ_k, σ²_k)

        In log1p metric-aligned space for consistency.

        Args:
            pi_raw: (B, K) gate outputs
            mu_streams: (B, K, T) predictions per stream (before softplus)
            logvar_streams: (B, K, T) log-variances per stream
            targets: (B, T) ground truth
            tau: Temperature for responsibility softmax
        Returns:
            r: (B, K) responsibilities (detached for gate training)
        """
        # Convert to log1p space (metric-aligned)
        y = torch.log1p(targets + eps)  # (B, T)
        mu = torch.log1p(F.softplus(mu_streams) + eps)  # (B, K, T)

        # Variance from logvar
        var = torch.exp(logvar_streams).clamp(eps, 1e3)  # (B, K, T)

        # Gaussian log-likelihood per expert: -0.5 * ((y-μ)²/σ² + log σ²)
        # Sum across targets, average (or sum - doesn't matter after softmax)
        y_expanded = y.unsqueeze(1)  # (B, 1, T)
        log_lik = -0.5 * (((y_expanded - mu) ** 2) / var + logvar_streams)  # (B, K, T)
        log_lik = log_lik.mean(dim=-1)  # (B, K) average across targets

        # Responsibilities: r = softmax(log_π + log_lik)
        log_pi = torch.log(pi_raw + eps)  # (B, K)
        r = F.softmax((log_pi + log_lik) / tau, dim=-1)

        return r.detach()  # Detach for gate training (E-step)

    def routing_distillation_loss(pi_raw, responsibilities, eps=1e-6):
        """
        KL divergence from gate's π to responsibilities r.

        L_route = KL(r || π) = Σ r * log(r/π)

        Since r is detached, this trains the gate to match the posterior.
        """
        return F.kl_div((pi_raw + eps).log(), responsibilities, reduction="batchmean")

    def overlap_consistency_loss(density_left, density_center, density_right, grid_size=37):
        B, N, T = density_left.shape
        density_left_2d = density_left.reshape(B, grid_size, grid_size, T)
        density_center_2d = density_center.reshape(B, grid_size, grid_size, T)
        density_right_2d = density_right.reshape(B, grid_size, grid_size, T)
        half = grid_size // 2
        loss1 = F.mse_loss(density_left_2d[:, :, half:, :], density_center_2d[:, :, :half + 1, :])
        loss2 = F.mse_loss(density_center_2d[:, :, half:, :], density_right_2d[:, :, :half + 1, :])
        return (loss1 + loss2) / 2

    def weighted_r2_score(y_true, y_pred):
        pred = np.clip(y_pred, 0, None)
        true_clover, true_dead, true_green = y_true[:, 0], y_true[:, 1], y_true[:, 2]
        pred_clover, pred_dead, pred_green = pred[:, 0], pred[:, 1], pred[:, 2]

        r2_clover = r2_score(np.log1p(true_clover), np.log1p(pred_clover))
        r2_dead = r2_score(np.log1p(true_dead), np.log1p(pred_dead))
        r2_green = r2_score(np.log1p(true_green), np.log1p(pred_green))
        r2_gdm = r2_score(np.log1p(true_green + true_clover), np.log1p(pred_green + pred_clover))
        r2_total = r2_score(np.log1p(true_green + true_dead + true_clover),
                           np.log1p(pred_green + pred_dead + pred_clover))

        weighted = 0.1*r2_clover + 0.1*r2_dead + 0.1*r2_green + 0.2*r2_gdm + 0.5*r2_total
        return weighted, {"clover": r2_clover, "dead": r2_dead, "green": r2_green, "gdm": r2_gdm, "total": r2_total}

    def train_epoch(model, loader, optimizer, scaler, device, config, epoch, total_epochs, pi_ema):
        model.train()

        # Scheduled parameters
        beta = get_schedule_value(epoch, total_epochs, config["beta_start"], config["beta_end"])
        route_weight = get_schedule_value(epoch, total_epochs, config["route_weight_start"], config["route_weight_end"])

        total_loss = 0
        stats = {"route_acc": 0, "pi_L": 0, "pi_C": 0, "pi_R": 0, "r_L": 0, "r_C": 0, "r_R": 0}
        grid_size = config["img_size"] // config["patch_size"]
        n_batches = 0

        for batch in tqdm(loader, desc=f"Training (β={beta:.2f}, route_w={route_weight:.2f})"):
            left = batch["left"].to(device)
            center = batch["center"].to(device)
            right = batch["right"].to(device)
            targets = batch["targets"].to(device)

            optimizer.zero_grad()

            with autocast():
                outputs = model(left, center, right, training=True, beta=beta)

                # === MAIN LOSS: metric-aligned MSE ===
                L_main = metric_aligned_mse(outputs['pred'], targets, config)

                # === RESPONSIBILITIES (E-step) ===
                r = compute_responsibilities(
                    outputs['pi_raw'],
                    outputs['mu_streams'],
                    outputs['logvar_streams'],
                    targets,
                    tau=config["responsibility_tau"]
                )

                # === ROUTING DISTILLATION (M-step for gate) ===
                L_route = route_weight * routing_distillation_loss(outputs['pi_raw'], r)

                # === EMA BALANCE (gentle global load balance) ===
                pi_batch = outputs['pi_raw'].mean(dim=0)  # (K,)
                pi_ema = config["balance_ema"] * pi_ema + (1 - config["balance_ema"]) * pi_batch.detach()
                uniform = torch.full_like(pi_ema, 1.0 / 3)
                L_balance = config["balance_weight"] * F.kl_div((pi_ema + 1e-6).log(), uniform, reduction="batchmean")

                # === OVERLAP CONSISTENCY ===
                L_overlap = config["lambda_overlap"] * overlap_consistency_loss(
                    outputs['density_left'], outputs['density_center'], outputs['density_right'], grid_size)

                # === AUXILIARY LOSSES ===
                L_aux = (config["lambda_height"] * F.mse_loss(outputs['height_pred'], batch["height"].to(device)) +
                        config["lambda_ndvi"] * F.mse_loss(outputs['ndvi_pred'], batch["ndvi"].to(device)) +
                        config["lambda_species"] * F.cross_entropy(outputs['species_logits'], batch["species_idx"].to(device)))

                loss = L_main + L_route + L_balance + L_overlap + L_aux

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            n_batches += 1

            # Track statistics
            with torch.no_grad():
                pi = outputs['pi_raw']
                stats["pi_L"] += pi[:, 0].mean().item()
                stats["pi_C"] += pi[:, 1].mean().item()
                stats["pi_R"] += pi[:, 2].mean().item()
                stats["r_L"] += r[:, 0].mean().item()
                stats["r_C"] += r[:, 1].mean().item()
                stats["r_R"] += r[:, 2].mean().item()

                # Routing accuracy: does argmax(pi) match argmax(r)?
                route_acc = (pi.argmax(dim=-1) == r.argmax(dim=-1)).float().mean().item()
                stats["route_acc"] += route_acc

        return total_loss / n_batches, {k: v / n_batches for k, v in stats.items()}, pi_ema

    @torch.no_grad()
    def validate(model, loader, device, beta):
        model.eval()
        all_preds, all_targets = [], []
        stats = {"pi_L": 0, "pi_C": 0, "pi_R": 0, "w_L": 0, "w_C": 0, "w_R": 0}
        n_batches = 0

        for batch in tqdm(loader, desc="Validating"):
            left = batch["left"].to(device)
            center = batch["center"].to(device)
            right = batch["right"].to(device)

            with autocast():
                outputs = model(left, center, right, training=False, beta=beta)

            all_preds.append(outputs['pred'].cpu().numpy())
            all_targets.append(batch["targets"].numpy())

            pi = outputs['pi_raw']
            w = outputs['w_final']
            stats["pi_L"] += pi[:, 0].mean().item()
            stats["pi_C"] += pi[:, 1].mean().item()
            stats["pi_R"] += pi[:, 2].mean().item()
            stats["w_L"] += w[:, 0].mean().item()
            stats["w_C"] += w[:, 1].mean().item()
            stats["w_R"] += w[:, 2].mean().item()
            n_batches += 1

        weighted_r2, details = weighted_r2_score(np.vstack(all_targets), np.vstack(all_preds))
        return weighted_r2, details, {k: v / n_batches for k, v in stats.items()}

    # Training loop - V23: Use GroupKFold by date_group
    # This removes "same field trip" leakage while keeping NSW species in all folds
    groups = train_df["date_group"].values
    gkfold = GroupKFold(n_splits=CONFIG["n_folds"])
    fold_results = []
    md5_manifest = {}

    print(f"\n--- V23: Date-Group Cross-Validation ---")
    print(f"Groups: {train_df['date_group'].nunique()} unique date-groups")

    for fold, (train_idx, val_idx) in enumerate(gkfold.split(train_df, groups=groups)):
        print(f"\n{'='*60}\nFOLD {fold}\n{'='*60}")
        train_fold = train_df.iloc[train_idx]
        val_fold = train_df.iloc[val_idx]

        # V23: Log fold date-group distribution
        train_groups = train_fold["date_group"].nunique()
        val_groups = val_fold["date_group"].nunique()
        train_states = train_fold["State"].value_counts().to_dict()
        val_states = val_fold["State"].value_counts().to_dict()
        print(f"  Train: {len(train_fold)} images, {train_groups} date-groups")
        print(f"  Val: {len(val_fold)} images, {val_groups} date-groups")
        print(f"  Train states: {train_states}")
        print(f"  Val states: {val_states}")

        train_loader = DataLoader(
            BiomassDataset(train_fold, data_path, CONFIG["img_size"], True,
                          height_mean, height_std, ndvi_mean, ndvi_std),
            CONFIG["batch_size"], shuffle=True, num_workers=4, pin_memory=True, collate_fn=collate_fn)
        val_loader = DataLoader(
            BiomassDataset(val_fold, data_path, CONFIG["img_size"], False,
                          height_mean, height_std, ndvi_mean, ndvi_std),
            CONFIG["batch_size"], shuffle=False, num_workers=4, pin_memory=True, collate_fn=collate_fn)

        model = DINOv2V23(
            CONFIG["model_name"], n_targets=CONFIG["n_targets"],
            n_species=n_species, n_states=n_states,
            hidden_dim=CONFIG["hidden_dim"], proj_dim=CONFIG["proj_dim"],
            patch_hidden=CONFIG["patch_hidden"], dropout=CONFIG["dropout"],
            token_dropout=CONFIG["token_dropout"], unfreeze_layers=CONFIG["unfreeze_layers"]
        ).to(device)

        optimizer = torch.optim.AdamW(
            model.get_param_groups(CONFIG["backbone_lr"], CONFIG["head_lr"]),
            weight_decay=CONFIG["weight_decay"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, CONFIG["epochs"], eta_min=1e-7)
        scaler = GradScaler()

        # Initialize EMA for π balance
        pi_ema = torch.full((3,), 1/3, device=device)

        best_r2, best_state, patience_counter = -float("inf"), None, 0

        for epoch in range(CONFIG["epochs"]):
            print(f"\nEpoch {epoch+1}/{CONFIG['epochs']}")

            train_loss, train_stats, pi_ema = train_epoch(
                model, train_loader, optimizer, scaler, device, CONFIG, epoch, CONFIG["epochs"], pi_ema)

            beta = get_schedule_value(epoch, CONFIG["epochs"], CONFIG["beta_start"], CONFIG["beta_end"])
            val_r2, val_details, val_stats = validate(model, val_loader, device, beta)
            scheduler.step()

            print(f"Train Loss: {train_loss:.4f}, Val R²: {val_r2:.4f}")
            print(f"  Train π: L={train_stats['pi_L']:.3f}, C={train_stats['pi_C']:.3f}, R={train_stats['pi_R']:.3f}")
            print(f"  Train r: L={train_stats['r_L']:.3f}, C={train_stats['r_C']:.3f}, R={train_stats['r_R']:.3f}")
            print(f"  Route Acc: {train_stats['route_acc']:.3f}")
            print(f"  Val w_final: L={val_stats['w_L']:.3f}, C={val_stats['w_C']:.3f}, R={val_stats['w_R']:.3f}")

            if val_r2 > best_r2:
                best_r2 = val_r2
                main_keys = [k for k in model.state_dict().keys()
                            if not any(x in k for x in ['height_head', 'ndvi_head', 'species_head'])]
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items() if k in main_keys}
                patience_counter = 0
                print(f"  -> New best R²: {best_r2:.4f}")
            else:
                patience_counter += 1
                if patience_counter >= CONFIG["patience"]:
                    print(f"Early stopping at epoch {epoch+1}")
                    break

        if best_state:
            save_path = data_path / f"dinov2_v23_fold{fold}.pth"
            try:
                md5_hash = save_weights_verified(best_state, save_path, vol)
                md5_manifest[f"fold{fold}"] = {"file": f"dinov2_v23_fold{fold}.pth", "md5": md5_hash, "r2": float(best_r2)}
                fold_results.append(best_r2)
            except Exception as e:
                print(f"Fold {fold} save FAILED: {e}")
                fold_results.append(-999)

        del model, optimizer, scheduler
        gc.collect()
        torch.cuda.empty_cache()

    # Save manifest
    manifest_data = {
        "model": "dinov2_v22c_vi_responsibilities",
        "config": CONFIG,
        "fold_results": fold_results,
        "mean_r2": float(np.mean([r for r in fold_results if r > -100])),
        "files": md5_manifest
    }
    with open(data_path / "dinov2_v22c_manifest.json", "w") as f:
        json.dump(manifest_data, f, indent=2)
    vol.commit()

    print("\n" + "=" * 60)
    print("V23 TRAINING COMPLETE - VI/EM RESPONSIBILITIES")
    print("=" * 60)
    print("Key improvements:")
    print("  1. No entropy maximization")
    print("  2. Responsibilities r = softmax(log_π + log_lik)")
    print("  3. Gate trained with KL(π || r.detach())")
    print("  4. EMA-based global balance")
    print("  5. Logit-space residual β")
    print(f"Fold R² scores: {fold_results}")
    print(f"Mean R²: {manifest_data['mean_r2']:.4f}")

    return manifest_data


@app.local_entrypoint()
def main():
    result = train_dinov2_v22c.remote()
    print(f"\nFinal Result: {result}")
