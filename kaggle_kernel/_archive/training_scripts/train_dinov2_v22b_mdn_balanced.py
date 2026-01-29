"""
DINOv2 V22b - MDN with Anti-Collapse Defenses
==============================================
Fixes V22's gate collapse with:

1. DIRICHLET SMOOTHING: Floor under π (eps=0.15)
   π = (1-eps)*softmax(logits/T) + eps/K

2. BATCH-LEVEL BALANCING: KL to uniform over batch mean
   L_balance = KL(π_mean || uniform)

3. TEMPERATURE SCHEDULING: Start soft (T=2.5), decay to T=1.0

4. ENTROPY SCHEDULING: Start strong (0.3), decay to 0.01

5. GATE-VARIANCE BLEND: Residual on proven variance weights
   w = (1-α)*w_var + α*w_gate, α: 0.2 → 0.5

This prevents "always-center" collapse while letting MDN learn useful gating.
"""

import modal
import os

app = modal.App("dinov2-v22b-mdn-balanced")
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
def train_dinov2_v22b():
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
        # V21 losses
        "w_clover": 0.1,
        "w_dead": 0.1,
        "w_green": 0.1,
        "w_gdm": 0.2,
        "w_total": 0.5,
        "lambda_overlap": 0.5,
        "lambda_height": 0.1,
        "lambda_ndvi": 0.05,
        "lambda_species": 0.05,
        "lambda_state": 0.02,
        # V22b: Anti-collapse parameters
        "pi_floor_eps": 0.15,  # Dirichlet smoothing floor
        "temp_start": 2.5,  # Temperature scheduling
        "temp_end": 1.0,
        "entropy_start": 0.3,  # Entropy weight scheduling
        "entropy_end": 0.01,
        "balance_weight": 0.5,  # Batch balance loss weight
        "alpha_start": 0.2,  # Gate-variance blend
        "alpha_end": 0.5,
    }

    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(DATA_DIR)

    print("=" * 60)
    print("DINOv2 V22b - MDN WITH ANTI-COLLAPSE DEFENSES")
    print("=" * 60)
    print("Anti-collapse mechanisms:")
    print(f"  1. Dirichlet smoothing: eps={CONFIG['pi_floor_eps']}")
    print(f"  2. Temperature: {CONFIG['temp_start']} → {CONFIG['temp_end']}")
    print(f"  3. Entropy weight: {CONFIG['entropy_start']} → {CONFIG['entropy_end']}")
    print(f"  4. Batch balance weight: {CONFIG['balance_weight']}")
    print(f"  5. Gate-variance blend α: {CONFIG['alpha_start']} → {CONFIG['alpha_end']}")
    print(f"Device: {device}")

    # Load Data
    raw_df = pd.read_csv(data_path / "train.csv")

    species_encoder = LabelEncoder()
    state_encoder = LabelEncoder()
    species_encoder.fit(raw_df["Species"].unique())
    state_encoder.fit(raw_df["State"].unique())

    n_species = len(species_encoder.classes_)
    n_states = len(state_encoder.classes_)

    img_data = []
    for img_path in raw_df["image_path"].unique():
        img_rows = raw_df[raw_df["image_path"] == img_path]
        first_row = img_rows.iloc[0]
        row_data = {
            "image_path": img_path,
            "State": first_row["State"],
            "Species": first_row["Species"],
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

    height_mean = train_df["Height_Ave_cm"].mean()
    height_std = train_df["Height_Ave_cm"].std()
    ndvi_mean = train_df["Pre_GSHH_NDVI"].mean()
    ndvi_std = train_df["Pre_GSHH_NDVI"].std()

    class DINOv2V22b(nn.Module):
        """
        DINOv2 V22b: MDN with anti-collapse defenses.

        Key: Blends learned gate weights with proven variance weights.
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

            # Gating network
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

            self.state_head = nn.Sequential(
                nn.Linear(pooled_dim, hidden_dim // 4),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 4, n_states)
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

        def forward(self, left_img, center_img, right_img, training=True,
                    temperature=1.0, pi_floor_eps=0.15, alpha=0.3):
            """
            Forward with anti-collapse mechanisms.

            Args:
                temperature: Softmax temperature (higher = softer)
                pi_floor_eps: Dirichlet smoothing floor
                alpha: Blend factor for gate vs variance weights
            """
            # Extract features
            pooled_left, patches_left, sal_left = self._extract_features(left_img)
            pooled_center, patches_center, sal_center = self._extract_features(center_img)
            pooled_right, patches_right, sal_right = self._extract_features(right_img)

            # Density predictions
            density_left = self.density_head(patches_left)
            density_center = self.density_head(patches_center)
            density_right = self.density_head(patches_right)

            # Token dropout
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

            # Combined predictions per stream
            mu_combined_left = (mu_left + patch_pred_left) / 2
            mu_combined_center = (mu_center + patch_pred_center) / 2
            mu_combined_right = (mu_right + patch_pred_right) / 2

            # Stack for fusion
            mu_streams = torch.stack([mu_combined_left, mu_combined_center, mu_combined_right], dim=1)  # (B, 3, 3)
            logvar_streams = torch.stack([logvar_left, logvar_center, logvar_right], dim=1)  # (B, 3, 3)

            # === VARIANCE WEIGHTS (proven to work) ===
            # Average logvar across targets for per-stream weight
            logvar_avg = logvar_streams.mean(dim=-1)  # (B, 3)
            w_var = torch.exp(-logvar_avg)  # (B, 3)
            w_var = w_var / (w_var.sum(dim=-1, keepdim=True) + 1e-6)

            # === GATE WEIGHTS (with anti-collapse) ===
            gating_input = torch.cat([pooled_left, pooled_center, pooled_right], dim=1)
            gating_logits = self.gating_net(gating_input)

            # Temperature-scaled softmax
            pi_raw = F.softmax(gating_logits / temperature, dim=-1)

            # Dirichlet smoothing floor
            pi_gate = (1 - pi_floor_eps) * pi_raw + pi_floor_eps / self.K

            # === BLEND GATE + VARIANCE WEIGHTS ===
            w_final = (1 - alpha) * w_var + alpha * pi_gate
            w_final = w_final / (w_final.sum(dim=-1, keepdim=True) + 1e-6)

            # Final prediction
            pred = torch.einsum('bk,bkt->bt', w_final, mu_streams)

            # Auxiliary predictions
            pooled_avg = (pooled_left + pooled_center + pooled_right) / 3
            height_pred = self.height_head(pooled_avg).squeeze(-1)
            ndvi_pred = self.ndvi_head(pooled_avg).squeeze(-1)
            species_logits = self.species_head(pooled_avg)
            state_logits = self.state_head(pooled_avg)

            return {
                'pred': pred,
                'mu_streams': mu_streams,
                'logvar_streams': logvar_streams,
                'pi_gate': pi_gate,  # For entropy/balance loss
                'pi_raw': pi_raw,  # Before smoothing
                'w_var': w_var,  # Variance weights
                'w_final': w_final,  # Blended weights
                'gating_logits': gating_logits,
                'density_left': density_left,
                'density_center': density_center,
                'density_right': density_right,
                'height_pred': height_pred,
                'ndvi_pred': ndvi_pred,
                'species_logits': species_logits,
                'state_logits': state_logits,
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
                "state_idx": torch.tensor(row["state_idx"], dtype=torch.long),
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

    def entropy_loss(pi, eps=1e-6):
        """Per-sample entropy (higher = more uniform)."""
        return -(pi * torch.log(pi + eps)).sum(dim=-1).mean()

    def batch_balance_loss(pi, eps=1e-6):
        """KL divergence from batch mean to uniform."""
        K = pi.shape[-1]
        pi_mean = pi.mean(dim=0)
        uniform = torch.full_like(pi_mean, 1.0 / K)
        return F.kl_div((pi_mean + eps).log(), uniform, reduction="batchmean")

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

    def train_epoch(model, loader, optimizer, scaler, device, config, epoch, total_epochs):
        model.train()

        # Scheduled parameters
        temperature = get_schedule_value(epoch, total_epochs, config["temp_start"], config["temp_end"])
        entropy_weight = get_schedule_value(epoch, total_epochs, config["entropy_start"], config["entropy_end"])
        alpha = get_schedule_value(epoch, total_epochs, config["alpha_start"], config["alpha_end"])

        total_loss = 0
        pi_stats = {"entropy": 0, "max_pi": 0, "pi_L": 0, "pi_C": 0, "pi_R": 0}
        grid_size = config["img_size"] // config["patch_size"]

        for batch in tqdm(loader, desc=f"Training (T={temperature:.2f}, ent={entropy_weight:.3f}, α={alpha:.2f})"):
            left = batch["left"].to(device)
            center = batch["center"].to(device)
            right = batch["right"].to(device)
            targets = batch["targets"].to(device)

            optimizer.zero_grad()

            with autocast():
                outputs = model(left, center, right, training=True,
                              temperature=temperature,
                              pi_floor_eps=config["pi_floor_eps"],
                              alpha=alpha)

                # Main loss: metric-aligned MSE
                L_main = metric_aligned_mse(outputs['pred'], targets, config)

                # Entropy regularization (maximize = negative loss)
                L_entropy = -entropy_weight * entropy_loss(outputs['pi_gate'])

                # Batch balance loss
                L_balance = config["balance_weight"] * batch_balance_loss(outputs['pi_gate'])

                # Overlap consistency
                L_overlap = config["lambda_overlap"] * overlap_consistency_loss(
                    outputs['density_left'], outputs['density_center'], outputs['density_right'], grid_size)

                # Auxiliary losses
                L_aux = (config["lambda_height"] * F.mse_loss(outputs['height_pred'], batch["height"].to(device)) +
                        config["lambda_ndvi"] * F.mse_loss(outputs['ndvi_pred'], batch["ndvi"].to(device)) +
                        config["lambda_species"] * F.cross_entropy(outputs['species_logits'], batch["species_idx"].to(device)) +
                        config["lambda_state"] * F.cross_entropy(outputs['state_logits'], batch["state_idx"].to(device)))

                loss = L_main + L_entropy + L_balance + L_overlap + L_aux

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()

            # Track π statistics
            with torch.no_grad():
                pi = outputs['pi_gate']
                pi_stats["entropy"] += -(pi * torch.log(pi + 1e-6)).sum(dim=-1).mean().item()
                pi_stats["max_pi"] += pi.max(dim=-1)[0].mean().item()
                pi_stats["pi_L"] += pi[:, 0].mean().item()
                pi_stats["pi_C"] += pi[:, 1].mean().item()
                pi_stats["pi_R"] += pi[:, 2].mean().item()

        n = len(loader)
        return total_loss / n, {k: v / n for k, v in pi_stats.items()}

    @torch.no_grad()
    def validate(model, loader, device, temperature, alpha, pi_floor_eps):
        model.eval()
        all_preds, all_targets = [], []
        pi_stats = {"pi_L": 0, "pi_C": 0, "pi_R": 0, "entropy": 0}

        for batch in tqdm(loader, desc="Validating"):
            left = batch["left"].to(device)
            center = batch["center"].to(device)
            right = batch["right"].to(device)

            with autocast():
                outputs = model(left, center, right, training=False,
                              temperature=temperature, pi_floor_eps=pi_floor_eps, alpha=alpha)

            all_preds.append(outputs['pred'].cpu().numpy())
            all_targets.append(batch["targets"].numpy())

            pi = outputs['pi_gate']
            pi_stats["pi_L"] += pi[:, 0].mean().item()
            pi_stats["pi_C"] += pi[:, 1].mean().item()
            pi_stats["pi_R"] += pi[:, 2].mean().item()
            pi_stats["entropy"] += -(pi * torch.log(pi + 1e-6)).sum(dim=-1).mean().item()

        n = len(loader)
        weighted_r2, details = weighted_r2_score(np.vstack(all_targets), np.vstack(all_preds))
        return weighted_r2, details, {k: v / n for k, v in pi_stats.items()}

    # Training loop
    kfold = KFold(n_splits=CONFIG["n_folds"], shuffle=True, random_state=CONFIG["seed"])
    fold_results = []
    md5_manifest = {}

    for fold, (train_idx, val_idx) in enumerate(kfold.split(train_df)):
        print(f"\n{'='*60}\nFOLD {fold}\n{'='*60}")
        train_fold = train_df.iloc[train_idx]
        val_fold = train_df.iloc[val_idx]

        train_loader = DataLoader(
            BiomassDataset(train_fold, data_path, CONFIG["img_size"], True,
                          height_mean, height_std, ndvi_mean, ndvi_std),
            CONFIG["batch_size"], shuffle=True, num_workers=4, pin_memory=True, collate_fn=collate_fn)
        val_loader = DataLoader(
            BiomassDataset(val_fold, data_path, CONFIG["img_size"], False,
                          height_mean, height_std, ndvi_mean, ndvi_std),
            CONFIG["batch_size"], shuffle=False, num_workers=4, pin_memory=True, collate_fn=collate_fn)

        model = DINOv2V22b(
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

        best_r2, best_state, patience_counter = -float("inf"), None, 0

        for epoch in range(CONFIG["epochs"]):
            print(f"\nEpoch {epoch+1}/{CONFIG['epochs']}")

            train_loss, train_pi = train_epoch(
                model, train_loader, optimizer, scaler, device, CONFIG, epoch, CONFIG["epochs"])

            # Get scheduled values for validation
            temperature = get_schedule_value(epoch, CONFIG["epochs"], CONFIG["temp_start"], CONFIG["temp_end"])
            alpha = get_schedule_value(epoch, CONFIG["epochs"], CONFIG["alpha_start"], CONFIG["alpha_end"])

            val_r2, val_details, val_pi = validate(
                model, val_loader, device, temperature, alpha, CONFIG["pi_floor_eps"])
            scheduler.step()

            print(f"Train Loss: {train_loss:.4f}, Val R²: {val_r2:.4f}")
            print(f"  Train π: L={train_pi['pi_L']:.3f}, C={train_pi['pi_C']:.3f}, R={train_pi['pi_R']:.3f}, H={train_pi['entropy']:.3f}")
            print(f"  Val π: L={val_pi['pi_L']:.3f}, C={val_pi['pi_C']:.3f}, R={val_pi['pi_R']:.3f}, H={val_pi['entropy']:.3f}")
            print(f"  Val: {val_details}")

            if val_r2 > best_r2:
                best_r2 = val_r2
                main_keys = [k for k in model.state_dict().keys()
                            if not any(x in k for x in ['height_head', 'ndvi_head', 'species_head', 'state_head'])]
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items() if k in main_keys}
                patience_counter = 0
                print(f"  -> New best R²: {best_r2:.4f}")
            else:
                patience_counter += 1
                if patience_counter >= CONFIG["patience"]:
                    print(f"Early stopping at epoch {epoch+1}")
                    break

        if best_state:
            save_path = data_path / f"dinov2_v22b_fold{fold}.pth"
            try:
                md5_hash = save_weights_verified(best_state, save_path, vol)
                md5_manifest[f"fold{fold}"] = {"file": f"dinov2_v22b_fold{fold}.pth", "md5": md5_hash, "r2": float(best_r2)}
                fold_results.append(best_r2)
            except Exception as e:
                print(f"Fold {fold} save FAILED: {e}")
                fold_results.append(-999)

        del model, optimizer, scheduler
        gc.collect()
        torch.cuda.empty_cache()

    # Save manifest
    manifest_data = {
        "model": "dinov2_v22b_mdn_balanced",
        "config": CONFIG,
        "fold_results": fold_results,
        "mean_r2": float(np.mean([r for r in fold_results if r > -100])),
        "files": md5_manifest
    }
    with open(data_path / "dinov2_v22b_manifest.json", "w") as f:
        json.dump(manifest_data, f, indent=2)
    vol.commit()

    print("\n" + "=" * 60)
    print("V22b TRAINING COMPLETE - MDN WITH ANTI-COLLAPSE")
    print("=" * 60)
    print(f"Fold R² scores: {fold_results}")
    print(f"Mean R²: {manifest_data['mean_r2']:.4f}")

    return manifest_data


@app.local_entrypoint()
def main():
    result = train_dinov2_v22b.remote()
    print(f"\nFinal Result: {result}")
