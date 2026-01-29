"""
DINOv2 V22 - MDN-Style Mixture Fusion
=====================================
Based on V21, adding:

1. MDN (Mixture Density Network) FUSION:
   - Replace variance-weighted fusion with proper mixture model
   - For each stream k, predict μ_k and σ_k² (same as before)
   - Add gating network to predict mixture weights π_k = softmax(g_k)
   - Train with mixture NLL: -log(Σ π_k * N(y; μ_k, σ_k²))
   - This is a STRICT GENERALIZATION of variance-weighted fusion

2. ENTROPY REGULARIZATION:
   - Add entropy regularization on π to prevent gating collapse
   - Encourages model to use all views unless one is clearly better

3. SOFT GATING (temperature):
   - Use temperature in softmax to control gating sharpness
   - Higher temp = softer gating = more variance-weighted-like
   - Lower temp = sharper gating = winner-take-all

This addresses the "bad view" problem more principally than variance-weighting.
"""

import modal
import os

app = modal.App("dinov2-v22-mdn-fusion")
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
def train_dinov2_v22():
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
        # V21 losses kept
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
        # V22: MDN-specific parameters
        "mdn_temperature": 1.0,  # Softmax temperature for gating
        "entropy_weight": 0.01,  # Entropy regularization weight
    }

    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(DATA_DIR)

    print("=" * 60)
    print("DINOv2 V22 - MDN-STYLE MIXTURE FUSION")
    print("=" * 60)
    print("Key changes from V21:")
    print("  1. MDN mixture fusion with learnable gating π_k")
    print("  2. Mixture NLL loss: -log(Σ π_k * N(y; μ_k, σ_k²))")
    print("  3. Entropy regularization on π to prevent collapse")
    print(f"  Temperature: {CONFIG['mdn_temperature']}")
    print(f"  Entropy weight: {CONFIG['entropy_weight']}")
    print(f"Config: {CONFIG}")
    print(f"Device: {device}")

    # Load Data
    raw_df = pd.read_csv(data_path / "train.csv")

    species_encoder = LabelEncoder()
    state_encoder = LabelEncoder()
    species_encoder.fit(raw_df["Species"].unique())
    state_encoder.fit(raw_df["State"].unique())

    n_species = len(species_encoder.classes_)
    n_states = len(state_encoder.classes_)
    print(f"Species classes: {n_species}")
    print(f"State classes: {n_states}")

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

    class DINOv2V22(nn.Module):
        """
        DINOv2 V22: MDN-Style Mixture Fusion

        Key difference from V21:
        - Instead of deterministic variance-weighted fusion
        - Use proper mixture model with learnable gating weights
        - Train with mixture NLL
        """
        def __init__(self, model_name, n_targets=3, n_species=15, n_states=4,
                     hidden_dim=512, proj_dim=256, patch_hidden=128,
                     dropout=0.1, token_dropout=0.3, unfreeze_layers=4,
                     temperature=1.0):
            super().__init__()

            print(f"Loading DINOv2 from timm: {model_name}...")
            self.backbone = timm.create_model(model_name, pretrained=True, num_classes=0)
            self.embed_dim = self.backbone.embed_dim
            self.n_targets = n_targets
            self.token_dropout = token_dropout
            self.temperature = temperature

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

            # SHARED density head (per-patch)
            self.density_head = nn.Sequential(
                nn.Linear(proj_dim, patch_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(patch_hidden, n_targets),
                nn.Softplus()
            )

            # Pooled dim: CLS + avg + saliency = 3 * proj_dim
            pooled_dim = proj_dim * 3

            # SHARED heteroscedastic heads (predict μ and logvar for each stream)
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

            # V22: Gating network for mixture weights
            # Takes all 3 pooled features and outputs logits for 3 streams
            # This learns "which view is most reliable"
            self.gating_net = nn.Sequential(
                nn.Linear(pooled_dim * 3, hidden_dim),  # Concat all 3 streams
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 3)  # 3 streams
            )

            # Auxiliary heads (unchanged from V21)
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
            """Extract features with norm-based saliency."""
            features = self.backbone.forward_features(x)

            if hasattr(self.backbone, 'num_prefix_tokens'):
                cls_token = features[:, 0]
                patch_tokens = features[:, self.backbone.num_prefix_tokens:]
            else:
                cls_token = features[:, 0]
                patch_tokens = features[:, 1:]

            patch_norms = patch_tokens.norm(dim=-1)
            patch_norms = patch_norms.clamp_min(1e-9)
            saliency_weights = patch_norms / patch_norms.sum(dim=-1, keepdim=True)

            patch_proj = self.proj_layer(patch_tokens)
            cls_proj = self.proj_layer(cls_token)

            avg_pool = patch_proj.mean(dim=1)
            saliency_pool = torch.einsum('bn,bnd->bd', saliency_weights, patch_proj)

            pooled = torch.cat([cls_proj, avg_pool, saliency_pool], dim=1)

            return pooled, patch_proj, saliency_weights

        def forward(self, left_img, center_img, right_img, training=True):
            """
            Forward pass with MDN mixture fusion.

            Returns:
                - pred: Final mixture mean prediction (B, 3)
                - mu_streams: Per-stream means [(B, 3), (B, 3), (B, 3)]
                - logvar_streams: Per-stream logvars [(B, 3), (B, 3), (B, 3)]
                - pi: Mixture weights (B, 3) - one per stream
                - density_*: Per-patch densities for overlap consistency
            """
            # Extract features
            pooled_left, patches_left, saliency_left = self._extract_features(left_img)
            pooled_center, patches_center, saliency_center = self._extract_features(center_img)
            pooled_right, patches_right, saliency_right = self._extract_features(right_img)

            # Per-patch density (for overlap consistency)
            density_left_raw = self.density_head(patches_left)
            density_center_raw = self.density_head(patches_center)
            density_right_raw = self.density_head(patches_right)

            # Token dropout for patch predictions
            if training and self.token_dropout > 0:
                B, N, T = density_left_raw.shape
                mask_left = (torch.rand(B, N, 1, device=density_left_raw.device) > self.token_dropout).float()
                mask_center = (torch.rand(B, N, 1, device=density_center_raw.device) > self.token_dropout).float()
                mask_right = (torch.rand(B, N, 1, device=density_right_raw.device) > self.token_dropout).float()

                density_left = density_left_raw * mask_left
                density_center = density_center_raw * mask_center
                density_right = density_right_raw * mask_right

                sal_left = saliency_left * mask_left.squeeze(-1)
                sal_left = sal_left / (sal_left.sum(dim=1, keepdim=True) + 1e-6)
                sal_center = saliency_center * mask_center.squeeze(-1)
                sal_center = sal_center / (sal_center.sum(dim=1, keepdim=True) + 1e-6)
                sal_right = saliency_right * mask_right.squeeze(-1)
                sal_right = sal_right / (sal_right.sum(dim=1, keepdim=True) + 1e-6)
            else:
                density_left = density_left_raw
                density_center = density_center_raw
                density_right = density_right_raw
                sal_left, sal_center, sal_right = saliency_left, saliency_center, saliency_right

            # Patch predictions
            patch_pred_left = torch.einsum('bn,bnt->bt', sal_left, density_left)
            patch_pred_center = torch.einsum('bn,bnt->bt', sal_center, density_center)
            patch_pred_right = torch.einsum('bn,bnt->bt', sal_right, density_right)

            # Per-stream heteroscedastic predictions
            mu_left = self.mean_head(pooled_left)
            mu_center = self.mean_head(pooled_center)
            mu_right = self.mean_head(pooled_right)

            logvar_left = torch.clamp(self.logvar_head(pooled_left), -6, 3)
            logvar_center = torch.clamp(self.logvar_head(pooled_center), -6, 3)
            logvar_right = torch.clamp(self.logvar_head(pooled_right), -6, 3)

            # Combine mean head + patch head for each stream
            mu_combined_left = (mu_left + patch_pred_left) / 2
            mu_combined_center = (mu_center + patch_pred_center) / 2
            mu_combined_right = (mu_right + patch_pred_right) / 2

            # V22: Gating network for mixture weights
            # Concatenate all pooled features
            gating_input = torch.cat([pooled_left, pooled_center, pooled_right], dim=1)
            gating_logits = self.gating_net(gating_input)  # (B, 3)

            # Apply temperature-scaled softmax for mixture weights
            pi = F.softmax(gating_logits / self.temperature, dim=-1)  # (B, 3)

            # Stack for convenience
            mu_streams = torch.stack([mu_combined_left, mu_combined_center, mu_combined_right], dim=1)  # (B, 3, 3)
            logvar_streams = torch.stack([logvar_left, logvar_center, logvar_right], dim=1)  # (B, 3, 3)

            # Mixture mean prediction (for inference)
            # pred = Σ π_k * μ_k
            pred = torch.einsum('bk,bkt->bt', pi, mu_streams)  # (B, 3)

            # Auxiliary predictions
            pooled_avg = (pooled_left + pooled_center + pooled_right) / 3
            height_pred = self.height_head(pooled_avg).squeeze(-1)
            ndvi_pred = self.ndvi_head(pooled_avg).squeeze(-1)
            species_logits = self.species_head(pooled_avg)
            state_logits = self.state_head(pooled_avg)

            return {
                'pred': pred,  # Mixture mean
                'mu_streams': mu_streams,  # (B, 3, 3) - 3 streams, 3 targets each
                'logvar_streams': logvar_streams,  # (B, 3, 3)
                'pi': pi,  # (B, 3) mixture weights
                'gating_logits': gating_logits,  # For entropy regularization
                # For overlap consistency
                'density_left': density_left_raw,
                'density_center': density_center_raw,
                'density_right': density_right_raw,
                # Auxiliary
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

    class BiomassDatasetV21(Dataset):
        """Dataset with auxiliary targets."""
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

            height_norm = (row["Height_Ave_cm"] - self.height_mean) / (self.height_std + 1e-6)
            ndvi_norm = (row["Pre_GSHH_NDVI"] - self.ndvi_mean) / (self.ndvi_std + 1e-6)

            return {
                "left": left_tensor,
                "center": center_tensor,
                "right": right_tensor,
                "targets": targets,
                "height": torch.tensor(height_norm, dtype=torch.float32),
                "ndvi": torch.tensor(ndvi_norm, dtype=torch.float32),
                "species_idx": torch.tensor(row["species_idx"], dtype=torch.long),
                "state_idx": torch.tensor(row["state_idx"], dtype=torch.long),
            }

    def collate_fn(batch):
        return {
            "left": torch.stack([b["left"] for b in batch]),
            "center": torch.stack([b["center"] for b in batch]),
            "right": torch.stack([b["right"] for b in batch]),
            "targets": torch.stack([b["targets"] for b in batch]),
            "height": torch.stack([b["height"] for b in batch]),
            "ndvi": torch.stack([b["ndvi"] for b in batch]),
            "species_idx": torch.stack([b["species_idx"] for b in batch]),
            "state_idx": torch.stack([b["state_idx"] for b in batch]),
        }

    def mixture_nll_loss(mu_streams, logvar_streams, pi, targets, config, eps=1e-6):
        """
        V22: Mixture Density Network loss.

        Mixture NLL: -log(Σ_k π_k * N(y; μ_k, σ_k²))

        Also computes on derived targets (GDM, Total) for metric alignment.

        Args:
            mu_streams: (B, K, T) - K streams, T targets
            logvar_streams: (B, K, T)
            pi: (B, K) - mixture weights
            targets: (B, T) - ground truth
        """
        B, K, T = mu_streams.shape  # K=3 streams, T=3 targets

        # Ensure predictions are positive
        mu_streams = F.softplus(mu_streams)

        # Expand for broadcasting
        targets_exp = targets.unsqueeze(1)  # (B, 1, T)

        # Log in log1p space (for metric alignment)
        log_mu = torch.log1p(mu_streams + eps)  # (B, K, T)
        log_y = torch.log1p(targets_exp + eps)  # (B, 1, T)

        # Gaussian log-likelihood in log1p space
        # log N(y; μ, σ²) = -0.5 * (logvar + (y-μ)²/σ²)
        var = torch.exp(logvar_streams)  # (B, K, T)
        diff_sq = (log_y - log_mu) ** 2  # (B, K, T)
        log_likelihood = -0.5 * (logvar_streams + diff_sq / (var + eps))  # (B, K, T)

        # Sum over targets to get per-stream log-likelihood
        log_likelihood_per_stream = log_likelihood.sum(dim=-1)  # (B, K)

        # Add log mixture weights
        log_pi = torch.log(pi + eps)  # (B, K)
        log_weighted = log_pi + log_likelihood_per_stream  # (B, K)

        # Log-sum-exp for mixture
        mixture_log_likelihood = torch.logsumexp(log_weighted, dim=-1)  # (B,)

        # NLL loss
        base_nll = -mixture_log_likelihood.mean()

        # Also compute derived target losses for metric alignment
        # Mixture mean for each target
        pred = torch.einsum('bk,bkt->bt', pi, mu_streams)  # (B, T)

        pred_clover = pred[:, 0]
        pred_dead = pred[:, 1]
        pred_green = pred[:, 2]
        pred_gdm = pred_clover + pred_green
        pred_total = pred_clover + pred_dead + pred_green

        true_clover = targets[:, 0]
        true_dead = targets[:, 1]
        true_green = targets[:, 2]
        true_gdm = true_clover + true_green
        true_total = true_clover + true_dead + true_green

        def log_mse(pred, true):
            return F.mse_loss(torch.log1p(pred + eps), torch.log1p(true + eps))

        L_gdm = log_mse(pred_gdm, true_gdm)
        L_total = log_mse(pred_total, true_total)

        # Combined loss with metric alignment
        # NLL already captures individual targets, add derived targets
        loss = base_nll + config["w_gdm"] * L_gdm + config["w_total"] * L_total

        return loss, {
            "nll": base_nll.item(),
            "L_gdm": L_gdm.item(),
            "L_total": L_total.item(),
        }

    def entropy_regularization(pi, eps=1e-6):
        """
        Entropy regularization to prevent gating collapse.

        Maximize entropy = encourage uniform distribution when appropriate.
        H(π) = -Σ π log π
        """
        entropy = -(pi * torch.log(pi + eps)).sum(dim=-1).mean()
        return entropy

    def overlap_consistency_loss(density_left, density_center, density_right, grid_size=37):
        """V21: Self-supervised overlap consistency loss."""
        B, N, T = density_left.shape
        density_left_2d = density_left.reshape(B, grid_size, grid_size, T)
        density_center_2d = density_center.reshape(B, grid_size, grid_size, T)
        density_right_2d = density_right.reshape(B, grid_size, grid_size, T)

        half = grid_size // 2

        left_right_half = density_left_2d[:, :, half:, :]
        center_left_half = density_center_2d[:, :, :half + 1, :]
        center_right_half = density_center_2d[:, :, half:, :]
        right_left_half = density_right_2d[:, :, :half + 1, :]

        loss_overlap1 = F.mse_loss(left_right_half, center_left_half)
        loss_overlap2 = F.mse_loss(center_right_half, right_left_half)

        return (loss_overlap1 + loss_overlap2) / 2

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
        loss_components = {"mdn": 0, "entropy": 0, "overlap": 0, "aux": 0}
        mdn_details_sum = {"nll": 0, "L_gdm": 0, "L_total": 0}
        pi_stats = {"mean_entropy": 0, "max_pi_mean": 0}

        grid_size = config["img_size"] // config["patch_size"]

        for batch in tqdm(loader, desc="Training"):
            left = batch["left"].to(device)
            center = batch["center"].to(device)
            right = batch["right"].to(device)
            targets = batch["targets"].to(device)
            height_target = batch["height"].to(device)
            ndvi_target = batch["ndvi"].to(device)
            species_target = batch["species_idx"].to(device)
            state_target = batch["state_idx"].to(device)

            optimizer.zero_grad()

            with autocast():
                outputs = model(left, center, right, training=True)

                # V22: MDN mixture loss
                L_mdn, mdn_details = mixture_nll_loss(
                    outputs['mu_streams'],
                    outputs['logvar_streams'],
                    outputs['pi'],
                    targets,
                    config
                )

                # V22: Entropy regularization (maximize entropy = negative loss)
                H = entropy_regularization(outputs['pi'])
                L_entropy = -config["entropy_weight"] * H  # Negative because we maximize entropy

                # V21: Overlap consistency loss
                L_overlap = overlap_consistency_loss(
                    outputs['density_left'],
                    outputs['density_center'],
                    outputs['density_right'],
                    grid_size=grid_size
                )

                # Auxiliary losses
                L_height = F.mse_loss(outputs['height_pred'], height_target)
                L_ndvi = F.mse_loss(outputs['ndvi_pred'], ndvi_target)
                L_species = F.cross_entropy(outputs['species_logits'], species_target)
                L_state = F.cross_entropy(outputs['state_logits'], state_target)
                L_aux = (config["lambda_height"] * L_height +
                        config["lambda_ndvi"] * L_ndvi +
                        config["lambda_species"] * L_species +
                        config["lambda_state"] * L_state)

                # Combined loss
                loss = L_mdn + L_entropy + config["lambda_overlap"] * L_overlap + L_aux

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            loss_components["mdn"] += L_mdn.item()
            loss_components["entropy"] += L_entropy.item()
            loss_components["overlap"] += L_overlap.item()
            loss_components["aux"] += L_aux.item()

            for k, v in mdn_details.items():
                mdn_details_sum[k] += v

            # Track π statistics
            with torch.no_grad():
                pi = outputs['pi']
                pi_entropy = -(pi * torch.log(pi + 1e-6)).sum(dim=-1).mean()
                pi_stats["mean_entropy"] += pi_entropy.item()
                pi_stats["max_pi_mean"] += pi.max(dim=-1)[0].mean().item()

        n = len(loader)
        return (total_loss / n,
                {k: v / n for k, v in loss_components.items()},
                {k: v / n for k, v in mdn_details_sum.items()},
                {k: v / n for k, v in pi_stats.items()})

    @torch.no_grad()
    def validate(model, loader, device):
        model.eval()
        all_preds, all_targets = [], []
        all_pi = []

        for batch in tqdm(loader, desc="Validating"):
            left = batch["left"].to(device)
            center = batch["center"].to(device)
            right = batch["right"].to(device)
            with autocast():
                outputs = model(left, center, right, training=False)
            all_preds.append(outputs['pred'].cpu().numpy())
            all_targets.append(batch["targets"].numpy())
            all_pi.append(outputs['pi'].cpu().numpy())

        # Compute gating statistics
        all_pi = np.vstack(all_pi)
        pi_stats = {
            "pi_left": all_pi[:, 0].mean(),
            "pi_center": all_pi[:, 1].mean(),
            "pi_right": all_pi[:, 2].mean(),
            "pi_entropy": -(all_pi * np.log(all_pi + 1e-6)).sum(axis=-1).mean()
        }

        weighted_r2, details = weighted_r2_score(np.vstack(all_targets), np.vstack(all_preds))
        return weighted_r2, details, pi_stats

    # Training loop
    kfold = KFold(n_splits=CONFIG["n_folds"], shuffle=True, random_state=CONFIG["seed"])
    fold_results = []
    md5_manifest = {}

    for fold, (train_idx, val_idx) in enumerate(kfold.split(train_df)):
        print(f"\n{'='*60}\nFOLD {fold}\n{'='*60}")
        train_fold = train_df.iloc[train_idx]
        val_fold = train_df.iloc[val_idx]

        train_loader = DataLoader(
            BiomassDatasetV21(train_fold, data_path, CONFIG["img_size"], True,
                             height_mean, height_std, ndvi_mean, ndvi_std),
            CONFIG["batch_size"], shuffle=True, num_workers=4, pin_memory=True,
            collate_fn=collate_fn
        )
        val_loader = DataLoader(
            BiomassDatasetV21(val_fold, data_path, CONFIG["img_size"], False,
                             height_mean, height_std, ndvi_mean, ndvi_std),
            CONFIG["batch_size"], shuffle=False, num_workers=4, pin_memory=True,
            collate_fn=collate_fn
        )

        model = DINOv2V22(
            CONFIG["model_name"],
            n_targets=CONFIG["n_targets"],
            n_species=n_species,
            n_states=n_states,
            hidden_dim=CONFIG["hidden_dim"],
            proj_dim=CONFIG["proj_dim"],
            patch_hidden=CONFIG["patch_hidden"],
            dropout=CONFIG["dropout"],
            token_dropout=CONFIG["token_dropout"],
            unfreeze_layers=CONFIG["unfreeze_layers"],
            temperature=CONFIG["mdn_temperature"],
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
            train_loss, loss_breakdown, mdn_breakdown, pi_stats = train_epoch(
                model, train_loader, optimizer, scaler, device, CONFIG
            )
            val_r2, val_details, val_pi_stats = validate(model, val_loader, device)
            scheduler.step()

            print(f"Train Loss: {train_loss:.4f}, Val R²: {val_r2:.4f}")
            print(f"  Loss: mdn={loss_breakdown['mdn']:.4f}, entropy={loss_breakdown['entropy']:.4f}, "
                  f"overlap={loss_breakdown['overlap']:.4f}, aux={loss_breakdown['aux']:.4f}")
            print(f"  MDN: nll={mdn_breakdown['nll']:.4f}, L_gdm={mdn_breakdown['L_gdm']:.4f}, L_total={mdn_breakdown['L_total']:.4f}")
            print(f"  Train π: entropy={pi_stats['mean_entropy']:.3f}, max_pi={pi_stats['max_pi_mean']:.3f}")
            print(f"  Val π: L={val_pi_stats['pi_left']:.3f}, C={val_pi_stats['pi_center']:.3f}, R={val_pi_stats['pi_right']:.3f}, H={val_pi_stats['pi_entropy']:.3f}")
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
            save_path = data_path / f"dinov2_v22_fold{fold}.pth"
            try:
                md5_hash = save_weights_verified(best_state, save_path, vol)
                md5_manifest[f"fold{fold}"] = {
                    "file": f"dinov2_v22_fold{fold}.pth",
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
    manifest_path = data_path / "dinov2_v22_manifest.json"
    manifest_data = {
        "model": "dinov2_v22_mdn_fusion",
        "config": CONFIG,
        "fold_results": fold_results,
        "mean_r2": float(np.mean([r for r in fold_results if r > -100])),
        "files": md5_manifest
    }
    with open(manifest_path, "w") as f:
        json.dump(manifest_data, f, indent=2)
    vol.commit()

    print("\n" + "=" * 60)
    print("V22 TRAINING COMPLETE - MDN MIXTURE FUSION")
    print("=" * 60)
    print("Key changes from V21:")
    print("  1. MDN mixture fusion with learnable gating π_k")
    print("  2. Mixture NLL loss in log1p space")
    print("  3. Entropy regularization to prevent collapse")
    print(f"Fold R² scores: {fold_results}")
    print(f"Mean R²: {manifest_data['mean_r2']:.4f}")
    print(f"Files: {list(md5_manifest.keys())}")

    return manifest_data


@app.local_entrypoint()
def main():
    result = train_dinov2_v22.remote()
    print(f"\nFinal Result: {result}")
