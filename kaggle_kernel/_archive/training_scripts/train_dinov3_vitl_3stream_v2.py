"""
DINOv3 ViT-L 3-Stream for Biomass Estimation
=============================================
Key differences from DINOv2 V17:

1. Model: facebook/dinov3-vitl16-pretrain-lvd1689m (300M params)
   - Patch size 16 (vs DINOv2's 14)
   - 4 register tokens (skip 5 tokens total: 1 CLS + 4 registers)
   - RoPE position embeddings (resolution flexible)

2. Image size: 576x576 (divisible by 16)
   - Gives 36x36 = 1296 patches (close to DINOv2's 37x37 = 1369 at 518)

3. Conservative fine-tuning:
   - Unfreeze only 2 layers (vs 4 in V17) - DINOv3 dense features are high-quality
   - Lower backbone LR: 5e-6 (vs 1e-5)
   - Gram anchoring already preserves patch-level feature quality

4. Leverage dense features:
   - DINOv3 excels at dense prediction (+6 mIoU over DINOv2 on segmentation)
   - Patch-level predictions should benefit more

References:
- HuggingFace: https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m
- Paper: https://arxiv.org/abs/2508.10104
"""

import modal
import os

app = modal.App("dinov3-vitl-3stream-v2")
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
    timeout=21600,  # 6 hours
    volumes={DATA_DIR: vol},
    secrets=[hf_secret]
)
def train_dinov3_vitl_3stream_v2():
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

    # CONFIG - V2: Match DINOv2 V17 hyperparameters for fair comparison
    CONFIG = {
        "seed": 42,
        "n_folds": 5,
        "epochs": 15,
        "batch_size": 4,
        # V2 CHANGE: Match V17's backbone LR (was 5e-6)
        "backbone_lr": 1e-5,  # Same as DINOv2 V17
        "head_lr": 1e-3,
        "weight_decay": 1e-5,
        # 576 = 36 patches per side (divisible by 16)
        # 36x36 = 1296 patches, close to DINOv2's 37x37 = 1369
        "img_size": 576,
        "patience": 10,
        "n_targets": 3,
        "hidden_dim": 512,
        "proj_dim": 256,
        "patch_hidden": 128,
        "dropout": 0.1,
        "token_dropout": 0.3,
        # V2 CHANGE: Match V17's 4 layers (was 2)
        "unfreeze_layers": 4,  # Same as DINOv2 V17
        "sigma_penalty": 0.01,
        "saliency_temp": 0.1,
        "model_name": "facebook/dinov3-vitl16-pretrain-lvd1689m",
        # DINOv3 specifics
        "num_register_tokens": 4,  # DINOv3 has 4 register tokens
        "patch_size": 16,  # DINOv3 ViT-L uses patch size 16
    }

    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(DATA_DIR)

    print("=" * 60)
    print("DINOv3 ViT-L 3-STREAM V2 (V17-MATCHED HYPERPARAMS)")
    print("=" * 60)
    print("V2 Changes from V1:")
    print("  - backbone_lr: 5e-6 -> 1e-5 (match V17)")
    print("  - unfreeze_layers: 2 -> 4 (match V17)")
    print("Key adaptations for DINOv3:")
    print(f"  - Model: {CONFIG['model_name']} (300M params)")
    print(f"  - Patch size: {CONFIG['patch_size']} (vs DINOv2's 14)")
    print(f"  - Image size: {CONFIG['img_size']}x{CONFIG['img_size']}")
    num_patches = (CONFIG['img_size'] // CONFIG['patch_size']) ** 2
    print(f"  - Patches: {CONFIG['img_size']//CONFIG['patch_size']}x{CONFIG['img_size']//CONFIG['patch_size']} = {num_patches}")
    print(f"  - Register tokens: {CONFIG['num_register_tokens']} (skip {1 + CONFIG['num_register_tokens']} tokens)")
    print(f"  - Unfreeze layers: {CONFIG['unfreeze_layers']} (conservative, DINOv3 has Gram anchoring)")
    print(f"  - Backbone LR: {CONFIG['backbone_lr']} (lower than V17's 1e-5)")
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

    class DINOv3ThreeStream(nn.Module):
        """
        DINOv3 ViT-L 3-stream for biomass estimation.

        Key differences from DINOv2 V17:
        - Uses transformers AutoModel (not timm)
        - Skips 5 tokens (1 CLS + 4 register tokens)
        - Optimized for DINOv3's high-quality dense features
        """
        def __init__(self, model_name, n_targets=3, hidden_dim=512, proj_dim=256,
                     patch_hidden=128, dropout=0.1, token_dropout=0.3,
                     unfreeze_layers=2, saliency_temp=0.1, num_register_tokens=4):
            super().__init__()

            print(f"Loading DINOv3 from {model_name}...")
            self.backbone = AutoModel.from_pretrained(
                model_name,
                torch_dtype=torch.float32,
            )
            self.embed_dim = self.backbone.config.hidden_size
            self.n_targets = n_targets
            self.token_dropout = token_dropout
            self.saliency_temp = saliency_temp
            self.num_register_tokens = num_register_tokens
            self.tokens_to_skip = 1 + num_register_tokens  # CLS + registers

            print(f"DINOv3 embed_dim: {self.embed_dim}")
            print(f"Tokens to skip: {self.tokens_to_skip} (1 CLS + {num_register_tokens} registers)")

            # Freeze all layers first
            for param in self.backbone.parameters():
                param.requires_grad = False

            # Find and unfreeze last N layers
            # DINOv3 structure: backbone.encoder.layers[i]
            if hasattr(self.backbone, 'encoder') and hasattr(self.backbone.encoder, 'layers'):
                num_layers = len(self.backbone.encoder.layers)
                layers_to_unfreeze = list(range(num_layers - unfreeze_layers, num_layers))
                print(f"Unfreezing encoder layers: {layers_to_unfreeze} (of {num_layers} total)")
                for layer_idx in layers_to_unfreeze:
                    for param in self.backbone.encoder.layers[layer_idx].parameters():
                        param.requires_grad = True
            else:
                # Fallback: unfreeze by parameter name pattern
                print(f"Using fallback unfreezing (last {unfreeze_layers} layers by name)")
                import re
                layer_indices = set()
                for name, _ in self.backbone.named_parameters():
                    match = re.search(r'layers?\.(\d+)', name)
                    if match:
                        layer_indices.add(int(match.group(1)))
                if layer_indices:
                    max_layer = max(layer_indices)
                    layers_to_unfreeze = list(range(max_layer - unfreeze_layers + 1, max_layer + 1))
                    print(f"Found layers: {sorted(layer_indices)}, unfreezing: {layers_to_unfreeze}")
                    for name, param in self.backbone.named_parameters():
                        for layer_idx in layers_to_unfreeze:
                            if f'layers.{layer_idx}' in name or f'layer.{layer_idx}' in name:
                                param.requires_grad = True
                                break

            # Unfreeze final layernorm
            for name, param in self.backbone.named_parameters():
                if 'norm' in name.lower() and 'layers' not in name.lower() and 'encoder' not in name.lower():
                    param.requires_grad = True
                    print(f"  Unfreezing: {name}")

            # Also unfreeze encoder's final norm if it exists
            for name, param in self.backbone.named_parameters():
                if 'layernorm' in name.lower() or 'norm' in name.lower():
                    if 'encoder' in name.lower() and 'layers' not in name.lower():
                        param.requires_grad = True
                        print(f"  Unfreezing: {name}")

            trainable = sum(p.numel() for p in self.backbone.parameters() if p.requires_grad)
            total = sum(p.numel() for p in self.backbone.parameters())
            print(f"Trainable backbone params: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")

            # SHARED projection layer
            self.proj_layer = nn.Sequential(
                nn.LayerNorm(self.embed_dim),
                nn.Linear(self.embed_dim, proj_dim)
            )

            # SHARED density head - leverage DINOv3's strong dense features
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

        def _extract_features(self, pixel_values):
            """
            Extract features for one crop using DINOv3 backbone.

            DINOv3 output structure:
            - outputs.last_hidden_state: [B, num_tokens, embed_dim]
            - Token order: [CLS, register1, register2, register3, register4, patch1, patch2, ...]
            """
            outputs = self.backbone(pixel_values=pixel_values)
            hidden_states = outputs.last_hidden_state

            # Extract CLS and patches (skip register tokens)
            cls_token = hidden_states[:, 0]  # CLS is always first
            patch_tokens = hidden_states[:, self.tokens_to_skip:]  # Skip CLS + registers

            # Norm-based saliency (proven to work well for biomass)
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

        def forward(self, left_img, center_img, right_img, training=True):
            """
            Forward pass for left, center, and right crops.
            Identical structure to DINOv2 V17 for fair comparison.
            """
            # Extract features for all three crops
            pooled_left, patches_left, saliency_left = self._extract_features(left_img)
            pooled_center, patches_center, saliency_center = self._extract_features(center_img)
            pooled_right, patches_right, saliency_right = self._extract_features(right_img)

            # Per-patch density predictions (DINOv3's strength!)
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
                'w_left': w_left / w_sum,
                'w_center': w_center / w_sum,
                'w_right': w_right / w_sum,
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
        """
        Dataset for 3-stream approach with DINOv3.
        Manual preprocessing (no AutoImageProcessor) to control exact image size.
        """
        def __init__(self, df, data_dir, img_size=576, is_train=True):
            self.df = df.reset_index(drop=True)
            self.data_dir = Path(data_dir)
            self.img_size = img_size
            self.target_cols = ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]

            # ImageNet normalization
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

            # Extract 3 crops from panoramic image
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

            # Random horizontal flip
            if self.do_hflip and np.random.random() < 0.5:
                left_crop, center_crop, right_crop = (
                    right_crop[:, ::-1, :].copy(),
                    center_crop[:, ::-1, :].copy(),
                    left_crop[:, ::-1, :].copy()
                )

            # Apply spatial transforms consistently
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

        model = DINOv3ThreeStream(
            CONFIG["model_name"],
            n_targets=CONFIG["n_targets"],
            hidden_dim=CONFIG["hidden_dim"],
            proj_dim=CONFIG["proj_dim"],
            patch_hidden=CONFIG["patch_hidden"],
            dropout=CONFIG["dropout"],
            token_dropout=CONFIG["token_dropout"],
            unfreeze_layers=CONFIG["unfreeze_layers"],
            saliency_temp=CONFIG["saliency_temp"],
            num_register_tokens=CONFIG["num_register_tokens"]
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
            save_path = data_path / f"dinov3_vitl_3stream_v2_fold{fold}.pth"
            try:
                md5_hash = save_weights_verified(best_state, save_path, vol)
                md5_manifest[f"fold{fold}"] = {
                    "file": f"dinov3_vitl_3stream_v2_fold{fold}.pth",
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
    manifest_path = data_path / "dinov3_vitl_3stream_v2_manifest.json"
    manifest_data = {
        "model": "dinov3_vitl_3stream",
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
    result = train_dinov3_vitl_3stream_v2.remote()
    print(f"\nResults: {result}")
