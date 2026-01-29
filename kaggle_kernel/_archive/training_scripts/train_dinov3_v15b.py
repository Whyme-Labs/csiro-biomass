"""
DINOv3 V15b - Tuned for COMPLEMENTARITY to DINOv2 V15
======================================================
Goal: Make DINOv3 give DIFFERENT errors than DINOv2 for better stacking.

Changes from V15a:
1. Stronger regularization (dropout 0.2, token_dropout 0.4)
2. Fewer unfrozen layers (2 instead of 4) - reduce overfitting
3. Lower backbone LR (5e-6 instead of 1e-5) - more stable
4. Same head LR (1e-3) - keep head learning fast
"""

import modal
import os

app = modal.App("dinov3-v15b")
vol = modal.Volume.from_name("biomass-data", create_if_missing=True)
DATA_DIR = "/data"

hf_secret = modal.Secret.from_name("huggingface-secret")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1-mesa-glx", "libglib2.0-0")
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
    volumes={DATA_DIR: vol},
    secrets=[hf_secret]
)
def train_dinov3_v15b():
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

    from transformers import AutoModel

    # KEY CHANGES FOR COMPLEMENTARITY:
    CONFIG = {
        "seed": 42,
        "n_folds": 5,
        "epochs": 15,
        "batch_size": 4,
        "backbone_lr": 5e-6,  # LOWER: was 1e-5 in V15a, more conservative
        "head_lr": 1e-3,      # SAME: keep head learning fast
        "weight_decay": 1e-5,
        "img_size": 512,
        "patience": 10,
        "n_targets": 3,
        "hidden_dim": 512,
        "proj_dim": 256,
        "patch_hidden": 128,
        "dropout": 0.2,       # STRONGER: was 0.1 in V15a
        "token_dropout": 0.4, # STRONGER: was 0.3 in V15a
        "unfreeze_layers": 2, # FEWER: was 4 in V15a, reduce variance
        "sigma_penalty": 0.01,
        "saliency_temp": 0.1,
        "num_register_tokens": 4,
        "model_name": "facebook/dinov3-vith16plus-pretrain-lvd1689m",
    }

    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(DATA_DIR)

    print("=" * 60)
    print("DINOv3 V15b - TUNED FOR COMPLEMENTARITY")
    print("=" * 60)
    print("Changes for complementarity to DINOv2:")
    print(f"  - backbone_lr: 5e-6 (was 1e-5)")
    print(f"  - dropout: 0.2 (was 0.1)")
    print(f"  - token_dropout: 0.4 (was 0.3)")
    print(f"  - unfreeze_layers: 2 (was 4)")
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

    class DINOv3ComplementaryModel(nn.Module):
        """
        DINOv3 tuned for complementarity - stronger regularization, fewer parameters.
        """
        def __init__(self, model_name, n_targets=3, hidden_dim=512, proj_dim=256,
                     patch_hidden=128, dropout=0.2, token_dropout=0.4,
                     unfreeze_layers=2, saliency_temp=0.1, num_register_tokens=4):
            super().__init__()

            print(f"Loading DINOv3 from {model_name}...")
            self.backbone = AutoModel.from_pretrained(model_name)
            self.embed_dim = self.backbone.config.hidden_size
            self.n_targets = n_targets
            self.token_dropout = token_dropout
            self.saliency_temp = saliency_temp
            self.num_register_tokens = num_register_tokens

            # Freeze all layers first
            for param in self.backbone.parameters():
                param.requires_grad = False

            # Unfreeze FEWER layers (2 instead of 4)
            if hasattr(self.backbone, 'layers'):
                num_layers = len(self.backbone.layers)
                layers_to_unfreeze = list(range(num_layers - unfreeze_layers, num_layers))
                print(f"Unfreezing layers: {layers_to_unfreeze} (of {num_layers} total)")
                for layer_idx in layers_to_unfreeze:
                    for param in self.backbone.layers[layer_idx].parameters():
                        param.requires_grad = True
            else:
                print(f"Using fallback unfreezing (last {unfreeze_layers} blocks)")
                import re
                layer_indices = set()
                for name, _ in self.backbone.named_parameters():
                    match = re.search(r'layers?\.(\d+)', name)
                    if match:
                        layer_indices.add(int(match.group(1)))
                if layer_indices:
                    max_layer = max(layer_indices)
                    layers_to_unfreeze = list(range(max_layer - unfreeze_layers + 1, max_layer + 1))
                    for name, param in self.backbone.named_parameters():
                        for layer_idx in layers_to_unfreeze:
                            if f'layers.{layer_idx}' in name or f'layer.{layer_idx}' in name:
                                param.requires_grad = True
                                break

            # Unfreeze final layernorm
            for name, param in self.backbone.named_parameters():
                if 'norm' in name.lower() and 'layers' not in name.lower():
                    param.requires_grad = True

            trainable = sum(p.numel() for p in self.backbone.parameters() if p.requires_grad)
            total = sum(p.numel() for p in self.backbone.parameters())
            print(f"DINOv3 embed_dim: {self.embed_dim}")
            print(f"Trainable backbone params: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")
            print(f"Register tokens: {num_register_tokens}")

            # Project to fixed dimension
            self.proj_left = nn.Sequential(
                nn.LayerNorm(self.embed_dim),
                nn.Linear(self.embed_dim, proj_dim)
            )
            self.proj_right = nn.Sequential(
                nn.LayerNorm(self.embed_dim),
                nn.Linear(self.embed_dim, proj_dim)
            )

            # Register summary projection
            self.register_proj_left = nn.Sequential(
                nn.LayerNorm(self.embed_dim),
                nn.Linear(self.embed_dim, proj_dim)
            )
            self.register_proj_right = nn.Sequential(
                nn.LayerNorm(self.embed_dim),
                nn.Linear(self.embed_dim, proj_dim)
            )

            # Saliency projection (fallback when attention not available)
            self.saliency_proj = nn.Linear(self.embed_dim, 1)

            # Patchwise Density Head with STRONGER dropout
            self.patch_density_left = nn.Sequential(
                nn.Linear(proj_dim, patch_hidden),
                nn.GELU(),
                nn.Dropout(dropout),  # 0.2 instead of 0.1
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

            # Pooled dim: CLS + avg + saliency_weighted + register_summary = 4 * proj_dim
            pooled_dim = proj_dim * 4

            # Heteroscedastic heads with STRONGER dropout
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

        def _extract_attention_saliency(self, attentions, num_patches):
            """
            Extract CLS→patch attention from last layer.
            NOTE: Attention weights are ALREADY softmaxed. Just renormalize.
            """
            if attentions is None:
                return None

            last_attn = attentions[-1]
            attn_avg = last_attn.mean(dim=1)
            cls_attn = attn_avg[:, 0, :]
            patch_start_idx = 1 + self.num_register_tokens
            patch_attn = cls_attn[:, patch_start_idx:patch_start_idx + num_patches]

            # Don't softmax again - just renormalize
            patch_attn = patch_attn.clamp_min(1e-9)
            saliency = patch_attn / patch_attn.sum(dim=-1, keepdim=True)

            return saliency

        def _compute_learned_saliency(self, patch_tokens):
            """Fallback: compute saliency weights using learned projection."""
            saliency_scores = self.saliency_proj(patch_tokens).squeeze(-1)
            saliency_weights = F.softmax(saliency_scores / self.saliency_temp, dim=-1)
            return saliency_weights

        def _extract_features(self, pixel_values, proj_layer, register_proj):
            """Extract features with attention saliency + register summary."""
            outputs = self.backbone(
                pixel_values=pixel_values,
                output_attentions=True
            )
            hidden_states = outputs.last_hidden_state
            attentions = getattr(outputs, 'attentions', None)

            cls_token = hidden_states[:, 0]
            register_tokens = hidden_states[:, 1:1+self.num_register_tokens]
            register_summary = register_tokens.mean(dim=1)

            patch_start_idx = 1 + self.num_register_tokens
            patch_tokens = hidden_states[:, patch_start_idx:]
            num_patches = patch_tokens.shape[1]

            saliency_weights = self._extract_attention_saliency(attentions, num_patches)
            if saliency_weights is None:
                saliency_weights = self._compute_learned_saliency(patch_tokens)

            patch_proj = proj_layer(patch_tokens)
            cls_proj = proj_layer(cls_token)
            register_proj_feat = register_proj(register_summary)

            avg_pool = patch_proj.mean(dim=1)
            saliency_pool = torch.einsum('bn,bnd->bd', saliency_weights, patch_proj)

            pooled = torch.cat([cls_proj, avg_pool, saliency_pool, register_proj_feat], dim=1)

            return pooled, patch_proj, saliency_weights

        def forward(self, x_left, x_right, training=True):
            pooled_left, patches_left, saliency_left = self._extract_features(
                x_left, self.proj_left, self.register_proj_left)
            pooled_right, patches_right, saliency_right = self._extract_features(
                x_right, self.proj_right, self.register_proj_right)

            # Per-patch density prediction FIRST
            density_left = self.patch_density_left(patches_left)
            density_right = self.patch_density_right(patches_right)

            # Token dropout - INDEPENDENT masks, apply to DENSITY (not patches) to avoid bias leak
            # Then renormalize saliency to non-dropped tokens
            if training and self.token_dropout > 0:
                B, N, T = density_left.shape
                mask_left = (torch.rand(B, N, 1, device=density_left.device) > self.token_dropout).float()
                mask_right = (torch.rand(B, N, 1, device=density_right.device) > self.token_dropout).float()

                # Zero out dropped tokens' density
                density_left = density_left * mask_left
                density_right = density_right * mask_right

                # Renormalize saliency to non-dropped tokens
                sal_left = saliency_left * mask_left.squeeze(-1)
                sal_left = sal_left / (sal_left.sum(dim=1, keepdim=True) + 1e-6)
                sal_right = saliency_right * mask_right.squeeze(-1)
                sal_right = sal_right / (sal_right.sum(dim=1, keepdim=True) + 1e-6)
            else:
                sal_left = saliency_left
                sal_right = saliency_right

            patch_pred_left = torch.einsum('bn,bnt->bt', sal_left, density_left)
            patch_pred_right = torch.einsum('bn,bnt->bt', sal_right, density_right)

            mu_left = self.mean_head_left(pooled_left)
            logvar_left = torch.clamp(self.logvar_head_left(pooled_left), -6, 3)

            mu_right = self.mean_head_right(pooled_right)
            logvar_right = torch.clamp(self.logvar_head_right(pooled_right), -6, 3)

            w_left = torch.exp(-logvar_left)
            w_right = torch.exp(-logvar_right)

            eps = 1e-6
            mu_fused = (w_left * mu_left + w_right * mu_right) / (w_left + w_right + eps)

            # FIX: Use variance-weighted fusion for patch_pred too (not simple average!)
            patch_pred_fused = (w_left * patch_pred_left + w_right * patch_pred_right) / (w_left + w_right + eps)
            final_pred = (mu_fused + patch_pred_fused) / 2

            return {
                'pred': final_pred,
                'mu_left': mu_left,
                'mu_right': mu_right,
                'logvar_left': logvar_left,
                'logvar_right': logvar_right,
                'patch_pred_left': patch_pred_left,
                'patch_pred_right': patch_pred_right,
                'patch_pred_fused': patch_pred_fused,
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
        def __init__(self, df, data_dir, img_size=512, is_train=True):
            self.df = df.reset_index(drop=True)
            self.data_dir = Path(data_dir)
            self.img_size = img_size
            self.target_cols = ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]

            self.mean = np.array([0.485, 0.456, 0.406])
            self.std = np.array([0.229, 0.224, 0.225])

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
                top = img[:W, :, :]
                bot = img[H-W:, :, :]
                return top, bot

            side = H
            ov = int(side * overlap)
            left = img[:, :side+ov, :]
            right = img[:, W-(side+ov):, :]
            left = left[:, :side, :]
            right = right[:, -side:, :]
            return left, right

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            img = cv2.cvtColor(cv2.imread(str(self.data_dir / row["image_path"])), cv2.COLOR_BGR2RGB)

            if self.transforms:
                img = self.transforms(image=img)["image"]

            left, right = self.split_into_two_squares(img)
            left = cv2.resize(left, (self.img_size, self.img_size))
            right = cv2.resize(right, (self.img_size, self.img_size))

            left = (left.astype(np.float32) / 255.0 - self.mean) / self.std
            right = (right.astype(np.float32) / 255.0 - self.mean) / self.std

            left = torch.from_numpy(left).permute(2, 0, 1).float()
            right = torch.from_numpy(right).permute(2, 0, 1).float()

            targets = torch.tensor([row[col] for col in self.target_cols], dtype=torch.float32)

            return {"left": left, "right": right, "targets": targets}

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

            optimizer.zero_grad()

            with autocast():
                outputs = model(left, right, training=True)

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
            with autocast():
                outputs = model(batch["left"].to(device), batch["right"].to(device), training=False)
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
            BiomassDataset(train_fold, data_path, CONFIG["img_size"], True),
            CONFIG["batch_size"], shuffle=True, num_workers=4, pin_memory=True
        )
        val_loader = DataLoader(
            BiomassDataset(val_fold, data_path, CONFIG["img_size"], False),
            CONFIG["batch_size"], shuffle=False, num_workers=4, pin_memory=True
        )

        model = DINOv3ComplementaryModel(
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
            save_path = data_path / f"dinov3_v15b_fold{fold}.pth"
            try:
                md5_hash = save_weights_verified(best_state, save_path, vol)
                md5_manifest[f"fold{fold}"] = {
                    "file": f"dinov3_v15b_fold{fold}.pth",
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
    manifest_path = data_path / "dinov3_v15b_manifest.json"
    manifest_data = {
        "model": "dinov3_v15b_complementary",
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
    result = train_dinov3_v15b.remote()
    print(f"\nResults: {result}")
