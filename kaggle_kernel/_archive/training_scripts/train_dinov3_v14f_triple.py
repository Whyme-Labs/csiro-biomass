"""
DINOv3 2-Stream V14f - Triple Innovation (V15 Method)
======================================================
Apply V15's triple innovation to DINOv3:
1. Heteroscedastic Fusion (confidence-weighted)
2. DINO Attention Pooling (reuse backbone attention)
3. Patchwise Density Regression (MIL-style)

Key differences from V15:
- DINOv3 backbone (840M) instead of DINOv2 (304M)
- Manual preprocessing (bypass AutoImageProcessor)
- img_size: 512 (divisible by 16)
- unfreeze_layers: 2 (conservative for large model)
- Skip 5 tokens (CLS + 4 register) for patches
"""

import modal
import os

app = modal.App("dinov3-v14f-triple")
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
def train_dinov3_v14f_triple():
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

    from huggingface_hub import login
    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        login(token=hf_token)
        print("Logged in to HuggingFace")

    CONFIG = {
        "seed": 42,
        "n_folds": 5,
        "epochs": 15,
        "batch_size": 4,
        "backbone_lr": 5e-6,
        "head_lr": 1e-3,
        "weight_decay": 1e-5,
        "img_size": 512,
        "patience": 10,
        "n_targets": 3,
        "hidden_dim": 512,
        "patch_hidden": 128,
        "dropout": 0.1,
        "token_dropout": 0.3,
        "unfreeze_layers": 2,
        "sigma_penalty": 0.01,
        "model_name": "facebook/dinov3-vith16plus-pretrain-lvd1689m",
    }

    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(DATA_DIR)

    print("=" * 60)
    print("DINOv3 2-STREAM V14f - TRIPLE INNOVATION (V15 Method)")
    print("=" * 60)
    print("Innovations:")
    print("  1. Heteroscedastic Fusion (confidence-weighted)")
    print("  2. DINO Attention Pooling (reuse backbone attention)")
    print("  3. Patchwise Density Regression (MIL-style)")
    print(f"Config: {CONFIG}")
    print(f"Device: {device}")

    img_size = CONFIG["img_size"]
    patch_size = 16
    num_patches = (img_size // patch_size) ** 2
    print(f"Patch grid: {img_size // patch_size}x{img_size // patch_size} = {num_patches} patches")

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

    class DINOv3TripleInnovation(nn.Module):
        """
        DINOv3 with V15's Triple Innovation:
        1. Heteroscedastic fusion (confidence-weighted)
        2. DINO attention pooling (reuse backbone attention)
        3. Patchwise density regression (MIL-style)
        """
        def __init__(self, model_name, n_targets=3, hidden_dim=512, patch_hidden=128,
                     dropout=0.1, token_dropout=0.3, unfreeze_layers=2):
            super().__init__()

            print(f"Loading DINOv3 from {model_name}...")
            self.backbone = AutoModel.from_pretrained(
                model_name,
                torch_dtype=torch.float32,
            )
            self.embed_dim = self.backbone.config.hidden_size
            self.n_targets = n_targets
            self.token_dropout = token_dropout
            self.num_register_tokens = 4  # DINOv3 has 4 register tokens

            print(f"DINOv3 embed_dim: {self.embed_dim}")

            # Freeze all layers first
            for param in self.backbone.parameters():
                param.requires_grad = False

            # Unfreeze last N layers
            import re
            layer_indices = set()
            for name, _ in self.backbone.named_parameters():
                match = re.search(r'layers?\.(\d+)', name)
                if match:
                    layer_indices.add(int(match.group(1)))

            if layer_indices:
                max_layer = max(layer_indices)
                layers_to_unfreeze = list(range(max_layer - unfreeze_layers + 1, max_layer + 1))
                print(f"Unfreezing layers: {layers_to_unfreeze}")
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
            print(f"Trainable backbone params: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")

            # Innovation 3: Patchwise Density Head
            self.patch_density_left = nn.Sequential(
                nn.Linear(self.embed_dim, patch_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(patch_hidden, n_targets),
                nn.Softplus()
            )
            self.patch_density_right = nn.Sequential(
                nn.Linear(self.embed_dim, patch_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(patch_hidden, n_targets),
                nn.Softplus()
            )

            # Innovation 1: Heteroscedastic Heads
            # Pooled dim: CLS + avg + attn_weighted = 3 * embed_dim
            pooled_dim = self.embed_dim * 3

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

        def _extract_features(self, pixel_values):
            """Extract features using standard forward pass."""
            # Use standard forward - DINOv3 returns last_hidden_state
            outputs = self.backbone(pixel_values=pixel_values)
            hidden_states = outputs.last_hidden_state

            # Extract tokens - DINOv3 has CLS + 4 registers + patches
            cls_token = hidden_states[:, 0]  # (B, D)
            patch_tokens = hidden_states[:, 5:]  # Skip CLS + 4 registers (B, N, D)

            # Simple pooling: CLS + avg + max (like V14e)
            avg_pool = patch_tokens.mean(dim=1)
            max_pool = patch_tokens.max(dim=1)[0]

            # Concatenate: CLS + avg + max
            pooled = torch.cat([cls_token, avg_pool, max_pool], dim=1)

            # Compute simple attention weights for patch density aggregation
            # Use softmax over patch norms as proxy for importance
            patch_norms = patch_tokens.norm(dim=-1)  # (B, N)
            attn_weights = F.softmax(patch_norms, dim=-1)  # (B, N)

            return pooled, patch_tokens, attn_weights

        def forward(self, x_left, x_right, training=True):
            pooled_left, patches_left, attn_left = self._extract_features(x_left)
            pooled_right, patches_right, attn_right = self._extract_features(x_right)

            # Innovation 3: Patchwise Density with Token Dropout
            if training and self.token_dropout > 0:
                B, N, D = patches_left.shape
                mask = torch.rand(B, N, 1, device=patches_left.device) > self.token_dropout
                patches_left = patches_left * mask / (1 - self.token_dropout)
                patches_right = patches_right * mask / (1 - self.token_dropout)

            density_left = self.patch_density_left(patches_left)
            density_right = self.patch_density_right(patches_right)

            patch_pred_left = torch.einsum('bn,bnt->bt', attn_left, density_left)
            patch_pred_right = torch.einsum('bn,bnt->bt', attn_right, density_right)

            # Innovation 1: Heteroscedastic Fusion
            mu_left = self.mean_head_left(pooled_left)
            logvar_left = self.logvar_head_left(pooled_left)
            mu_right = self.mean_head_right(pooled_right)
            logvar_right = self.logvar_head_right(pooled_right)

            w_left = torch.exp(-logvar_left)
            w_right = torch.exp(-logvar_right)

            eps = 1e-6
            mu_fused = (w_left * mu_left + w_right * mu_right) / (w_left + w_right + eps)

            patch_pred = (patch_pred_left + patch_pred_right) / 2
            final_pred = (mu_fused + patch_pred) / 2

            return {
                'pred': final_pred,
                'mu_left': mu_left,
                'mu_right': mu_right,
                'logvar_left': logvar_left,
                'logvar_right': logvar_right,
                'patch_pred_left': patch_pred_left,
                'patch_pred_right': patch_pred_right,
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

    class BiomassDatasetManual(Dataset):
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

        def split_into_two_squares(self, img):
            H, W = img.shape[:2]
            return (img[:, :H, :], img[:, W-H:, :]) if W >= H else (img[:W, :, :], img[H-W:, :, :])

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

    kfold = KFold(n_splits=CONFIG["n_folds"], shuffle=True, random_state=CONFIG["seed"])
    fold_results = []
    md5_manifest = {}

    for fold, (train_idx, val_idx) in enumerate(kfold.split(train_df)):
        print(f"\n{'='*60}\nFOLD {fold}\n{'='*60}")
        train_fold = train_df.iloc[train_idx]
        val_fold = train_df.iloc[val_idx]

        train_loader = DataLoader(
            BiomassDatasetManual(train_fold, data_path, CONFIG["img_size"], True),
            CONFIG["batch_size"], shuffle=True, num_workers=4, pin_memory=True
        )
        val_loader = DataLoader(
            BiomassDatasetManual(val_fold, data_path, CONFIG["img_size"], False),
            CONFIG["batch_size"], shuffle=False, num_workers=4, pin_memory=True
        )

        model = DINOv3TripleInnovation(
            CONFIG["model_name"],
            n_targets=CONFIG["n_targets"],
            hidden_dim=CONFIG["hidden_dim"],
            patch_hidden=CONFIG["patch_hidden"],
            dropout=CONFIG["dropout"],
            token_dropout=CONFIG["token_dropout"],
            unfreeze_layers=CONFIG["unfreeze_layers"]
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
            save_path = data_path / f"dinov3_v14f_triple_fold{fold}.pth"
            try:
                md5_hash = save_weights_verified(best_state, save_path, vol)
                md5_manifest[f"fold{fold}"] = {
                    "file": f"dinov3_v14f_triple_fold{fold}.pth",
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

    manifest_path = data_path / "dinov3_v14f_triple_manifest.json"
    manifest_data = {
        "model": "dinov3_v14f_triple",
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
    result = train_dinov3_v14f_triple.remote()
    print(f"\nResults: {result}")
