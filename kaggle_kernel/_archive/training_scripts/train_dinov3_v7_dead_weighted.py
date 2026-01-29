"""
DINOv3 V7 - Dead-Weighted Loss
==============================
Based on V5 architecture, but with loss weighted to focus on Dead prediction.

Key insight: Dead is hardest target (0.59 R² vs 0.78 Clover, 0.81 Green)
If we improve Dead, we improve 3/5 targets (Dead, Total, and indirectly GDM).

V7 changes:
- Loss weighting: 0.15 Clover + 0.70 Dead + 0.15 Green
- Detailed per-target logging
- Train single fold first to validate approach
"""

import modal
import os

app = modal.App("dinov3-v7-dead-weighted")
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
def train_dinov3_v7_dead_weighted():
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
    from sklearn.metrics import r2_score, mean_squared_error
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

    # CONFIG - V7: Dead-weighted loss
    CONFIG = {
        "seed": 42,
        "n_folds": 5,
        "epochs": 30,
        "batch_size": 6,
        "backbone_lr": 5e-6,
        "head_lr": 1e-3,
        "weight_decay": 1e-4,
        "img_size": 576,
        "patience": 15,
        "n_targets": 3,
        "hidden_dim": 512,
        "proj_dim": 256,
        "dropout": 0.1,
        "model_name": "facebook/dinov3-vitl16-pretrain-lvd1689m",
        "num_register_tokens": 4,
        "num_query_tokens": 4,
        "num_attn_heads": 4,
        "attn_dropout": 0.1,
        "gate_temp": 1.0,
        # V7 KEY: Loss weights for each target
        # Dead is hardest (0.59 R²), so weight it 70%
        "loss_weights": [0.15, 0.70, 0.15],  # Clover, Dead, Green
    }

    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(DATA_DIR)

    print("=" * 60)
    print("DINOv3 V7 - DEAD-WEIGHTED LOSS")
    print("=" * 60)
    print(f"Loss weights: Clover={CONFIG['loss_weights'][0]}, Dead={CONFIG['loss_weights'][1]}, Green={CONFIG['loss_weights'][2]}")
    print(f"Device: {device}")

    # Load data
    train_df = pd.read_csv(data_path / "train.csv")
    train_df = train_df.pivot(index=["image_path", "State", "Species"], columns="target_name", values="target").reset_index()

    print(f"Training images: {len(train_df)}")

    class DINOv3NativeHeadFineTuned(nn.Module):
        """DINOv3 with native aggregation, fine-tuned."""

        def __init__(self, model_name, n_targets=3, hidden_dim=512, proj_dim=256,
                     dropout=0.1, num_register_tokens=4, num_query_tokens=4,
                     num_attn_heads=4, attn_dropout=0.1, gate_temp=1.0):
            super().__init__()

            self.backbone = AutoModel.from_pretrained(
                model_name,
                torch_dtype=torch.float32,
                output_hidden_states=True,
            )
            self.embed_dim = self.backbone.config.hidden_size
            self.n_targets = n_targets
            self.num_register_tokens = num_register_tokens
            self.gate_temp = gate_temp

            self.proj = nn.Sequential(
                nn.LayerNorm(self.embed_dim),
                nn.Linear(self.embed_dim, proj_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )

            self.patch_gate = nn.Sequential(
                nn.Linear(proj_dim, proj_dim // 4),
                nn.GELU(),
                nn.Linear(proj_dim // 4, 1),
            )

            self.query_tokens = nn.Parameter(torch.randn(1, num_query_tokens, proj_dim) * 0.02)
            self.cross_attn = nn.MultiheadAttention(
                embed_dim=proj_dim, num_heads=num_attn_heads,
                dropout=attn_dropout, batch_first=True
            )
            self.cross_attn_norm = nn.LayerNorm(proj_dim)

            pooled_dim = proj_dim * 4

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

        def get_param_groups(self, backbone_lr, head_lr):
            backbone_params = list(self.backbone.parameters())
            head_params = [p for n, p in self.named_parameters() if not n.startswith('backbone')]
            return [
                {"params": backbone_params, "lr": backbone_lr},
                {"params": head_params, "lr": head_lr}
            ]

        def _extract_features(self, pixel_values):
            outputs = self.backbone(pixel_values=pixel_values, output_hidden_states=True)
            hidden = outputs.last_hidden_state

            B = hidden.shape[0]
            R = self.num_register_tokens

            cls_proj = self.proj(hidden[:, 0])
            reg_proj = self.proj(hidden[:, 1:1+R])
            patch_proj = self.proj(hidden[:, 1+R:])
            reg_mean = reg_proj.mean(dim=1)

            gate_logits = self.patch_gate(patch_proj)
            gate_weights = F.softmax(gate_logits / self.gate_temp, dim=1)
            patch_attn = (gate_weights * patch_proj).sum(dim=1)

            kv_tokens = torch.cat([reg_proj, patch_proj], dim=1)
            queries = self.query_tokens.expand(B, -1, -1)
            attn_out, _ = self.cross_attn(queries, kv_tokens, kv_tokens)
            attn_out = self.cross_attn_norm(queries + attn_out)
            query_mean = attn_out.mean(dim=1)

            pooled = torch.cat([cls_proj, reg_mean, patch_attn, query_mean], dim=1)
            return pooled

        def forward(self, left_img, center_img, right_img, training=True):
            pooled_left = self._extract_features(left_img)
            pooled_center = self._extract_features(center_img)
            pooled_right = self._extract_features(right_img)

            mu_left = self.mean_head(pooled_left)
            mu_center = self.mean_head(pooled_center)
            mu_right = self.mean_head(pooled_right)

            logvar_left = torch.clamp(self.logvar_head(pooled_left), -6, 3)
            logvar_center = torch.clamp(self.logvar_head(pooled_center), -6, 3)
            logvar_right = torch.clamp(self.logvar_head(pooled_right), -6, 3)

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

    class BiomassDataset3Stream(Dataset):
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

    def weighted_gaussian_nll_loss(mu, logvar, target, weights):
        """
        V7 KEY: Per-target weighted Gaussian NLL loss.
        weights: [clover_w, dead_w, green_w]
        """
        var = torch.exp(logvar)
        # Per-target loss: (B, 3)
        per_target_loss = 0.5 * (logvar + (target - mu) ** 2 / (var + 1e-6))
        # Apply weights: (3,)
        weights_tensor = torch.tensor(weights, device=mu.device, dtype=mu.dtype)
        weighted_loss = per_target_loss * weights_tensor.unsqueeze(0)
        return weighted_loss.mean()

    def weighted_mse_loss(pred, target, weights):
        """Per-target weighted MSE loss."""
        per_target_mse = (pred - target) ** 2
        weights_tensor = torch.tensor(weights, device=pred.device, dtype=pred.dtype)
        weighted_mse = per_target_mse * weights_tensor.unsqueeze(0)
        return weighted_mse.mean()

    def compute_per_target_r2(y_true, y_pred):
        """Compute R² for each target separately."""
        pred_clover = np.clip(y_pred[:, 0], 0, None)
        pred_dead = np.clip(y_pred[:, 1], 0, None)
        pred_green = np.clip(y_pred[:, 2], 0, None)

        true_clover = y_true[:, 0]
        true_dead = y_true[:, 1]
        true_green = y_true[:, 2]

        r2_clover = r2_score(true_clover, pred_clover)
        r2_dead = r2_score(true_dead, pred_dead)
        r2_green = r2_score(true_green, pred_green)

        # Also compute derived targets
        r2_total = r2_score(true_clover + true_dead + true_green,
                          pred_clover + pred_dead + pred_green)
        r2_gdm = r2_score(true_clover + true_green, pred_clover + pred_green)

        return {
            "clover": r2_clover,
            "dead": r2_dead,
            "green": r2_green,
            "total": r2_total,
            "gdm": r2_gdm,
            "mean": (r2_clover + r2_dead + r2_green) / 3
        }

    def train_epoch(model, loader, optimizer, scaler, device, loss_weights, sigma_penalty=0.01):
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

                # V7: WEIGHTED NLL loss for each stream
                nll_left = weighted_gaussian_nll_loss(outputs['mu_left'], outputs['logvar_left'], targets, loss_weights)
                nll_center = weighted_gaussian_nll_loss(outputs['mu_center'], outputs['logvar_center'], targets, loss_weights)
                nll_right = weighted_gaussian_nll_loss(outputs['mu_right'], outputs['logvar_right'], targets, loss_weights)

                # V7: WEIGHTED MSE on fused prediction
                mse_fused = weighted_mse_loss(outputs['pred'], targets, loss_weights)

                # Sigma regularization
                sigma_reg = (outputs['logvar_left'].mean() + outputs['logvar_center'].mean() +
                            outputs['logvar_right'].mean()) / 3 * sigma_penalty

                loss = (nll_left + nll_center + nll_right) / 3 + mse_fused + sigma_reg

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

        y_true = np.vstack(all_targets)
        y_pred = np.vstack(all_preds)

        return compute_per_target_r2(y_true, y_pred)

    # Training loop
    kfold = KFold(n_splits=CONFIG["n_folds"], shuffle=True, random_state=CONFIG["seed"])
    fold_results = []
    md5_manifest = {}

    print(f"\nTraining {CONFIG['n_folds']} folds...")
    print(f"Loss weights: Clover={CONFIG['loss_weights'][0]}, DEAD={CONFIG['loss_weights'][1]}, Green={CONFIG['loss_weights'][2]}")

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

        model = DINOv3NativeHeadFineTuned(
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
        ).to(device)

        optimizer = torch.optim.AdamW(
            model.get_param_groups(CONFIG["backbone_lr"], CONFIG["head_lr"]),
            weight_decay=CONFIG["weight_decay"]
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, CONFIG["epochs"], eta_min=1e-6)
        scaler = GradScaler()

        best_dead_r2 = -float("inf")  # V7: Track DEAD R² specifically
        best_mean_r2 = -float("inf")
        best_state = None
        patience_counter = 0

        for epoch in range(CONFIG["epochs"]):
            print(f"\nEpoch {epoch+1}/{CONFIG['epochs']}")
            train_loss = train_epoch(model, train_loader, optimizer, scaler, device, CONFIG["loss_weights"])
            val_metrics = validate(model, val_loader, device)
            scheduler.step()

            print(f"Train Loss: {train_loss:.4f}")
            print(f"  R² - Clover: {val_metrics['clover']:.4f}, DEAD: {val_metrics['dead']:.4f}, Green: {val_metrics['green']:.4f}")
            print(f"  R² - Total: {val_metrics['total']:.4f}, GDM: {val_metrics['gdm']:.4f}")
            print(f"  Mean R²: {val_metrics['mean']:.4f}")

            # V7: Use DEAD R² as primary metric for early stopping
            current_dead_r2 = val_metrics['dead']
            current_mean_r2 = val_metrics['mean']

            # Track best by Dead R² (our target)
            if current_dead_r2 > best_dead_r2:
                best_dead_r2 = current_dead_r2
                best_mean_r2 = current_mean_r2
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                best_metrics = val_metrics.copy()
                patience_counter = 0
                print(f"  -> New best DEAD R²: {best_dead_r2:.4f} (mean: {best_mean_r2:.4f})")
            else:
                patience_counter += 1
                if patience_counter >= CONFIG["patience"]:
                    print(f"Early stopping at epoch {epoch+1}")
                    break

        if best_state:
            save_path = data_path / f"dinov3_v7_dead_weighted_fold{fold}.pth"
            try:
                md5_hash = save_weights_verified(best_state, save_path, vol)
                md5_manifest[f"fold{fold}"] = {
                    "file": f"dinov3_v7_dead_weighted_fold{fold}.pth",
                    "md5": md5_hash,
                    "dead_r2": float(best_dead_r2),
                    "mean_r2": float(best_mean_r2),
                    "all_metrics": {k: float(v) for k, v in best_metrics.items()}
                }
                print(f"\nFold {fold} SAVED:")
                print(f"  DEAD R²: {best_dead_r2:.4f}")
                print(f"  Mean R²: {best_mean_r2:.4f}")
                print(f"  All: {best_metrics}")
                fold_results.append(best_metrics)
            except Exception as e:
                print(f"Fold {fold} save FAILED: {e}")

        del model, optimizer, scheduler
        gc.collect()
        torch.cuda.empty_cache()

    # Save manifest
    manifest = {
        "model": "dinov3_v7_dead_weighted",
        "config": CONFIG,
        "fold_results": fold_results,
        "files": md5_manifest
    }

    manifest_path = data_path / "dinov3_v7_dead_weighted_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    vol.commit()

    print("\n" + "=" * 60)
    print("V7 DEAD-WEIGHTED TRAINING COMPLETE")
    print("=" * 60)

    if fold_results:
        mean_dead = np.mean([r['dead'] for r in fold_results])
        mean_overall = np.mean([r['mean'] for r in fold_results])
        print(f"Mean DEAD R²: {mean_dead:.4f}")
        print(f"Mean Overall R²: {mean_overall:.4f}")

        # Compare with V5 baseline
        print("\n--- Comparison with V5 baseline ---")
        print(f"V5 DEAD R²: ~0.59 (from V6c logs)")
        print(f"V7 DEAD R²: {mean_dead:.4f}")
        print(f"Improvement: {mean_dead - 0.59:+.4f}")

    return manifest


@app.local_entrypoint()
def main():
    train_dinov3_v7_dead_weighted.remote()
