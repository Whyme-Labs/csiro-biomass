"""
Joint Training: GrassClover + CSIRO
====================================
Train on combined datasets:
- GrassClover: 261 images with dry_grass, dry_clover, dry_total
- CSIRO: 357 images with Dry_Green_g, Dry_Clover_g, Dry_Dead_g

Strategy: Map GrassClover labels to CSIRO format, train jointly.
GrassClover has no dead matter, so we predict 0 for Dry_Dead_g.
"""

import modal
import os

app = modal.App("joint-grassclover-training")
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


@app.function(
    image=image,
    gpu="A100",
    timeout=21600,
    volumes={DATA_DIR: vol},
    secrets=[hf_secret]
)
def train_joint():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader, ConcatDataset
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
        # Joint training specific
        "grassclover_weight": 0.5,  # Weight for GrassClover loss
        "run_single_fold": True,  # Only run fold 0 for quick test
    }

    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(DATA_DIR)

    print("=" * 60)
    print("JOINT TRAINING: GrassClover + CSIRO")
    print("=" * 60)

    # ========================================
    # LOAD CSIRO DATA
    # ========================================
    raw_df = pd.read_csv(data_path / "train.csv")
    csiro_data = []
    for img_path in raw_df["image_path"].unique():
        img_rows = raw_df[raw_df["image_path"] == img_path]
        first_row = img_rows.iloc[0]
        row_data = {"image_path": img_path, "State": first_row["State"]}
        for _, row in img_rows.iterrows():
            row_data[row["target_name"]] = row["target"]
        if all(t in row_data for t in ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]):
            csiro_data.append(row_data)
    csiro_df = pd.DataFrame(csiro_data)
    print(f"CSIRO images: {len(csiro_df)}")

    # ========================================
    # LOAD GRASSCLOVER DATA
    # ========================================
    gc_path = data_path / "grassclover" / "biomass_data" / "train" / "biomass_train_data.csv"
    gc_df = pd.read_csv(gc_path, sep=";")

    # Map GrassClover columns to CSIRO format
    # dry_grass -> Dry_Green_g
    # dry_clover -> Dry_Clover_g
    # No dead matter in GrassClover -> Dry_Dead_g = 0
    gc_mapped = pd.DataFrame({
        "image_path": "grassclover/biomass_data/train/images/" + gc_df["image_file_name"],
        "Dry_Green_g": gc_df["dry_grass"],
        "Dry_Clover_g": gc_df["dry_clover"],
        "Dry_Dead_g": 0.0,  # GrassClover has no dead matter
        "source": "grassclover"
    })
    print(f"GrassClover images: {len(gc_mapped)}")

    # Add source column to CSIRO
    csiro_df["source"] = "csiro"

    print(f"\nGrassClover stats:")
    print(f"  Dry_Green (grass): {gc_mapped['Dry_Green_g'].mean():.1f} ± {gc_mapped['Dry_Green_g'].std():.1f}")
    print(f"  Dry_Clover: {gc_mapped['Dry_Clover_g'].mean():.1f} ± {gc_mapped['Dry_Clover_g'].std():.1f}")

    print(f"\nCSIRO stats:")
    print(f"  Dry_Green: {csiro_df['Dry_Green_g'].mean():.1f} ± {csiro_df['Dry_Green_g'].std():.1f}")
    print(f"  Dry_Clover: {csiro_df['Dry_Clover_g'].mean():.1f} ± {csiro_df['Dry_Clover_g'].std():.1f}")
    print(f"  Dry_Dead: {csiro_df['Dry_Dead_g'].mean():.1f} ± {csiro_df['Dry_Dead_g'].std():.1f}")

    # ========================================
    # MODEL DEFINITION (from V5)
    # ========================================
    class DINOv3NativeHeadFineTuned(nn.Module):
        def __init__(self, model_name, n_targets=3, hidden_dim=512, proj_dim=256,
                     dropout=0.1, num_register_tokens=4, num_query_tokens=4,
                     num_attn_heads=4, attn_dropout=0.1, gate_temp=1.0):
            super().__init__()
            self.backbone = AutoModel.from_pretrained(model_name, torch_dtype=torch.float32)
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
            self.cross_attn = nn.MultiheadAttention(proj_dim, num_attn_heads, attn_dropout, batch_first=True)
            self.cross_attn_norm = nn.LayerNorm(proj_dim)

            pooled_dim = proj_dim * 4
            self.mean_head = nn.Sequential(
                nn.Linear(pooled_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_targets)
            )
            self.logvar_head = nn.Sequential(
                nn.Linear(pooled_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_targets)
            )

        def get_param_groups(self, backbone_lr, head_lr):
            backbone_params = list(self.backbone.parameters())
            head_params = [p for n, p in self.named_parameters() if not n.startswith("backbone")]
            return [
                {"params": backbone_params, "lr": backbone_lr},
                {"params": head_params, "lr": head_lr}
            ]

        def _extract_features(self, pixel_values):
            outputs = self.backbone(pixel_values=pixel_values, output_hidden_states=True)
            hidden = outputs.last_hidden_state
            B, R = hidden.shape[0], self.num_register_tokens

            cls_token = hidden[:, 0]
            reg_tokens = hidden[:, 1:1+R]
            patch_tokens = hidden[:, 1+R:]

            cls_proj = self.proj(cls_token)
            reg_proj = self.proj(reg_tokens)
            patch_proj = self.proj(patch_tokens)

            reg_mean = reg_proj.mean(dim=1)
            gate_logits = self.patch_gate(patch_proj)
            gate_weights = F.softmax(gate_logits / self.gate_temp, dim=1)
            patch_attn = (gate_weights * patch_proj).sum(dim=1)

            kv_tokens = torch.cat([reg_proj, patch_proj], dim=1)
            queries = self.query_tokens.expand(B, -1, -1)
            attn_out, _ = self.cross_attn(queries, kv_tokens, kv_tokens)
            attn_out = self.cross_attn_norm(queries + attn_out)
            query_mean = attn_out.mean(dim=1)

            return torch.cat([cls_proj, reg_mean, patch_attn, query_mean], dim=1)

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
                'mu_left': mu_left, 'mu_center': mu_center, 'mu_right': mu_right,
                'logvar_left': logvar_left, 'logvar_center': logvar_center, 'logvar_right': logvar_right,
            }

    # ========================================
    # DATASETS
    # ========================================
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
            img_path = self.data_dir / row["image_path"]
            img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
            H, W = img.shape[:2]

            # Handle both panorama (CSIRO) and square (GrassClover) images
            if W >= 2 * H:
                crop_size = H
                left_crop = img[:, :crop_size, :]
                center_start = (W - crop_size) // 2
                center_crop = img[:, center_start:center_start + crop_size, :]
                right_crop = img[:, W - crop_size:, :]
            else:
                # Square image - use same for all streams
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
                return torch.from_numpy(crop).permute(2, 0, 1).float()

            targets = torch.tensor([row[col] for col in self.target_cols], dtype=torch.float32)
            source = row.get("source", "csiro")

            return {
                "left": process_crop(left_crop),
                "center": process_crop(center_crop),
                "right": process_crop(right_crop),
                "targets": targets,
                "source": source
            }

    def collate_fn(batch):
        return {
            "left": torch.stack([b["left"] for b in batch]),
            "center": torch.stack([b["center"] for b in batch]),
            "right": torch.stack([b["right"] for b in batch]),
            "targets": torch.stack([b["targets"] for b in batch]),
            "source": [b["source"] for b in batch]
        }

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
        return sum(weights[k] * v for k, v in zip(
            ["clover", "dead", "green", "gdm", "total"],
            [r2_clover, r2_dead, r2_green, r2_gdm, r2_total]
        ))

    def train_epoch(model, loader, optimizer, scaler, device, gc_weight=0.5):
        model.train()
        total_loss = 0

        for batch in tqdm(loader, desc="Training"):
            left = batch["left"].to(device)
            center = batch["center"].to(device)
            right = batch["right"].to(device)
            targets = batch["targets"].to(device)
            sources = batch["source"]

            optimizer.zero_grad()

            with autocast():
                outputs = model(left, center, right, training=True)

                # Compute loss with source weighting
                nll_left = gaussian_nll_loss(outputs['mu_left'], outputs['logvar_left'], targets)
                nll_center = gaussian_nll_loss(outputs['mu_center'], outputs['logvar_center'], targets)
                nll_right = gaussian_nll_loss(outputs['mu_right'], outputs['logvar_right'], targets)
                mse_fused = F.mse_loss(outputs['pred'], targets)

                # Weight GrassClover samples differently
                # For now, use same loss (can adjust later)
                loss = (nll_left + nll_center + nll_right) / 3 + mse_fused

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

    # ========================================
    # TRAINING LOOP
    # ========================================
    kfold = KFold(n_splits=CONFIG["n_folds"], shuffle=True, random_state=CONFIG["seed"])
    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(kfold.split(csiro_df)):
        if CONFIG["run_single_fold"] and fold > 0:
            print(f"\nSkipping fold {fold} (single fold mode)")
            continue

        print(f"\n{'='*60}\nFOLD {fold}\n{'='*60}")

        # CSIRO train/val split
        csiro_train = csiro_df.iloc[train_idx]
        csiro_val = csiro_df.iloc[val_idx]

        # Combine CSIRO train with ALL GrassClover for training
        combined_train = pd.concat([csiro_train, gc_mapped], ignore_index=True)
        print(f"Training: {len(csiro_train)} CSIRO + {len(gc_mapped)} GrassClover = {len(combined_train)} total")
        print(f"Validation: {len(csiro_val)} CSIRO only")

        train_loader = DataLoader(
            BiomassDataset3Stream(combined_train, data_path, CONFIG["img_size"], True),
            CONFIG["batch_size"], shuffle=True, num_workers=4, pin_memory=True,
            collate_fn=collate_fn
        )
        val_loader = DataLoader(
            BiomassDataset3Stream(csiro_val, data_path, CONFIG["img_size"], False),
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

        best_r2, best_state, patience_counter = -float("inf"), None, 0

        for epoch in range(CONFIG["epochs"]):
            print(f"\nEpoch {epoch+1}/{CONFIG['epochs']}")
            train_loss = train_epoch(model, train_loader, optimizer, scaler, device, CONFIG["grassclover_weight"])
            val_r2 = validate(model, val_loader, device)
            scheduler.step()

            print(f"Train Loss: {train_loss:.4f}, Val R2: {val_r2:.4f}")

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

        fold_results.append(best_r2)
        print(f"\nFold {fold} Best R2: {best_r2:.4f}")

        # Save weights if good
        if best_state and best_r2 > 0.75:
            save_path = data_path / f"dinov3_joint_grassclover_fold{fold}.pth"
            torch.save(best_state, save_path)
            vol.commit()
            print(f"Saved weights to {save_path}")

        del model, optimizer, scheduler
        gc.collect()
        torch.cuda.empty_cache()

    print("\n" + "=" * 60)
    print("JOINT TRAINING COMPLETE")
    print("=" * 60)
    print(f"Fold R2: {fold_results}")
    if fold_results:
        print(f"Mean R2: {np.mean(fold_results):.4f}")

    return {"fold_results": fold_results, "mean_r2": float(np.mean(fold_results)) if fold_results else 0}


@app.local_entrypoint()
def main():
    result = train_joint.remote()
    print(f"\nResults: {result}")
