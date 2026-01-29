"""
DINOv3 V5 Knowledge Distillation Training
==========================================
Train a new model using soft targets from the 5-fold ensemble OOF predictions.
This can improve generalization by learning from smoother label distributions.
"""

import modal

vol = modal.Volume.from_name("biomass-data")
app = modal.App("dinov3-v5-kd")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1-mesa-glx", "libglib2.0-0")
    .pip_install(
        "torch>=2.0.0",
        "torchvision",
        "numpy",
        "pandas",
        "scikit-learn",
        "opencv-python-headless",
        "tqdm",
        "transformers>=4.56.0",
        "safetensors",
        "huggingface_hub",
    )
)

DATA_DIR = "/data"


@app.function(
    image=image,
    gpu="A100",
    timeout=21600,  # 6 hours for all 5 folds
    volumes={DATA_DIR: vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def train_kd():
    import os
    import json
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import numpy as np
    import pandas as pd
    import cv2
    from pathlib import Path
    from sklearn.model_selection import KFold
    from torch.utils.data import Dataset, DataLoader
    from tqdm import tqdm
    import hashlib

    device = torch.device("cuda")

    # Config
    CONFIG = {
        "seed": 42,
        "n_folds": 5,
        "epochs": 25,
        "batch_size": 2,
        "grad_accum_steps": 3,  # Effective batch size = 6
        "backbone_lr": 5e-6,
        "head_lr": 1e-3,
        "weight_decay": 1e-4,
        "img_size": 576,
        "patience": 10,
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
        # KD specific
        "kd_alpha": 0.5,  # Weight for soft targets (0.5 = equal weight)
        "kd_temperature": 1.0,  # Temperature for softening (1.0 = no change for regression)
    }

    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])

    print("=" * 60)
    print("DINOv3 V5 Knowledge Distillation Training")
    print("=" * 60)
    print(f"KD Alpha: {CONFIG['kd_alpha']} (soft target weight)")
    print(f"Device: {device}")

    # Model Definition (same as original)
    class DINOv3NativeHeadFineTuned(nn.Module):
        def __init__(self, model_name, n_targets=3, hidden_dim=512, proj_dim=256,
                     dropout=0.1, num_register_tokens=4, num_query_tokens=4,
                     num_attn_heads=4, attn_dropout=0.1, gate_temp=1.0):
            super().__init__()

            from transformers import AutoModel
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
                embed_dim=proj_dim,
                num_heads=num_attn_heads,
                dropout=attn_dropout,
                batch_first=True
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

        def _extract_features(self, pixel_values):
            outputs = self.backbone(pixel_values=pixel_values, output_hidden_states=True)
            hidden = outputs.last_hidden_state
            B = hidden.shape[0]
            R = self.num_register_tokens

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

            pooled = torch.cat([cls_proj, reg_mean, patch_attn, query_mean], dim=1)
            return pooled

        def forward(self, left_img, center_img, right_img):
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
            return mu_fused

    # Dataset with soft targets - MUST MATCH original V5 preprocessing exactly!
    class BiomassKDDataset(Dataset):
        def __init__(self, df, oof_predictions, data_path, img_size, augment=False):
            self.df = df.reset_index(drop=True)
            self.oof_predictions = oof_predictions
            self.data_path = data_path
            self.img_size = img_size
            self.augment = augment
            self.target_cols = ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]

        def __len__(self):
            return len(self.df)

        def _to_tensor(self, view):
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            view = cv2.resize(view, (self.img_size, self.img_size))
            view = view.astype(np.float32) / 255.0
            view = (view - mean) / std
            view = view.transpose(2, 0, 1)
            return torch.from_numpy(view).float()

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            img_path = self.data_path / row["image_path"]

            img = cv2.imread(str(img_path))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            H, W = img.shape[:2]

            # CRITICAL: Same cropping logic as original V5 training!
            # Uses H x H square crops with overlapping regions
            if W >= 2 * H:
                crop_size = H
                left = img[:, :crop_size, :]
                center_start = (W - crop_size) // 2
                center = img[:, center_start:center_start + crop_size, :]
                right = img[:, W - crop_size:, :]
            else:
                left = img.copy()
                center = img.copy()
                right = img.copy()

            # Augmentation - horizontal flip swaps left/right crops
            if self.augment and np.random.random() > 0.5:
                left, center, right = (
                    right[:, ::-1, :].copy(),
                    center[:, ::-1, :].copy(),
                    left[:, ::-1, :].copy()
                )

            # Hard targets (ground truth)
            hard_targets = torch.tensor([row[col] for col in self.target_cols], dtype=torch.float32)

            # Soft targets (OOF predictions)
            oof = self.oof_predictions.get(row["image_path"], None)
            if oof:
                soft_targets = torch.tensor([
                    oof["pred_clover"],
                    oof["pred_dead"],
                    oof["pred_green"]
                ], dtype=torch.float32)
            else:
                # Fallback to hard targets if no OOF prediction
                soft_targets = hard_targets.clone()

            return {
                "left": self._to_tensor(left),
                "center": self._to_tensor(center),
                "right": self._to_tensor(right),
                "hard_targets": hard_targets,
                "soft_targets": soft_targets,
            }

    def collate_fn(batch):
        left = torch.stack([b["left"] for b in batch])
        center = torch.stack([b["center"] for b in batch])
        right = torch.stack([b["right"] for b in batch])
        hard_targets = torch.stack([b["hard_targets"] for b in batch])
        soft_targets = torch.stack([b["soft_targets"] for b in batch])
        return {
            "left": left,
            "center": center,
            "right": right,
            "hard_targets": hard_targets,
            "soft_targets": soft_targets,
        }

    # Load data
    data_path = Path(DATA_DIR)
    raw_df = pd.read_csv(data_path / "train.csv")

    # Load OOF predictions
    with open(data_path / "dinov3_v5_oof_predictions.json", "r") as f:
        oof_predictions = json.load(f)
    print(f"Loaded OOF predictions for {len(oof_predictions)} images")

    # Prepare image-level data
    img_data = []
    targets = ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]
    for img_path in raw_df["image_path"].unique():
        img_rows = raw_df[raw_df["image_path"] == img_path]
        first_row = img_rows.iloc[0]
        row_data = {"image_path": img_path, "State": first_row["State"]}

        available_targets = img_rows["target_name"].values
        if all(t in available_targets for t in targets):
            for t in targets:
                row_data[t] = img_rows[img_rows["target_name"] == t]["target"].values[0]
            img_data.append(row_data)

    df = pd.DataFrame(img_data)
    print(f"Total images: {len(df)}")

    # KFold training
    kfold = KFold(n_splits=CONFIG["n_folds"], shuffle=True, random_state=CONFIG["seed"])
    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(kfold.split(df)):
        # Skip already trained folds
        save_path = Path(DATA_DIR) / f"dinov3_v5_kd_fold{fold}.pth"
        if save_path.exists():
            print(f"\n{'='*60}")
            print(f"Fold {fold} - SKIPPING (weights already exist)")
            print(f"{'='*60}")
            continue

        print(f"\n{'='*60}")
        print(f"Fold {fold}")
        print(f"{'='*60}")

        train_df = df.iloc[train_idx]
        val_df = df.iloc[val_idx]
        print(f"Train: {len(train_df)}, Val: {len(val_df)}")

        train_dataset = BiomassKDDataset(train_df, oof_predictions, data_path, CONFIG["img_size"], augment=True)
        val_dataset = BiomassKDDataset(val_df, oof_predictions, data_path, CONFIG["img_size"], augment=False)

        train_loader = DataLoader(train_dataset, batch_size=CONFIG["batch_size"], shuffle=True,
                                  num_workers=4, collate_fn=collate_fn, pin_memory=True)
        val_loader = DataLoader(val_dataset, batch_size=CONFIG["batch_size"], shuffle=False,
                                num_workers=4, collate_fn=collate_fn, pin_memory=True)

        # Create model
        model = DINOv3NativeHeadFineTuned(
            model_name=CONFIG["model_name"],
            n_targets=CONFIG["n_targets"],
            hidden_dim=CONFIG["hidden_dim"],
            proj_dim=CONFIG["proj_dim"],
            dropout=CONFIG["dropout"],
            num_register_tokens=CONFIG["num_register_tokens"],
            num_query_tokens=CONFIG["num_query_tokens"],
            num_attn_heads=CONFIG["num_attn_heads"],
            attn_dropout=CONFIG["attn_dropout"],
            gate_temp=CONFIG["gate_temp"],
        )
        model = model.to(device)

        # Enable gradient checkpointing to save memory
        model.backbone.gradient_checkpointing_enable()

        # Optimizer
        backbone_params = list(model.backbone.parameters())
        head_params = [p for n, p in model.named_parameters() if "backbone" not in n]

        optimizer = torch.optim.AdamW([
            {"params": backbone_params, "lr": CONFIG["backbone_lr"]},
            {"params": head_params, "lr": CONFIG["head_lr"]},
        ], weight_decay=CONFIG["weight_decay"])

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=CONFIG["epochs"], eta_min=1e-7
        )

        best_val_loss = float("inf")
        best_model_state = None
        patience_counter = 0

        grad_accum_steps = CONFIG["grad_accum_steps"]

        for epoch in range(CONFIG["epochs"]):
            # Training
            model.train()
            train_loss = 0
            train_hard_loss = 0
            train_soft_loss = 0
            optimizer.zero_grad()

            for batch_idx, batch in enumerate(tqdm(train_loader, desc=f"Epoch {epoch+1} Train", leave=False)):
                left = batch["left"].to(device)
                center = batch["center"].to(device)
                right = batch["right"].to(device)
                hard_targets = batch["hard_targets"].to(device)
                soft_targets = batch["soft_targets"].to(device)

                preds = model(left, center, right)

                # KD Loss: combination of hard and soft targets
                hard_loss = F.mse_loss(preds, hard_targets)
                soft_loss = F.mse_loss(preds, soft_targets)

                # Combined loss (scaled for gradient accumulation)
                alpha = CONFIG["kd_alpha"]
                loss = ((1 - alpha) * hard_loss + alpha * soft_loss) / grad_accum_steps

                loss.backward()

                if (batch_idx + 1) % grad_accum_steps == 0 or (batch_idx + 1) == len(train_loader):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    optimizer.zero_grad()

                train_loss += loss.item() * grad_accum_steps
                train_hard_loss += hard_loss.item()
                train_soft_loss += soft_loss.item()

            scheduler.step()

            train_loss /= len(train_loader)
            train_hard_loss /= len(train_loader)
            train_soft_loss /= len(train_loader)

            # Validation
            model.eval()
            val_preds = []
            val_targets = []

            with torch.no_grad():
                for batch in val_loader:
                    left = batch["left"].to(device)
                    center = batch["center"].to(device)
                    right = batch["right"].to(device)
                    hard_targets = batch["hard_targets"]

                    preds = model(left, center, right).cpu()
                    val_preds.append(preds)
                    val_targets.append(hard_targets)

            val_preds = torch.cat(val_preds).numpy()
            val_targets = torch.cat(val_targets).numpy()

            # Calculate R²
            from sklearn.metrics import r2_score
            val_r2 = r2_score(val_targets.flatten(), val_preds.flatten())
            val_mse = np.mean((val_preds - val_targets) ** 2)

            print(f"Epoch {epoch+1}: Train Loss={train_loss:.4f} (hard={train_hard_loss:.4f}, soft={train_soft_loss:.4f}), Val R²={val_r2:.4f}")

            # Early stopping based on validation R²
            if val_mse < best_val_loss:
                best_val_loss = val_mse
                best_val_r2 = val_r2
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= CONFIG["patience"]:
                    print(f"Early stopping at epoch {epoch+1}")
                    break

        # Save best model
        save_path = data_path / f"dinov3_v5_kd_fold{fold}.pth"
        torch.save(best_model_state, save_path)
        print(f"Saved fold {fold} with Val R²={best_val_r2:.4f}")

        fold_results.append({
            "fold": fold,
            "val_r2": float(best_val_r2),
            "val_mse": float(best_val_loss),
        })

        # Cleanup
        del model, optimizer
        torch.cuda.empty_cache()

    # Save manifest
    manifest = {
        "model": "dinov3_v5_kd",
        "kd_alpha": CONFIG["kd_alpha"],
        "fold_results": fold_results,
        "mean_r2": np.mean([r["val_r2"] for r in fold_results]),
    }
    with open(data_path / "dinov3_v5_kd_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    vol.commit()
    print(f"\n{'='*60}")
    print(f"Training Complete!")
    print(f"Mean CV R²: {manifest['mean_r2']:.4f}")
    print(f"{'='*60}")

    return manifest


@app.local_entrypoint()
def main():
    result = train_kd.remote()
    print(f"\nResult: {result}")
