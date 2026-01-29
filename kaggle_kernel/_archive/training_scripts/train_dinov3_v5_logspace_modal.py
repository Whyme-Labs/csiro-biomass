"""
DINOv3 V5 with LOG-SPACE LOSS
=============================
Key fix: Train with loss on log1p(targets) to match evaluation metric.

Competition uses: R² on log(1+y) transformed targets
Our previous training: MSE on raw targets (MISMATCH!)

This should better align training objective with evaluation metric.
"""

import modal
import os

# Modal setup
vol = modal.Volume.from_name("biomass-data", create_if_missing=True)
DATA_DIR = "/data"

image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install(
        "torch>=2.0.0",
        "torchvision",
        "timm>=1.0.0",
        "transformers>=4.40.0",
        "pandas",
        "numpy",
        "opencv-python-headless",
        "scikit-learn",
        "tqdm",
        "einops",
    )
)

app = modal.App("dinov3-v5-logspace", image=image)


@app.function(
    gpu="A100",
    timeout=14400,  # 4 hours
    volumes={DATA_DIR: vol},
)
def train_logspace():
    """Train DINOv3 V5 with log-space loss."""

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    import pandas as pd
    import numpy as np
    import cv2
    from pathlib import Path
    from sklearn.model_selection import KFold
    from sklearn.metrics import r2_score
    from tqdm import tqdm
    import json
    import gc

    device = torch.device("cuda")
    data_dir = Path(DATA_DIR)

    # Config - same as V5 but with log-space loss
    CONFIG = {
        "seed": 42,
        "n_folds": 5,
        "epochs": 15,
        "batch_size": 4,
        "backbone_lr": 1e-5,
        "head_lr": 1e-3,
        "weight_decay": 1e-5,
        "img_size": 512,
        "patience": 10,
        "n_targets": 3,
        "hidden_dim": 512,
        "proj_dim": 256,
        "dropout": 0.1,
        "num_register_tokens": 4,
        "num_query_tokens": 4,
        "num_attn_heads": 8,
        "attn_dropout": 0.1,
        "gate_temp": 1.0,
        "unfreeze_layers": 4,
    }

    print("=" * 60)
    print("DINOv3 V5 with LOG-SPACE LOSS")
    print("=" * 60)
    print(f"Key change: Loss computed on log1p(targets)")
    print(f"Config: {json.dumps(CONFIG, indent=2)}")

    # ========================================================================
    # Dataset
    # ========================================================================
    class BiomassDataset3Stream(Dataset):
        def __init__(self, df, data_dir, img_size=512, augment=False):
            self.df = df.reset_index(drop=True)
            self.data_dir = Path(data_dir)
            self.img_size = img_size
            self.augment = augment
            self.mean = np.array([0.485, 0.456, 0.406])
            self.std = np.array([0.229, 0.224, 0.225])

        def __len__(self):
            return len(self.df)

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            img_path = self.data_dir / row["image_path"]

            img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
            H, W = img.shape[:2]

            if W >= 2 * H:
                crop_size = H
                left = img[:, :crop_size, :]
                center_start = (W - crop_size) // 2
                center = img[:, center_start:center_start + crop_size, :]
                right = img[:, W - crop_size:, :]
            else:
                left = center = right = img

            def process(crop):
                crop = cv2.resize(crop, (self.img_size, self.img_size))
                if self.augment and np.random.random() > 0.5:
                    crop = np.fliplr(crop).copy()
                crop = (crop.astype(np.float32) / 255.0 - self.mean) / self.std
                return torch.from_numpy(crop.transpose(2, 0, 1)).float()

            targets = torch.tensor([
                row["Dry_Clover_g"],
                row["Dry_Dead_g"],
                row["Dry_Green_g"],
            ], dtype=torch.float32)

            return {
                "left": process(left),
                "center": process(center),
                "right": process(right),
                "targets": targets,
            }

    # ========================================================================
    # Model - Same architecture as V5
    # ========================================================================
    class DINOv3NativeHeadFineTuned(nn.Module):
        def __init__(self, backbone_path, n_targets=3, hidden_dim=512, proj_dim=256,
                     dropout=0.1, num_register_tokens=4, num_query_tokens=4,
                     num_attn_heads=8, attn_dropout=0.1, gate_temp=1.0):
            super().__init__()

            from transformers import AutoModel

            print(f"Loading DINOv2-Giant from {backbone_path}...")
            self.backbone = AutoModel.from_pretrained(backbone_path)
            self.embed_dim = self.backbone.config.hidden_size
            self.num_hidden_layers = self.backbone.config.num_hidden_layers

            print(f"DINOv2 embed_dim: {self.embed_dim}")
            print(f"DINOv2 num_hidden_layers: {self.num_hidden_layers}")

            # Query tokens for cross-attention
            self.query_tokens = nn.Parameter(torch.randn(1, num_query_tokens, proj_dim) * 0.02)

            # Project backbone features
            self.feat_proj = nn.Linear(self.embed_dim, proj_dim)

            # Cross-attention
            self.cross_attn = nn.MultiheadAttention(
                embed_dim=proj_dim,
                num_heads=num_attn_heads,
                dropout=attn_dropout,
                batch_first=True,
            )

            # Regression head
            self.head = nn.Sequential(
                nn.LayerNorm(proj_dim),
                nn.Linear(proj_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_targets),
            )

            # Variance head for uncertainty
            self.logvar_head = nn.Sequential(
                nn.LayerNorm(proj_dim),
                nn.Linear(proj_dim, n_targets),
            )

            # View gating
            self.gate_temp = gate_temp
            self.view_gate = nn.Sequential(
                nn.Linear(proj_dim * 3, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, 3),
            )

            self._setup_freezing()

        def _setup_freezing(self):
            # Freeze embeddings
            for param in self.backbone.embeddings.parameters():
                param.requires_grad = False

            # Find the encoder layers (different HF models use different attr names)
            if hasattr(self.backbone.encoder, 'layer'):
                layers = self.backbone.encoder.layer
            elif hasattr(self.backbone.encoder, 'layers'):
                layers = self.backbone.encoder.layers
            else:
                raise AttributeError("Could not find encoder layers")

            num_layers = len(layers)
            unfreeze_from = num_layers - CONFIG["unfreeze_layers"]
            print(f"Freezing layers 0-{unfreeze_from-1}, unfreezing layers {unfreeze_from}-{num_layers-1}")

            for i, layer in enumerate(layers):
                if i < unfreeze_from:
                    for param in layer.parameters():
                        param.requires_grad = False

        def forward_single(self, x):
            outputs = self.backbone(x, output_hidden_states=True)
            features = outputs.last_hidden_state  # [B, N, D]

            # Project
            features = self.feat_proj(features)  # [B, N, proj_dim]

            # Cross-attention with query tokens
            B = features.shape[0]
            queries = self.query_tokens.expand(B, -1, -1)
            attended, _ = self.cross_attn(queries, features, features)

            # Pool query tokens
            pooled = attended.mean(dim=1)  # [B, proj_dim]

            return pooled

        def forward(self, left, center, right):
            feat_left = self.forward_single(left)
            feat_center = self.forward_single(center)
            feat_right = self.forward_single(right)

            # Predictions for each view
            pred_left = self.head(feat_left)
            pred_center = self.head(feat_center)
            pred_right = self.head(feat_right)

            logvar_left = self.logvar_head(feat_left)
            logvar_center = self.logvar_head(feat_center)
            logvar_right = self.logvar_head(feat_right)

            # Gating weights
            concat_feat = torch.cat([feat_left, feat_center, feat_right], dim=-1)
            gate_logits = self.view_gate(concat_feat) / self.gate_temp
            gate_weights = F.softmax(gate_logits, dim=-1)

            # Weighted fusion
            pred_fused = (
                gate_weights[:, 0:1] * pred_left +
                gate_weights[:, 1:2] * pred_center +
                gate_weights[:, 2:3] * pred_right
            )

            return {
                'pred': pred_fused,
                'mu_left': pred_left,
                'mu_center': pred_center,
                'mu_right': pred_right,
                'logvar_left': logvar_left,
                'logvar_center': logvar_center,
                'logvar_right': logvar_right,
                'gate_weights': gate_weights,
            }

    # ========================================================================
    # Log-Space Loss Function (KEY CHANGE!)
    # ========================================================================
    def log_space_mse_loss(pred, target):
        """MSE loss computed in log1p space to match evaluation metric."""
        # Ensure non-negative predictions
        pred_clipped = F.softplus(pred)  # Smooth non-negative transformation

        # Transform to log space
        pred_log = torch.log1p(pred_clipped)
        target_log = torch.log1p(target)

        # MSE in log space
        return F.mse_loss(pred_log, target_log)

    def gaussian_nll_loss_logspace(mu, logvar, target):
        """Gaussian NLL in log space."""
        mu_clipped = F.softplus(mu)
        mu_log = torch.log1p(mu_clipped)
        target_log = torch.log1p(target)

        var = torch.exp(logvar) + 1e-6
        loss = 0.5 * (logvar + (target_log - mu_log) ** 2 / var)
        return loss.mean()

    # ========================================================================
    # Training
    # ========================================================================
    def train_epoch(model, loader, optimizer, scaler, device):
        model.train()
        total_loss = 0

        for batch in tqdm(loader, desc="Training"):
            left = batch["left"].to(device)
            center = batch["center"].to(device)
            right = batch["right"].to(device)
            targets = batch["targets"].to(device)

            optimizer.zero_grad()

            with torch.cuda.amp.autocast():
                outputs = model(left, center, right)

                # LOG-SPACE LOSS (KEY CHANGE!)
                nll_left = gaussian_nll_loss_logspace(outputs['mu_left'], outputs['logvar_left'], targets)
                nll_center = gaussian_nll_loss_logspace(outputs['mu_center'], outputs['logvar_center'], targets)
                nll_right = gaussian_nll_loss_logspace(outputs['mu_right'], outputs['logvar_right'], targets)

                mse_fused = log_space_mse_loss(outputs['pred'], targets)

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
        all_preds = []
        all_targets = []

        for batch in tqdm(loader, desc="Validating"):
            left = batch["left"].to(device)
            center = batch["center"].to(device)
            right = batch["right"].to(device)
            targets = batch["targets"]

            with torch.cuda.amp.autocast():
                outputs = model(left, center, right)
                preds = outputs['pred']

            # Apply softplus to ensure non-negative
            preds = F.softplus(preds)
            all_preds.append(preds.cpu())
            all_targets.append(targets)

        preds = torch.cat(all_preds, dim=0).numpy()
        targets = torch.cat(all_targets, dim=0).numpy()

        # Clip predictions
        preds = np.clip(preds, 0, None)

        # Compute R² in log space (matching evaluation metric!)
        r2_clover = r2_score(np.log1p(targets[:, 0]), np.log1p(preds[:, 0]))
        r2_dead = r2_score(np.log1p(targets[:, 1]), np.log1p(preds[:, 1]))
        r2_green = r2_score(np.log1p(targets[:, 2]), np.log1p(preds[:, 2]))

        # Derived targets
        true_gdm = targets[:, 0] + targets[:, 2]
        pred_gdm = preds[:, 0] + preds[:, 2]
        r2_gdm = r2_score(np.log1p(true_gdm), np.log1p(pred_gdm))

        true_total = targets.sum(axis=1)
        pred_total = preds.sum(axis=1)
        r2_total = r2_score(np.log1p(true_total), np.log1p(pred_total))

        # Weighted average (same as competition)
        weights = {"Clover": 1, "Dead": 1, "Green": 1, "GDM": 1, "Total": 1}
        total_weight = sum(weights.values())
        r2 = (weights["Clover"] * r2_clover +
              weights["Dead"] * r2_dead +
              weights["Green"] * r2_green +
              weights["GDM"] * r2_gdm +
              weights["Total"] * r2_total) / total_weight

        return r2

    # ========================================================================
    # Main Training Loop
    # ========================================================================
    # Load data
    raw_df = pd.read_csv(data_dir / "train.csv")

    # Pivot to wide format
    data_list = []
    for img_path in raw_df["image_path"].unique():
        img_rows = raw_df[raw_df["image_path"] == img_path]
        row_data = {"image_path": img_path}
        for _, row in img_rows.iterrows():
            row_data[row["target_name"]] = row["target"]
        if all(t in row_data for t in ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]):
            data_list.append(row_data)

    img_df = pd.DataFrame(data_list)
    print(f"\nTraining images: {len(img_df)}")

    # K-Fold training
    kf = KFold(n_splits=CONFIG["n_folds"], shuffle=True, random_state=CONFIG["seed"])
    fold_results = []
    md5_manifest = {}

    for fold, (train_idx, val_idx) in enumerate(kf.split(img_df)):
        print(f"\n{'='*60}")
        print(f"Fold {fold + 1}/{CONFIG['n_folds']}")
        print(f"{'='*60}")

        train_df = img_df.iloc[train_idx]
        val_df = img_df.iloc[val_idx]
        print(f"Train: {len(train_df)}, Val: {len(val_df)}")

        # Dataloaders
        train_ds = BiomassDataset3Stream(train_df, data_dir, CONFIG["img_size"], augment=True)
        val_ds = BiomassDataset3Stream(val_df, data_dir, CONFIG["img_size"], augment=False)

        train_loader = DataLoader(train_ds, batch_size=CONFIG["batch_size"], shuffle=True, num_workers=4)
        val_loader = DataLoader(val_ds, batch_size=CONFIG["batch_size"], shuffle=False, num_workers=4)

        # Model - Use HuggingFace model directly
        model_name = "facebook/dinov2-giant"
        model = DINOv3NativeHeadFineTuned(
            model_name,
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

        # Optimizer
        backbone_params = [p for n, p in model.named_parameters() if "backbone" in n and p.requires_grad]
        head_params = [p for n, p in model.named_parameters() if "backbone" not in n and p.requires_grad]

        optimizer = torch.optim.AdamW([
            {"params": backbone_params, "lr": CONFIG["backbone_lr"]},
            {"params": head_params, "lr": CONFIG["head_lr"]},
        ], weight_decay=CONFIG["weight_decay"])

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CONFIG["epochs"], eta_min=1e-7)
        scaler = torch.cuda.amp.GradScaler()

        best_r2 = -float("inf")
        best_state = None
        patience_counter = 0

        for epoch in range(CONFIG["epochs"]):
            print(f"\nEpoch {epoch + 1}/{CONFIG['epochs']}")

            train_loss = train_epoch(model, train_loader, optimizer, scaler, device)
            val_r2 = validate(model, val_loader, device)

            scheduler.step()

            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Val R2 (log-space): {val_r2:.4f}")

            if val_r2 > best_r2:
                best_r2 = val_r2
                patience_counter = 0
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                print(f"  New best! R2 = {best_r2:.4f}")
            else:
                patience_counter += 1
                if patience_counter >= CONFIG["patience"]:
                    print(f"  Early stopping at epoch {epoch + 1}")
                    break

        fold_results.append(best_r2)
        print(f"\nFold {fold + 1} Best R2: {best_r2:.4f}")

        # Save weights
        save_path = data_dir / f"dinov3_v5_logspace_fold{fold}.pth"
        torch.save(best_state, save_path)

        import hashlib
        with open(save_path, "rb") as f:
            md5_hash = hashlib.md5(f.read()).hexdigest()
        md5_manifest[f"fold{fold}"] = {"md5": md5_hash, "r2": float(best_r2)}

        vol.commit()
        print(f"  Saved: {save_path}")

        # Clear memory
        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Summary
    print("\n" + "=" * 60)
    print("FINAL RESULTS - LOG-SPACE TRAINING")
    print("=" * 60)
    print(f"Fold R2 scores: {fold_results}")
    print(f"Mean R2: {np.mean(fold_results):.4f} ± {np.std(fold_results):.4f}")
    print(f"\nBaseline V5 (raw MSE): CV=0.82, LB=0.72")
    print(f"Log-space V5: CV={np.mean(fold_results):.4f}")

    # Save manifest
    manifest = {
        "model": "dinov3_v5_logspace",
        "config": CONFIG,
        "fold_results": fold_results,
        "mean_r2": float(np.mean(fold_results)),
        "files": md5_manifest,
    }
    with open(data_dir / "dinov3_v5_logspace_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    vol.commit()

    return manifest


@app.local_entrypoint()
def main():
    results = train_logspace.remote()
    print("\nResults:", json.dumps(results, indent=2))
