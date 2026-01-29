"""
DINOv2 Multi-Task with NDVI as Privileged Information
======================================================
Key idea: NDVI is available in training but NOT in test.
Use it as an auxiliary task to force backbone to learn vegetation features.

Multi-task heads:
- Head A: Biomass targets (Dry_Clover_g, Dry_Dead_g, Dry_Green_g)
- Head B: NDVI prediction (auxiliary - discarded at inference)

Uses uncertainty weighting (learned task weights) instead of manual λ.
"""

import modal
import os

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

app = modal.App("dinov3-multitask-ndvi", image=image)


@app.function(
    gpu="A100",
    timeout=14400,
    volumes={DATA_DIR: vol},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def train_multitask():
    """Train DINOv2 with multi-task learning (biomass + NDVI)."""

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
    import hashlib
    import shutil

    device = torch.device("cuda")
    data_dir = Path(DATA_DIR)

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
        "n_biomass_targets": 3,  # Dry_Clover_g, Dry_Dead_g, Dry_Green_g
        "n_ndvi_targets": 1,      # NDVI (auxiliary)
        "hidden_dim": 512,
        "proj_dim": 256,
        "dropout": 0.1,
        "unfreeze_layers": 4,
        "model_name": "facebook/dinov3-vitl16-pretrain-lvd1689m",  # Use giant like baseline
    }

    print("=" * 60)
    print("DINOv3 MULTI-TASK with NDVI as Privileged Information")
    print("=" * 60)
    print("Strategy: Predict biomass + NDVI, discard NDVI head at inference")
    print(f"Config: {json.dumps(CONFIG, indent=2)}")

    # ========================================================================
    # Dataset with NDVI
    # ========================================================================
    class BiomassNDVIDataset(Dataset):
        """Dataset that returns both biomass targets AND NDVI."""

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

            # 3-stream crops (left, center, right)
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

            # Biomass targets
            biomass_targets = torch.tensor([
                row["Dry_Clover_g"],
                row["Dry_Dead_g"],
                row["Dry_Green_g"],
            ], dtype=torch.float32)

            # NDVI (privileged information - auxiliary target)
            ndvi = torch.tensor([row["Pre_GSHH_NDVI"]], dtype=torch.float32)

            return {
                "left": process(left),
                "center": process(center),
                "right": process(right),
                "biomass": biomass_targets,
                "ndvi": ndvi,
            }

    # ========================================================================
    # Model with Multi-Task Heads
    # ========================================================================
    class DINOv2MultiTask(nn.Module):
        """
        DINOv2 with two heads:
        - Head A: Biomass prediction (main task)
        - Head B: NDVI prediction (auxiliary task, discarded at inference)

        Uses uncertainty weighting for automatic task balancing.
        """

        def __init__(self, model_name, n_biomass=3, n_ndvi=1, hidden_dim=512,
                     proj_dim=256, dropout=0.1, unfreeze_layers=4):
            super().__init__()

            from transformers import AutoModel

            print(f"Loading DINOv3 from {model_name}...")
            self.backbone = AutoModel.from_pretrained(model_name)
            self.embed_dim = self.backbone.config.hidden_size
            self.num_layers = self.backbone.config.num_hidden_layers

            print(f"  Embed dim: {self.embed_dim}")
            print(f"  Num layers: {self.num_layers}")

            # Feature projection
            self.feat_proj = nn.Sequential(
                nn.Linear(self.embed_dim, proj_dim),
                nn.LayerNorm(proj_dim),
                nn.GELU(),
            )

            # View gating (for 3-stream)
            self.view_gate = nn.Sequential(
                nn.Linear(proj_dim * 3, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, 3),
            )

            # HEAD A: Biomass (main task)
            self.biomass_head = nn.Sequential(
                nn.Linear(proj_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_biomass),
            )

            # HEAD B: NDVI (auxiliary task - privileged info)
            self.ndvi_head = nn.Sequential(
                nn.Linear(proj_dim, hidden_dim // 2),
                nn.LayerNorm(hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, n_ndvi),
            )

            # Uncertainty weighting parameters (learned log-variance for each task)
            # log_var = log(σ²), loss weight = 1/(2σ²) = exp(-log_var)/2
            self.log_var_biomass = nn.Parameter(torch.zeros(1))  # log(σ²) for biomass
            self.log_var_ndvi = nn.Parameter(torch.zeros(1))     # log(σ²) for NDVI

            self._setup_freezing(unfreeze_layers)

        def _setup_freezing(self, unfreeze_layers):
            # Freeze embeddings
            if hasattr(self.backbone, 'embeddings'):
                for param in self.backbone.embeddings.parameters():
                    param.requires_grad = False

            # Find encoder layers - handle different model structures
            layers = None

            # DINOv2 style: backbone.encoder.layer or backbone.encoder.layers
            if hasattr(self.backbone, 'encoder'):
                if hasattr(self.backbone.encoder, 'layer'):
                    layers = self.backbone.encoder.layer
                elif hasattr(self.backbone.encoder, 'layers'):
                    layers = self.backbone.encoder.layers

            # DINOv3 style: backbone.blocks or direct layers attribute
            if layers is None:
                if hasattr(self.backbone, 'blocks'):
                    layers = self.backbone.blocks
                elif hasattr(self.backbone, 'layers'):
                    layers = self.backbone.layers
                elif hasattr(self.backbone, 'layer'):
                    layers = self.backbone.layer

            if layers is None:
                # Debug: print available attributes
                print(f"  WARNING: Could not find encoder layers automatically")
                print(f"  Backbone type: {type(self.backbone).__name__}")
                print(f"  Backbone attributes: {[a for a in dir(self.backbone) if not a.startswith('_')]}")
                # Fallback: just freeze nothing except embeddings
                print(f"  Fallback: Only freezing embeddings, training all other layers")
                return

            num_layers = len(layers)
            unfreeze_from = num_layers - unfreeze_layers
            print(f"  Freezing layers 0-{unfreeze_from-1}, unfreezing {unfreeze_from}-{num_layers-1}")

            for i, layer in enumerate(layers):
                if i < unfreeze_from:
                    for param in layer.parameters():
                        param.requires_grad = False

        def forward_single(self, x):
            """Process single view through backbone."""
            outputs = self.backbone(x)
            # Use CLS token
            cls_token = outputs.last_hidden_state[:, 0]
            return self.feat_proj(cls_token)

        def forward(self, left, center, right):
            """Forward pass with 3 views."""
            feat_left = self.forward_single(left)
            feat_center = self.forward_single(center)
            feat_right = self.forward_single(right)

            # View gating
            concat = torch.cat([feat_left, feat_center, feat_right], dim=-1)
            gate_logits = self.view_gate(concat)
            gate_weights = F.softmax(gate_logits, dim=-1)

            # Weighted fusion
            stacked = torch.stack([feat_left, feat_center, feat_right], dim=1)
            fused = (stacked * gate_weights.unsqueeze(-1)).sum(dim=1)

            # Two heads
            biomass_pred = self.biomass_head(fused)
            ndvi_pred = self.ndvi_head(fused)

            return {
                "biomass": biomass_pred,
                "ndvi": ndvi_pred,
                "log_var_biomass": self.log_var_biomass,
                "log_var_ndvi": self.log_var_ndvi,
            }

    # ========================================================================
    # Uncertainty-Weighted Multi-Task Loss
    # ========================================================================
    def multitask_loss(outputs, biomass_targets, ndvi_targets):
        """
        Uncertainty-weighted multi-task loss.

        L = (1/2σ²_biomass) * L_biomass + (1/2σ²_ndvi) * L_ndvi + log(σ_biomass) + log(σ_ndvi)

        This automatically balances task weights based on learned uncertainty.
        """
        biomass_pred = outputs["biomass"]
        ndvi_pred = outputs["ndvi"]
        log_var_biomass = outputs["log_var_biomass"]
        log_var_ndvi = outputs["log_var_ndvi"]

        # MSE losses
        loss_biomass = F.mse_loss(biomass_pred, biomass_targets)
        loss_ndvi = F.mse_loss(ndvi_pred, ndvi_targets)

        # Uncertainty weighting
        # precision = 1/σ² = exp(-log_var)
        precision_biomass = torch.exp(-log_var_biomass)
        precision_ndvi = torch.exp(-log_var_ndvi)

        # Weighted loss with regularization (log σ terms)
        total_loss = (
            0.5 * precision_biomass * loss_biomass + 0.5 * log_var_biomass +
            0.5 * precision_ndvi * loss_ndvi + 0.5 * log_var_ndvi
        )

        return total_loss, loss_biomass, loss_ndvi

    # ========================================================================
    # Training
    # ========================================================================
    def train_epoch(model, loader, optimizer, scaler, device):
        model.train()
        total_loss = 0
        total_biomass_loss = 0
        total_ndvi_loss = 0

        for batch in tqdm(loader, desc="Training"):
            left = batch["left"].to(device)
            center = batch["center"].to(device)
            right = batch["right"].to(device)
            biomass = batch["biomass"].to(device)
            ndvi = batch["ndvi"].to(device)

            optimizer.zero_grad()

            with torch.cuda.amp.autocast():
                outputs = model(left, center, right)
                loss, loss_bio, loss_ndvi = multitask_loss(outputs, biomass, ndvi)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            total_biomass_loss += loss_bio.item()
            total_ndvi_loss += loss_ndvi.item()

        n = len(loader)
        return total_loss / n, total_biomass_loss / n, total_ndvi_loss / n

    @torch.no_grad()
    def validate(model, loader, device):
        """Validate on BIOMASS only (ignore NDVI at inference)."""
        model.eval()
        all_preds = []
        all_targets = []

        for batch in tqdm(loader, desc="Validating"):
            left = batch["left"].to(device)
            center = batch["center"].to(device)
            right = batch["right"].to(device)
            biomass = batch["biomass"]

            with torch.cuda.amp.autocast():
                outputs = model(left, center, right)
                # Only use biomass head for validation!
                preds = outputs["biomass"].cpu()

            all_preds.append(preds)
            all_targets.append(biomass)

        preds = torch.cat(all_preds, dim=0).numpy()
        targets = torch.cat(all_targets, dim=0).numpy()

        # R² in log space (competition metric)
        preds_log = np.log1p(np.clip(preds, 0, None))
        targets_log = np.log1p(targets)

        r2 = r2_score(targets_log.flatten(), preds_log.flatten())
        return r2

    # ========================================================================
    # Main Training Loop
    # ========================================================================

    # Load data with NDVI
    raw_df = pd.read_csv(data_dir / "train.csv")

    # Pivot to get one row per image with all targets + NDVI
    img_data = []
    for img_path in raw_df["image_path"].unique():
        img_rows = raw_df[raw_df["image_path"] == img_path]
        first_row = img_rows.iloc[0]

        row_data = {
            "image_path": img_path,
            "Pre_GSHH_NDVI": first_row["Pre_GSHH_NDVI"],
        }

        for _, row in img_rows.iterrows():
            row_data[row["target_name"]] = row["target"]

        if all(t in row_data for t in ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]):
            img_data.append(row_data)

    train_df = pd.DataFrame(img_data)
    print(f"\nTraining images: {len(train_df)}")
    print(f"NDVI range: {train_df['Pre_GSHH_NDVI'].min():.3f} - {train_df['Pre_GSHH_NDVI'].max():.3f}")

    # K-Fold CV
    kf = KFold(n_splits=CONFIG["n_folds"], shuffle=True, random_state=CONFIG["seed"])
    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(train_df)):
        print(f"\n{'='*60}")
        print(f"Fold {fold + 1}/{CONFIG['n_folds']}")
        print(f"{'='*60}")

        fold_train_df = train_df.iloc[train_idx]
        fold_val_df = train_df.iloc[val_idx]
        print(f"Train: {len(fold_train_df)}, Val: {len(fold_val_df)}")

        # Datasets
        train_ds = BiomassNDVIDataset(fold_train_df, data_dir, CONFIG["img_size"], augment=True)
        val_ds = BiomassNDVIDataset(fold_val_df, data_dir, CONFIG["img_size"], augment=False)

        train_loader = DataLoader(train_ds, batch_size=CONFIG["batch_size"], shuffle=True, num_workers=4)
        val_loader = DataLoader(val_ds, batch_size=CONFIG["batch_size"], shuffle=False, num_workers=4)

        # Model
        model = DINOv2MultiTask(
            CONFIG["model_name"],
            n_biomass=CONFIG["n_biomass_targets"],
            n_ndvi=CONFIG["n_ndvi_targets"],
            hidden_dim=CONFIG["hidden_dim"],
            proj_dim=CONFIG["proj_dim"],
            dropout=CONFIG["dropout"],
            unfreeze_layers=CONFIG["unfreeze_layers"],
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

            total_loss, bio_loss, ndvi_loss = train_epoch(model, train_loader, optimizer, scaler, device)
            val_r2 = validate(model, val_loader, device)

            # Log uncertainty weights
            with torch.no_grad():
                sigma_bio = torch.exp(0.5 * model.log_var_biomass).item()
                sigma_ndvi = torch.exp(0.5 * model.log_var_ndvi).item()

            scheduler.step()

            print(f"  Total Loss: {total_loss:.4f} (Bio: {bio_loss:.4f}, NDVI: {ndvi_loss:.4f})")
            print(f"  Learned σ: Biomass={sigma_bio:.3f}, NDVI={sigma_ndvi:.3f}")
            print(f"  Val R² (biomass only): {val_r2:.4f}")

            if val_r2 > best_r2:
                best_r2 = val_r2
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
                print(f"  New best! R² = {val_r2:.4f}")
            else:
                patience_counter += 1
                if patience_counter >= CONFIG["patience"]:
                    print(f"  Early stopping at epoch {epoch + 1}")
                    break

        fold_results.append(best_r2)
        print(f"Fold {fold + 1} Best R²: {best_r2:.4f}")

        # Save fold weights
        save_path = data_dir / f"dinov3_multitask_ndvi_fold{fold}.pth"
        torch.save(best_state, save_path)
        vol.commit()
        print(f"  Saved: {save_path}")

        # Clear memory
        del model, optimizer, scheduler, scaler
        torch.cuda.empty_cache()

    # Summary
    mean_r2 = np.mean(fold_results)
    print(f"\n{'='*60}")
    print("MULTI-TASK NDVI RESULTS")
    print(f"{'='*60}")
    print(f"Fold R²s: {fold_results}")
    print(f"Mean CV R²: {mean_r2:.4f}")
    print(f"{'='*60}")

    # Save manifest
    manifest = {
        "model": "dinov3_multitask_ndvi",
        "config": CONFIG,
        "fold_results": fold_results,
        "mean_r2": mean_r2,
    }

    with open(data_dir / "dinov3_multitask_ndvi_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    vol.commit()

    return fold_results, mean_r2


if __name__ == "__main__":
    with app.run():
        results = train_multitask.remote()
        print(f"Results: {results}")
