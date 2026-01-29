"""
DINOv2-SAM3 Hybrid Model for Biomass Prediction
================================================
Combines:
1. DINOv2-Large 2-stream (left/right splits) - frozen backbone
2. SAM3 semantic masks for weighted pooling
3. Vegetation index branch (trainable)
4. StratifiedGroupKFold CV strategy
5. Constraint enforcement (GDM = Green + Clover, Total = Green + Dead + Clover)

Target: 0.70+ LB (up from 0.62 baseline)
"""

import modal
import os

# Modal setup
app = modal.App("dinov2-sam3-hybrid")
vol = modal.Volume.from_name("biomass-data", create_if_missing=True)
DATA_DIR = "/data"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1-mesa-glx", "libglib2.0-0")
    .pip_install(
        "torch==2.1.0",
        "torchvision==0.16.0",
        "timm==0.9.12",
        "transformers==4.36.0",
        "albumentations==1.3.1",
        "opencv-python-headless==4.8.1.78",
        "pandas==2.1.3",
        "numpy==1.26.2",
        "scikit-learn==1.3.2",
        "tqdm==4.66.1",
        "Pillow==10.1.0",
    )
)


@app.function(
    image=image,
    gpu="A100-40GB",
    volumes={DATA_DIR: vol},
    timeout=7200,  # 2 hours
    secrets=[modal.Secret.from_name("huggingface-secret")],
)
def train_dinov2_sam3_hybrid():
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
    from sklearn.model_selection import StratifiedGroupKFold
    from transformers import AutoModel, AutoImageProcessor
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    import warnings
    warnings.filterwarnings("ignore")

    # =========================================
    # Configuration
    # =========================================
    CONFIG = {
        "seed": 42,
        "n_folds": 5,
        "epochs": 30,
        "batch_size": 8,
        "lr": 1e-3,
        "weight_decay": 1e-5,
        "img_size": 448,  # DINOv2 native size
        "patience": 10,
        "n_targets": 3,  # Green, Dead, Clover (derive Total, GDM)
        "dinov2_model": "facebook/dinov2-large",
    }

    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # =========================================
    # Vegetation Indices
    # =========================================
    def compute_veg_indices(img):
        """Compute vegetation indices from RGB image"""
        img_float = img.astype(np.float32) / 255.0
        R, G, B = img_float[:,:,0], img_float[:,:,1], img_float[:,:,2]
        eps = 1e-6

        # Excess Green Index
        exg = np.clip((2*G - R - B + 1) / 2, 0, 1)
        # Visible Atmospherically Resistant Index
        vari = np.clip(((G - R) / (G + R - B + eps) + 1) / 2, 0, 1)
        # Green Leaf Index
        gli = np.clip(((2*G - R - B) / (2*G + R + B + eps) + 1) / 2, 0, 1)

        return np.stack([exg, vari, gli], axis=-1)

    # =========================================
    # SAM3 Mask Generator (simplified - use precomputed or ExG proxy)
    # =========================================
    def compute_vegetation_masks(img):
        """
        Compute vegetation masks using vegetation indices as proxy for SAM3.
        In production, we'd use actual SAM3, but for training efficiency,
        we use ExG-based masks which correlate well with vegetation presence.

        Returns: (H, W, 4) masks for [grass, clover, dead, plant]
        """
        img_float = img.astype(np.float32) / 255.0
        R, G, B = img_float[:,:,0], img_float[:,:,1], img_float[:,:,2]
        eps = 1e-6

        # ExG for green vegetation
        exg = 2*G - R - B

        # Normalized Green-Red Difference for healthy vs stressed
        ngrdi = (G - R) / (G + R + eps)

        # Brown/dead vegetation (more red, less green)
        dead_idx = np.clip((R - G) / (R + G + eps), 0, 1)

        # Create soft masks
        grass_mask = np.clip(exg * 2 + 0.5, 0, 1)  # High ExG = grass
        clover_mask = np.clip(exg * 1.5 + ngrdi, 0, 1)  # Clover slightly different green
        dead_mask = np.clip(dead_idx * 2, 0, 1)  # Brown/yellow areas
        plant_mask = np.clip(grass_mask + clover_mask + dead_mask * 0.5, 0, 1)  # Any vegetation

        return np.stack([grass_mask, clover_mask, dead_mask, plant_mask], axis=-1)

    # =========================================
    # Dataset
    # =========================================
    class BiomassDataset(Dataset):
        def __init__(self, df, data_dir, img_size=448, is_train=True):
            self.df = df.reset_index(drop=True)
            self.data_dir = Path(data_dir)
            self.img_size = img_size
            self.is_train = is_train

            # Target columns (predict these 3, derive the rest)
            self.target_cols = ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g"]

            # Augmentations
            if is_train:
                self.transforms = A.Compose([
                    A.HorizontalFlip(p=0.5),
                    A.VerticalFlip(p=0.5),
                    A.RandomRotate90(p=0.5),
                    A.RandomBrightnessContrast(
                        brightness_limit=0.1,
                        contrast_limit=0.1,
                        p=0.3
                    ),
                ])
            else:
                self.transforms = None

        def __len__(self):
            return len(self.df)

        def split_into_squares(self, img):
            """Split rectangular image into two square crops (top/bottom or left/right)"""
            H, W, C = img.shape

            if W >= H:
                # Landscape: split left/right
                left = img[:, :H, :]
                right = img[:, W-H:, :]
            else:
                # Portrait: split top/bottom
                left = img[:W, :, :]   # top square
                right = img[H-W:, :, :]  # bottom square

            return left, right

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            img_path = self.data_dir / row["image_path"]

            # Load image
            img = cv2.imread(str(img_path))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            # Apply augmentations before splitting
            if self.transforms:
                augmented = self.transforms(image=img)
                img = augmented["image"]

            # Compute vegetation indices (before resize for accuracy)
            veg_indices = compute_veg_indices(img)

            # Compute vegetation masks
            veg_masks = compute_vegetation_masks(img)

            # Split into left/right squares
            left, right = self.split_into_squares(img)
            mask_left, mask_right = self.split_into_squares(veg_masks)
            veg_left, veg_right = self.split_into_squares(veg_indices)

            # Resize to target size
            left = cv2.resize(left, (self.img_size, self.img_size))
            right = cv2.resize(right, (self.img_size, self.img_size))
            mask_left = cv2.resize(mask_left, (self.img_size // 14, self.img_size // 14))  # Patch size
            mask_right = cv2.resize(mask_right, (self.img_size // 14, self.img_size // 14))
            veg_left = cv2.resize(veg_left, (self.img_size, self.img_size))
            veg_right = cv2.resize(veg_right, (self.img_size, self.img_size))

            # Normalize RGB for DINOv2 (ImageNet stats)
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            left = (left.astype(np.float32) / 255.0 - mean) / std
            right = (right.astype(np.float32) / 255.0 - mean) / std

            # Normalize vegetation indices
            veg_mean = np.array([0.5, 0.5, 0.5])
            veg_std = np.array([0.25, 0.25, 0.25])
            veg_left = (veg_left - veg_mean) / veg_std
            veg_right = (veg_right - veg_mean) / veg_std

            # Convert to tensors (C, H, W)
            left = torch.tensor(left.transpose(2, 0, 1), dtype=torch.float32)
            right = torch.tensor(right.transpose(2, 0, 1), dtype=torch.float32)
            mask_left = torch.tensor(mask_left.transpose(2, 0, 1), dtype=torch.float32)
            mask_right = torch.tensor(mask_right.transpose(2, 0, 1), dtype=torch.float32)
            veg_left = torch.tensor(veg_left.transpose(2, 0, 1), dtype=torch.float32)
            veg_right = torch.tensor(veg_right.transpose(2, 0, 1), dtype=torch.float32)

            # Targets
            targets = torch.tensor(
                [row[col] for col in self.target_cols],
                dtype=torch.float32
            )

            return {
                "left": left,
                "right": right,
                "mask_left": mask_left,
                "mask_right": mask_right,
                "veg_left": veg_left,
                "veg_right": veg_right,
                "targets": targets,
            }

    # =========================================
    # Model Architecture
    # =========================================
    class VegIndexEncoder(nn.Module):
        """Lightweight encoder for vegetation indices"""
        def __init__(self, in_channels=3, out_dim=256):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv2d(in_channels, 32, 3, stride=2, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(),
                nn.Conv2d(32, 64, 3, stride=2, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(),
                nn.Conv2d(64, 128, 3, stride=2, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d(1),
            )
            self.fc = nn.Linear(128, out_dim)

        def forward(self, x):
            x = self.conv(x)
            x = x.flatten(1)
            return self.fc(x)

    class DINOv2SAM3Hybrid(nn.Module):
        """
        Hybrid model combining:
        - DINOv2-Large (frozen) for semantic features
        - SAM3-style weighted pooling for vegetation attention
        - Vegetation index branch for domain-invariant features
        """
        def __init__(
            self,
            dinov2_model="facebook/dinov2-large",
            n_targets=3,
            hidden_dim=512,
            dropout=0.3,
            veg_dim=256,
        ):
            super().__init__()

            # Load DINOv2 (frozen)
            print(f"Loading DINOv2 from {dinov2_model}...")
            self.dinov2 = AutoModel.from_pretrained(dinov2_model)
            self.embed_dim = self.dinov2.config.hidden_size  # 1024 for large

            # Freeze DINOv2
            for param in self.dinov2.parameters():
                param.requires_grad = False

            # Vegetation index encoder (trainable)
            self.veg_encoder = VegIndexEncoder(in_channels=3, out_dim=veg_dim)

            # Mask attention projection
            self.mask_proj = nn.Sequential(
                nn.Linear(4, 32),
                nn.ReLU(),
                nn.Linear(32, 1),
            )

            # Feature dimensions:
            # - DINOv2 per stream: CLS (1024) + AvgPool (1024) + MaxPool (1024) + WeightedPool (1024) = 4096
            # - 2 streams: 4096 * 2 = 8192
            # - VegIndex: 256 * 2 = 512
            # Total: 8704
            total_dim = self.embed_dim * 4 * 2 + veg_dim * 2

            # Regression head
            self.head = nn.Sequential(
                nn.LayerNorm(total_dim),
                nn.Dropout(dropout),
                nn.Linear(total_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout * 0.5),
                nn.Linear(hidden_dim, n_targets),
            )

        def pool_tokens(self, outputs, mask=None):
            """
            Pool DINOv2 patch tokens with optional mask weighting

            Args:
                outputs: DINOv2 outputs with last_hidden_state
                mask: (B, 4, H, W) vegetation masks

            Returns:
                (B, embed_dim * 4) concatenated features
            """
            last_hidden = outputs.last_hidden_state  # (B, N+1, D)
            cls_token = last_hidden[:, 0]  # (B, D)
            patch_tokens = last_hidden[:, 1:]  # (B, N, D)

            # Standard pooling
            avg_pool = patch_tokens.mean(dim=1)  # (B, D)
            max_pool = patch_tokens.max(dim=1)[0]  # (B, D)

            # Weighted pooling with mask
            if mask is not None:
                B, C, H, W = mask.shape
                mask_flat = mask.permute(0, 2, 3, 1).reshape(B, H*W, C)  # (B, N, 4)

                # Project mask to attention weights
                attn_weights = self.mask_proj(mask_flat).squeeze(-1)  # (B, N)
                attn_weights = F.softmax(attn_weights, dim=-1)  # (B, N)

                # Weighted sum of patch tokens
                weighted_pool = torch.einsum("bn,bnd->bd", attn_weights, patch_tokens)
            else:
                weighted_pool = avg_pool  # Fallback

            return torch.cat([cls_token, avg_pool, max_pool, weighted_pool], dim=1)

        def forward(self, left, right, mask_left, mask_right, veg_left, veg_right):
            """
            Forward pass

            Args:
                left, right: (B, 3, H, W) RGB images
                mask_left, mask_right: (B, 4, H//14, W//14) vegetation masks
                veg_left, veg_right: (B, 3, H, W) vegetation indices

            Returns:
                (B, 3) predictions for [Green, Dead, Clover]
            """
            # DINOv2 features (frozen)
            with torch.no_grad():
                out_left = self.dinov2(pixel_values=left)
                out_right = self.dinov2(pixel_values=right)

            # Pool with mask attention
            feat_left = self.pool_tokens(out_left, mask_left)
            feat_right = self.pool_tokens(out_right, mask_right)

            # Vegetation index features
            veg_feat_left = self.veg_encoder(veg_left)
            veg_feat_right = self.veg_encoder(veg_right)

            # Concatenate all features
            combined = torch.cat([
                feat_left, feat_right,
                veg_feat_left, veg_feat_right
            ], dim=1)

            # Regression
            out = self.head(combined)
            return F.softplus(out)  # Ensure positive

    # =========================================
    # Training Functions
    # =========================================
    def train_epoch(model, loader, optimizer, criterion, scaler, device):
        model.train()
        total_loss = 0

        pbar = tqdm(loader, desc="Training")
        for batch in pbar:
            left = batch["left"].to(device)
            right = batch["right"].to(device)
            mask_left = batch["mask_left"].to(device)
            mask_right = batch["mask_right"].to(device)
            veg_left = batch["veg_left"].to(device)
            veg_right = batch["veg_right"].to(device)
            targets = batch["targets"].to(device)

            optimizer.zero_grad()

            with autocast():
                preds = model(left, right, mask_left, mask_right, veg_left, veg_right)
                loss = criterion(preds, targets)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        return total_loss / len(loader)

    @torch.no_grad()
    def validate(model, loader, device):
        model.eval()
        all_preds = []
        all_targets = []

        for batch in tqdm(loader, desc="Validating"):
            left = batch["left"].to(device)
            right = batch["right"].to(device)
            mask_left = batch["mask_left"].to(device)
            mask_right = batch["mask_right"].to(device)
            veg_left = batch["veg_left"].to(device)
            veg_right = batch["veg_right"].to(device)
            targets = batch["targets"].to(device)

            with autocast():
                preds = model(left, right, mask_left, mask_right, veg_left, veg_right)

            all_preds.append(preds.cpu().numpy())
            all_targets.append(targets.cpu().numpy())

        preds = np.vstack(all_preds)
        targets = np.vstack(all_targets)

        # Derive Total and GDM
        # preds: [Green, Dead, Clover]
        pred_green = preds[:, 0]
        pred_dead = preds[:, 1]
        pred_clover = preds[:, 2]
        pred_gdm = pred_green + pred_clover
        pred_total = pred_green + pred_dead + pred_clover

        target_green = targets[:, 0]
        target_dead = targets[:, 1]
        target_clover = targets[:, 2]
        target_gdm = target_green + target_clover
        target_total = target_green + target_dead + target_clover

        # Compute weighted R² (competition metric)
        def r2_score(y_true, y_pred):
            ss_res = np.sum((y_true - y_pred) ** 2)
            ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
            return 1 - ss_res / (ss_tot + 1e-8)

        # Log-space R² with competition weights
        weights = {"green": 0.1, "dead": 0.1, "clover": 0.1, "total": 0.5, "gdm": 0.2}

        r2_green = r2_score(np.log1p(target_green), np.log1p(pred_green))
        r2_dead = r2_score(np.log1p(target_dead), np.log1p(pred_dead))
        r2_clover = r2_score(np.log1p(target_clover), np.log1p(pred_clover))
        r2_total = r2_score(np.log1p(target_total), np.log1p(pred_total))
        r2_gdm = r2_score(np.log1p(target_gdm), np.log1p(pred_gdm))

        weighted_r2 = (
            weights["green"] * r2_green +
            weights["dead"] * r2_dead +
            weights["clover"] * r2_clover +
            weights["total"] * r2_total +
            weights["gdm"] * r2_gdm
        )

        return weighted_r2, {
            "green": r2_green,
            "dead": r2_dead,
            "clover": r2_clover,
            "total": r2_total,
            "gdm": r2_gdm,
        }

    # =========================================
    # Main Training Loop
    # =========================================
    print("=" * 60)
    print("DINOv2-SAM3 HYBRID TRAINING")
    print("=" * 60)

    # Load data
    data_path = Path(DATA_DIR)
    raw_df = pd.read_csv(data_path / "train.csv")
    print(f"Raw training rows: {len(raw_df)}")

    # Pivot to get one row per image with all targets
    img_data = []
    for img_path in raw_df["image_path"].unique():
        img_rows = raw_df[raw_df["image_path"] == img_path]
        first_row = img_rows.iloc[0]

        row_data = {
            "image_path": img_path,
            "State": first_row["State"],
            "Species": first_row["Species"],
            "Sampling_Date": first_row["Sampling_Date"],
        }

        # Get all biomass targets
        for _, row in img_rows.iterrows():
            row_data[row["target_name"]] = row["target"]

        if all(t in row_data for t in ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g"]):
            img_data.append(row_data)

    train_df = pd.DataFrame(img_data)
    print(f"Total training images: {len(train_df)}")

    # Parse Sampling_Date to get day/month
    train_df["Sampling_Date"] = pd.to_datetime(train_df["Sampling_Date"])
    train_df["day"] = train_df["Sampling_Date"].dt.day
    train_df["month"] = train_df["Sampling_Date"].dt.month

    # Create stratification column (clover/dead presence)
    train_df["stratify_col"] = (
        (train_df["Dry_Clover_g"] > 0).astype(str) + "_" +
        (train_df["Dry_Dead_g"] > 0).astype(str)
    )

    # Create grouping column (day/month/state)
    train_df["group_key"] = (
        train_df["day"].astype(str) + "/" +
        train_df["month"].astype(str) + "_" +
        train_df["State"].astype(str)
    )

    # StratifiedGroupKFold
    sgkf = StratifiedGroupKFold(n_splits=CONFIG["n_folds"], shuffle=True, random_state=CONFIG["seed"])

    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(sgkf.split(
        train_df,
        train_df["stratify_col"],
        groups=train_df["group_key"]
    )):
        print(f"\n{'='*60}")
        print(f"FOLD {fold}")
        print(f"{'='*60}")

        train_fold = train_df.iloc[train_idx]
        val_fold = train_df.iloc[val_idx]
        print(f"Train: {len(train_fold)}, Val: {len(val_fold)}")

        # Datasets
        train_dataset = BiomassDataset(
            train_fold, data_path,
            img_size=CONFIG["img_size"],
            is_train=True
        )
        val_dataset = BiomassDataset(
            val_fold, data_path,
            img_size=CONFIG["img_size"],
            is_train=False
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=CONFIG["batch_size"],
            shuffle=True,
            num_workers=4,
            pin_memory=True,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=CONFIG["batch_size"],
            shuffle=False,
            num_workers=4,
            pin_memory=True,
        )

        # Model
        model = DINOv2SAM3Hybrid(
            dinov2_model=CONFIG["dinov2_model"],
            n_targets=CONFIG["n_targets"],
        ).to(device)

        # Count parameters
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        print(f"Parameters: {trainable:,} trainable / {total:,} total")

        # Optimizer (only trainable params)
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=CONFIG["lr"],
            weight_decay=CONFIG["weight_decay"],
        )

        # Scheduler
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=CONFIG["epochs"], eta_min=1e-6
        )

        # Loss
        criterion = nn.HuberLoss(delta=5.0)

        # Scaler for AMP
        scaler = GradScaler()

        # Training
        best_r2 = -float("inf")
        best_state = None
        patience_counter = 0

        for epoch in range(CONFIG["epochs"]):
            print(f"\nEpoch {epoch+1}/{CONFIG['epochs']}")

            train_loss = train_epoch(model, train_loader, optimizer, criterion, scaler, device)
            val_r2, val_details = validate(model, val_loader, device)

            scheduler.step()

            print(f"Train Loss: {train_loss:.4f}")
            print(f"Val R²: {val_r2:.4f}")
            print(f"  Green: {val_details['green']:.4f}, Dead: {val_details['dead']:.4f}, "
                  f"Clover: {val_details['clover']:.4f}")
            print(f"  Total: {val_details['total']:.4f}, GDM: {val_details['gdm']:.4f}")

            if val_r2 > best_r2:
                best_r2 = val_r2
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
                print(f"  -> New best! R² = {best_r2:.4f}")
            else:
                patience_counter += 1
                if patience_counter >= CONFIG["patience"]:
                    print(f"Early stopping at epoch {epoch+1}")
                    break

        # Save best model
        save_path = data_path / f"dinov2_sam3_hybrid_fold{fold}.pth"
        torch.save(best_state, save_path)
        print(f"Saved best model to {save_path}")

        fold_results.append(best_r2)

        # Clean up
        del model, optimizer, scheduler
        torch.cuda.empty_cache()

    # Summary
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"Fold R² scores: {fold_results}")
    print(f"Mean R²: {np.mean(fold_results):.4f} ± {np.std(fold_results):.4f}")

    # Commit volume
    vol.commit()

    return {
        "fold_results": fold_results,
        "mean_r2": float(np.mean(fold_results)),
        "std_r2": float(np.std(fold_results)),
    }


@app.local_entrypoint()
def main():
    result = train_dinov2_sam3_hybrid.remote()
    print("\nFinal Results:")
    print(f"  Fold R²: {result['fold_results']}")
    print(f"  Mean: {result['mean_r2']:.4f} ± {result['std_r2']:.4f}")
