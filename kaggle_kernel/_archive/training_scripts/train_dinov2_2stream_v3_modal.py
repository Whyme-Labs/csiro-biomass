"""
DINOv2 2-Stream Model v3 - Matching Reference Notebook
=======================================================
Key changes to match 0.67 LB reference:
1. dropout=0.1 (was 0.3)
2. NO LayerNorm before Linear
3. NO F.softplus output activation
4. Standard MSE loss (not log-space)
5. img_size=448 (same as reference)

Reference: https://www.kaggle.com/code/simonedegasperis/inference-dinov2-2-streams
"""

import modal
import os

app = modal.App("dinov2-2stream-v3")
vol = modal.Volume.from_name("biomass-data", create_if_missing=True)
DATA_DIR = "/data"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1-mesa-glx", "libglib2.0-0", "git")
    .pip_install(
        "torch==2.5.0", "torchvision",
        extra_options="--index-url https://download.pytorch.org/whl/cu121"
    )
    .pip_install(
        "accelerate", "timm", "opencv-python-headless", "pandas", "numpy<2",
        "tqdm", "scikit-learn", "albumentations", "safetensors"
    )
    .run_commands(
        "pip install git+https://github.com/huggingface/transformers.git"
    )
)


@app.function(
    image=image,
    gpu="A100",
    timeout=21600,
    volumes={DATA_DIR: vol}
)
def train_dinov2_2stream_v3():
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
    from transformers import Dinov2Model
    import albumentations as A
    import gc
    import warnings
    warnings.filterwarnings("ignore")

    # =========================================
    # Configuration - MATCHING REFERENCE
    # =========================================
    CONFIG = {
        "seed": 42,
        "n_folds": 5,
        "epochs": 15,  # Reference uses 15
        "batch_size": 8,  # Reference uses 8
        "lr": 1e-3,  # Reference uses 1e-3
        "weight_decay": 1e-6,  # Reference uses 1e-6
        "img_size": 448,  # Reference uses 448
        "patience": 10,
        "n_targets": 3,  # Clover, Dead, Green (reference order)
        "hidden_dim": 512,  # Reference uses 512
        "dropout": 0.1,  # Reference uses 0.1 (was 0.3!)
        "freeze_backbone": True,
    }

    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(DATA_DIR)

    print("=" * 60)
    print("DINOv2 2-STREAM v3 (Matching Reference)")
    print("=" * 60)
    print(f"Config: {CONFIG}")

    # =========================================
    # Load Data
    # =========================================
    print("\n=== Loading Data ===")
    raw_df = pd.read_csv(data_path / "train.csv")

    # Pivot to get one row per image
    img_data = []
    for img_path in raw_df["image_path"].unique():
        img_rows = raw_df[raw_df["image_path"] == img_path]
        first_row = img_rows.iloc[0]

        row_data = {
            "image_path": img_path,
            "State": first_row["State"],
        }

        for _, row in img_rows.iterrows():
            row_data[row["target_name"]] = row["target"]

        # Reference order: Clover, Dead, Green
        if all(t in row_data for t in ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]):
            img_data.append(row_data)

    train_df = pd.DataFrame(img_data)
    print(f"Total training images: {len(train_df)}")

    # =========================================
    # Model Architecture - MATCHING REFERENCE
    # =========================================
    class DINOv2TwoStreamRegressor(nn.Module):
        """
        DINOv2 2-stream model - MATCHING REFERENCE ARCHITECTURE.
        Key differences from v2:
        - NO LayerNorm
        - NO F.softplus
        - dropout=0.1
        """
        def __init__(
            self,
            n_targets=3,
            model_name="facebook/dinov2-large",
            freeze_backbone=True,
            hidden_dim=512,
            dropout=0.1,
        ):
            super().__init__()

            print(f"Loading DINOv2 from {model_name}...")
            self.backbone = Dinov2Model.from_pretrained(model_name)
            self.embed_dim = self.backbone.config.hidden_size

            # Freeze backbone
            if freeze_backbone:
                for param in self.backbone.parameters():
                    param.requires_grad = False
                print("Backbone frozen")

            # Pooled dim: CLS + avg + max = 3 * embed_dim
            pooled_dim = self.embed_dim * 3

            # Regression head - MATCHING REFERENCE (no LayerNorm!)
            self.regressor = nn.Sequential(
                nn.Linear(pooled_dim * 2, hidden_dim),  # 2 streams
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_targets),
            )

        def _pool_tokens(self, outputs):
            """Pool DINOv2 outputs: CLS + avg + max"""
            last_hidden = outputs.last_hidden_state
            cls = last_hidden[:, 0]
            patches = last_hidden[:, 1:]

            avg_pool = patches.mean(dim=1)
            max_pool = patches.max(dim=1)[0]

            return torch.cat([cls, avg_pool, max_pool], dim=1)

        def forward(self, x_left, x_right):
            # Process both streams
            with torch.no_grad():
                out_left = self.backbone(pixel_values=x_left)
                out_right = self.backbone(pixel_values=x_right)

            emb_left = self._pool_tokens(out_left)
            emb_right = self._pool_tokens(out_right)

            combined = torch.cat([emb_left, emb_right], dim=1)

            # NO F.softplus - just return raw output (matching reference!)
            return self.regressor(combined)

    # =========================================
    # Dataset - MATCHING REFERENCE
    # =========================================
    class BiomassDataset(Dataset):
        def __init__(self, df, data_dir, img_size=448, is_train=True):
            self.df = df.reset_index(drop=True)
            self.data_dir = Path(data_dir)
            self.img_size = img_size
            # Reference order: Clover, Dead, Green
            self.target_cols = ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]

            if is_train:
                self.transforms = A.Compose([
                    A.HorizontalFlip(p=0.5),
                    A.VerticalFlip(p=0.5),
                    A.RandomRotate90(p=0.5),
                ])
            else:
                self.transforms = None

            # ImageNet normalization
            self.mean = np.array([0.485, 0.456, 0.406])
            self.std = np.array([0.229, 0.224, 0.225])

        def __len__(self):
            return len(self.df)

        def split_into_two_squares(self, img):
            """Split image into left/right overlapping squares (MATCHING REFERENCE)"""
            H, W = img.shape[:2]

            if W >= H:
                # Landscape: take left and right squares
                left = img[:, :H, :]
                right = img[:, W-H:, :]
            else:
                # Portrait: swap dimensions
                left = img[:W, :, :]
                right = img[H-W:, :, :]

            return left, right

        def to_tensor(self, img):
            """Convert image to tensor and normalize to ImageNet"""
            img = img.astype(np.float32) / 255.0
            img = (img - self.mean) / self.std
            return torch.tensor(img.transpose(2, 0, 1), dtype=torch.float32)

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            img_path = row["image_path"]

            # Load image
            full_path = self.data_dir / img_path
            img = cv2.imread(str(full_path))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            # Apply augmentations
            if self.transforms:
                augmented = self.transforms(image=img)
                img = augmented["image"]

            # Split into left/right squares
            x_left, x_right = self.split_into_two_squares(img)

            # Resize to input resolution
            x_left = cv2.resize(x_left, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
            x_right = cv2.resize(x_right, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)

            # To tensors
            x_left = self.to_tensor(x_left)
            x_right = self.to_tensor(x_right)

            # Targets (Clover, Dead, Green - matching reference)
            targets = torch.tensor(
                [row[col] for col in self.target_cols],
                dtype=torch.float32
            )

            return {
                "left": x_left,
                "right": x_right,
                "targets": targets,
            }

    # =========================================
    # Training Functions
    # =========================================
    def weighted_r2_score(y_true, y_pred):
        """Competition weighted R² in log space"""
        # Clover, Dead, Green order
        pred_clover = y_pred[:, 0]
        pred_dead = y_pred[:, 1]
        pred_green = y_pred[:, 2]
        pred_gdm = pred_green + pred_clover
        pred_total = pred_green + pred_dead + pred_clover

        true_clover = y_true[:, 0]
        true_dead = y_true[:, 1]
        true_green = y_true[:, 2]
        true_gdm = true_green + true_clover
        true_total = true_green + true_dead + true_clover

        # Clip predictions to be non-negative
        pred_clover = np.clip(pred_clover, 0, None)
        pred_dead = np.clip(pred_dead, 0, None)
        pred_green = np.clip(pred_green, 0, None)
        pred_gdm = np.clip(pred_gdm, 0, None)
        pred_total = np.clip(pred_total, 0, None)

        # Competition weights: clover=0.1, dead=0.1, green=0.1, gdm=0.2, total=0.5
        weights = {"clover": 0.1, "dead": 0.1, "green": 0.1, "gdm": 0.2, "total": 0.5}

        r2_clover = r2_score(np.log1p(true_clover), np.log1p(pred_clover))
        r2_dead = r2_score(np.log1p(true_dead), np.log1p(pred_dead))
        r2_green = r2_score(np.log1p(true_green), np.log1p(pred_green))
        r2_gdm = r2_score(np.log1p(true_gdm), np.log1p(pred_gdm))
        r2_total = r2_score(np.log1p(true_total), np.log1p(pred_total))

        weighted = (
            weights["clover"] * r2_clover +
            weights["dead"] * r2_dead +
            weights["green"] * r2_green +
            weights["gdm"] * r2_gdm +
            weights["total"] * r2_total
        )

        return weighted, {
            "clover": r2_clover, "dead": r2_dead, "green": r2_green,
            "gdm": r2_gdm, "total": r2_total
        }

    def train_epoch(model, loader, optimizer, criterion, scaler, device):
        model.train()
        total_loss = 0

        pbar = tqdm(loader, desc="Training")
        for batch in pbar:
            left = batch["left"].to(device)
            right = batch["right"].to(device)
            targets = batch["targets"].to(device)

            optimizer.zero_grad()

            with autocast():
                preds = model(left, right)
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
            targets = batch["targets"]

            with autocast():
                preds = model(left, right)

            all_preds.append(preds.cpu().numpy())
            all_targets.append(targets.numpy())

        preds = np.vstack(all_preds)
        targets = np.vstack(all_targets)

        return weighted_r2_score(targets, preds)

    # =========================================
    # Main Training Loop
    # =========================================
    kfold = KFold(n_splits=CONFIG["n_folds"], shuffle=True, random_state=CONFIG["seed"])
    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(kfold.split(train_df)):
        print(f"\n{'='*60}")
        print(f"FOLD {fold}")
        print(f"{'='*60}")

        train_fold = train_df.iloc[train_idx]
        val_fold = train_df.iloc[val_idx]
        print(f"Train: {len(train_fold)}, Val: {len(val_fold)}")

        # Datasets
        train_dataset = BiomassDataset(
            train_fold, data_path,
            img_size=CONFIG["img_size"], is_train=True
        )
        val_dataset = BiomassDataset(
            val_fold, data_path,
            img_size=CONFIG["img_size"], is_train=False
        )

        train_loader = DataLoader(
            train_dataset, batch_size=CONFIG["batch_size"],
            shuffle=True, num_workers=4, pin_memory=True
        )
        val_loader = DataLoader(
            val_dataset, batch_size=CONFIG["batch_size"],
            shuffle=False, num_workers=4, pin_memory=True
        )

        # Model - MATCHING REFERENCE
        model = DINOv2TwoStreamRegressor(
            n_targets=CONFIG["n_targets"],
            model_name="facebook/dinov2-large",
            freeze_backbone=CONFIG["freeze_backbone"],
            hidden_dim=CONFIG["hidden_dim"],
            dropout=CONFIG["dropout"],
        ).to(device)

        # Count params
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in model.parameters())
        print(f"Parameters: {trainable:,} trainable / {total_params:,} total")

        # Optimizer - MATCHING REFERENCE
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=CONFIG["lr"],
            weight_decay=CONFIG["weight_decay"],
        )

        # Scheduler - MATCHING REFERENCE
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=CONFIG["epochs"], eta_min=1e-5  # Reference: eta_min=1e-5
        )

        # Loss - Standard MSE (matching reference)
        criterion = nn.MSELoss()
        print("Using MSE Loss (matching reference)")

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
            print(f"  C={val_details['clover']:.3f}, D={val_details['dead']:.3f}, "
                  f"G={val_details['green']:.3f}, GDM={val_details['gdm']:.3f}, T={val_details['total']:.3f}")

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

        # Save
        save_path = data_path / f"dinov2_2stream_v3_fold{fold}.pth"
        torch.save(best_state, save_path)
        print(f"Saved fold {fold} to {save_path}")

        fold_results.append(best_r2)

        # Cleanup
        del model, optimizer, scheduler
        gc.collect()
        torch.cuda.empty_cache()

    # Summary
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"Fold R²: {fold_results}")
    print(f"Mean R²: {np.mean(fold_results):.4f} ± {np.std(fold_results):.4f}")

    # Save config
    config_path = data_path / "dinov2_2stream_v3_config.pth"
    torch.save({
        "config": CONFIG,
        "fold_results": fold_results,
        "mean_r2": float(np.mean(fold_results)),
        "std_r2": float(np.std(fold_results)),
    }, config_path)

    # Commit
    vol.commit()

    return {
        "fold_results": fold_results,
        "mean_r2": float(np.mean(fold_results)),
        "std_r2": float(np.std(fold_results)),
    }


@app.local_entrypoint()
def main():
    result = train_dinov2_2stream_v3.remote()
    print(f"\nResults:")
    print(f"  Fold R²: {result['fold_results']}")
    print(f"  Mean: {result['mean_r2']:.4f} ± {result['std_r2']:.4f}")
