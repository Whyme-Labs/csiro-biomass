"""
DINOv2 Simple Regression for Biomass Prediction
================================================
Simpler, more stable approach:
1. DINOv2 frozen features -> MLP head
2. Target normalization/standardization
3. No complex fusion - just proven DINOv2 features
"""

import modal
import os

# Modal setup
app = modal.App("dinov2-simple-biomass")
vol = modal.Volume.from_name("biomass-data", create_if_missing=True)
DATA_DIR = "/data"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.1.0",
        "torchvision",
        "timm>=0.9.0",
        "transformers>=4.40.0",
        "Pillow",
        "numpy",
        "pandas",
        "scikit-learn",
        "opencv-python-headless",
        "tqdm",
        "safetensors",
    )
)

@app.function(
    image=image,
    gpu="A100",
    timeout=7200,
    volumes={DATA_DIR: vol},
)
def train_dinov2_simple():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    from torchvision import transforms
    import timm
    from PIL import Image
    import numpy as np
    import pandas as pd
    from pathlib import Path
    from sklearn.model_selection import GroupKFold
    from tqdm import tqdm
    import gc

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {DEVICE}")

    # Hyperparameters
    IMAGE_SIZE = 518  # DINOv2 optimal size (518 = 14*37)
    BATCH_SIZE = 16
    NUM_EPOCHS = 50
    LR = 1e-4
    WEIGHT_DECAY = 0.01
    NUM_FOLDS = 4
    PATIENCE = 10

    TARGET_COLS = ['Dry_Green_g', 'Dry_Dead_g', 'Dry_Clover_g', 'GDM_g', 'Dry_Total_g']

    class BiomassDataset(Dataset):
        def __init__(self, df, transform=None, target_mean=None, target_std=None, is_train=True):
            self.df = df.reset_index(drop=True)
            self.transform = transform
            self.target_mean = target_mean
            self.target_std = target_std
            self.is_train = is_train

        def __len__(self):
            return len(self.df)

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            img_path = Path(DATA_DIR) / row['image_path']

            image = Image.open(img_path).convert('RGB')
            if self.transform:
                image = self.transform(image)

            targets = torch.tensor([row[col] for col in TARGET_COLS], dtype=torch.float32)

            # Normalize targets during training
            if self.target_mean is not None and self.target_std is not None:
                targets = (targets - self.target_mean) / (self.target_std + 1e-8)

            return image, targets

    class DINOv2SimpleRegressor(nn.Module):
        """
        Simple DINOv2 feature extractor with MLP head.
        Uses global average pooled features for regression.
        """
        def __init__(self, num_targets=5, hidden_dim=512, dropout=0.3):
            super().__init__()

            # Load DINOv2 ViT-B/14
            self.backbone = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')

            # Freeze backbone
            for param in self.backbone.parameters():
                param.requires_grad = False

            feature_dim = 768  # DINOv2 ViT-B feature dimension

            # Simple MLP head
            self.head = nn.Sequential(
                nn.Linear(feature_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.LayerNorm(hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, num_targets),
            )

        def forward(self, x):
            with torch.no_grad():
                # Get CLS token features
                features = self.backbone(x)  # (B, 768)

            return self.head(features)

    class DINOv2PatchRegressor(nn.Module):
        """
        DINOv2 with spatial attention over patches.
        Better captures local vegetation patterns.
        """
        def __init__(self, num_targets=5, hidden_dim=256, dropout=0.3):
            super().__init__()

            # Load DINOv2 ViT-B/14
            self.backbone = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')

            # Freeze backbone
            for param in self.backbone.parameters():
                param.requires_grad = False

            feature_dim = 768

            # Spatial attention over patches
            self.attention = nn.Sequential(
                nn.Linear(feature_dim, hidden_dim),
                nn.Tanh(),
                nn.Linear(hidden_dim, 1),
            )

            # MLP head
            self.head = nn.Sequential(
                nn.Linear(feature_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, num_targets),
            )

        def forward(self, x):
            with torch.no_grad():
                # Get intermediate layers for patch tokens
                outputs = self.backbone.forward_features(x)
                patch_tokens = outputs['x_norm_patchtokens']  # (B, N, 768)

            # Attention-weighted pooling
            attn_weights = F.softmax(self.attention(patch_tokens), dim=1)  # (B, N, 1)
            pooled = (patch_tokens * attn_weights).sum(dim=1)  # (B, 768)

            return self.head(pooled)

    def train_epoch(model, loader, optimizer, criterion, scaler):
        model.train()
        total_loss = 0

        for images, targets in tqdm(loader, desc="Training"):
            images = images.to(DEVICE)
            targets = targets.to(DEVICE)

            optimizer.zero_grad()

            with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                outputs = model(images)
                loss = criterion(outputs, targets)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()

        return total_loss / len(loader)

    @torch.no_grad()
    def validate(model, loader, target_mean, target_std):
        model.eval()
        all_preds = []
        all_targets = []

        for images, targets in tqdm(loader, desc="Validating"):
            images = images.to(DEVICE)

            with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                outputs = model(images)

            all_preds.append(outputs.cpu())
            all_targets.append(targets.cpu())

        preds = torch.cat(all_preds, dim=0)
        targets = torch.cat(all_targets, dim=0)

        # Denormalize predictions (targets are already normalized in dataset)
        preds_denorm = preds * target_std + target_mean
        targets_denorm = targets * target_std + target_mean

        # Calculate R² for each target
        r2_scores = []
        for i, col in enumerate(TARGET_COLS):
            y_true = targets_denorm[:, i].numpy()
            y_pred = preds_denorm[:, i].numpy()

            ss_res = np.sum((y_true - y_pred) ** 2)
            ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)

            r2 = 1 - (ss_res / (ss_tot + 1e-8))
            r2_scores.append(r2)
            print(f"  {col}: R² = {r2:.4f}")

        return np.mean(r2_scores), preds_denorm

    # Main training
    print("=" * 60)
    print("DINOv2 Simple Regression")
    print("=" * 60)

    # Load data
    raw_df = pd.read_csv(Path(DATA_DIR) / "train.csv")
    print(f"Raw samples: {len(raw_df)}")

    # Pivot to wide format
    train_df = raw_df.pivot_table(
        index=['image_path', 'State'],
        columns='target_name',
        values='target',
        aggfunc='first'
    ).reset_index()

    train_df = train_df[['image_path', 'State'] + TARGET_COLS]
    print(f"Unique images: {len(train_df)}")

    # Calculate target statistics for normalization
    target_mean = torch.tensor([train_df[col].mean() for col in TARGET_COLS], dtype=torch.float32)
    target_std = torch.tensor([train_df[col].std() for col in TARGET_COLS], dtype=torch.float32)
    print(f"\nTarget means: {target_mean.numpy()}")
    print(f"Target stds: {target_std.numpy()}")

    # Transforms
    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
        transforms.RandomRotation(30),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    val_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # GroupKFold by State
    groups = train_df['State'].values
    gkfold = GroupKFold(n_splits=NUM_FOLDS)

    fold_scores = []

    for fold, (train_idx, val_idx) in enumerate(gkfold.split(train_df, groups=groups)):
        print(f"\n{'='*60}")
        print(f"Fold {fold + 1}/{NUM_FOLDS}")
        val_state = train_df.iloc[val_idx]['State'].unique()
        print(f"Validation state: {val_state}")
        print(f"{'='*60}")

        train_subset = train_df.iloc[train_idx]
        val_subset = train_df.iloc[val_idx]

        # Datasets
        train_dataset = BiomassDataset(
            train_subset, train_transform,
            target_mean=target_mean, target_std=target_std
        )
        val_dataset = BiomassDataset(
            val_subset, val_transform,
            target_mean=target_mean, target_std=target_std
        )

        train_loader = DataLoader(
            train_dataset, batch_size=BATCH_SIZE,
            shuffle=True, num_workers=4, pin_memory=True
        )
        val_loader = DataLoader(
            val_dataset, batch_size=BATCH_SIZE,
            shuffle=False, num_workers=4, pin_memory=True
        )

        # Model - use patch version for better spatial awareness
        model = DINOv2PatchRegressor(
            num_targets=5,
            hidden_dim=256,
            dropout=0.4
        ).to(DEVICE)

        # Only train the head
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in model.parameters())
        print(f"Trainable params: {trainable_params:,} / {total_params:,}")

        # Optimizer
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=LR,
            weight_decay=WEIGHT_DECAY
        )

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=NUM_EPOCHS, eta_min=1e-6
        )

        criterion = nn.HuberLoss(delta=1.0)  # More robust than MSE
        scaler = torch.amp.GradScaler()

        best_r2 = -float('inf')
        best_state = None
        patience_counter = 0

        for epoch in range(NUM_EPOCHS):
            print(f"\nEpoch {epoch + 1}/{NUM_EPOCHS}")

            train_loss = train_epoch(model, train_loader, optimizer, criterion, scaler)
            print(f"Train Loss: {train_loss:.4f}")

            val_r2, _ = validate(model, val_loader, target_mean, target_std)
            print(f"Val R²: {val_r2:.4f}")

            scheduler.step()

            if val_r2 > best_r2:
                best_r2 = val_r2
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
                print(f"  New best! R² = {best_r2:.4f}")
            else:
                patience_counter += 1
                if patience_counter >= PATIENCE:
                    print(f"  Early stopping at epoch {epoch + 1}")
                    break

        fold_scores.append(best_r2)

        # Save model
        save_path = Path(DATA_DIR) / f"dinov2_simple_fold{fold}.pth"
        torch.save({
            'model_state': best_state,
            'target_mean': target_mean,
            'target_std': target_std,
            'fold_r2': best_r2,
        }, save_path)
        print(f"Saved model to {save_path}")

        # Cleanup
        del model, optimizer, scheduler, train_loader, val_loader
        gc.collect()
        torch.cuda.empty_cache()

    vol.commit()

    print(f"\n{'='*60}")
    print("Final Results")
    print(f"{'='*60}")
    print(f"Fold R² scores: {fold_scores}")
    print(f"Mean R²: {np.mean(fold_scores):.4f} ± {np.std(fold_scores):.4f}")

    return fold_scores

if __name__ == "__main__":
    with modal.enable_output():
        with app.run():
            scores = train_dinov2_simple.remote()
            print(f"Training complete. Scores: {scores}")
