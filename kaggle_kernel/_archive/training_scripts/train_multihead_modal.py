"""
Multi-Head Regression with Classification Heads for Biomass Prediction
=======================================================================
Based on PlantTraits2024 winning approaches:
1. Log scaling for targets with high variance
2. Multi-head architecture (regression + classification bins)
3. ConvNeXt-V2 / Swin Transformer backbone options
4. CutMix augmentation
5. Ensemble of multiple models
"""

import modal
import os

# Modal setup
app = modal.App("multihead-biomass")
vol = modal.Volume.from_name("biomass-data", create_if_missing=True)
DATA_DIR = "/data"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.1.0",
        "torchvision",
        "timm>=0.9.0",
        "Pillow",
        "numpy",
        "pandas",
        "scikit-learn",
        "opencv-python-headless",
        "tqdm",
        "safetensors",
        "albumentations",
    )
)

@app.function(
    image=image,
    gpu="A100",
    timeout=10800,
    volumes={DATA_DIR: vol},
)
def train_multihead():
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
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    import cv2

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {DEVICE}")

    # Hyperparameters
    IMAGE_SIZE = 384
    BATCH_SIZE = 16
    NUM_EPOCHS = 50
    LR = 1e-4
    WEIGHT_DECAY = 0.01
    NUM_FOLDS = 4
    PATIENCE = 12

    # Classification bins for multi-head
    NUM_BINS = 20

    TARGET_COLS = ['Dry_Green_g', 'Dry_Dead_g', 'Dry_Clover_g', 'GDM_g', 'Dry_Total_g']

    # Targets that benefit from log scaling (low values with high variance)
    LOG_SCALE_TARGETS = ['Dry_Clover_g']

    def rand_bbox(size, lam):
        """Generate random bounding box for CutMix."""
        W, H = size[2], size[3]
        cut_rat = np.sqrt(1. - lam)
        cut_w = int(W * cut_rat)
        cut_h = int(H * cut_rat)

        cx = np.random.randint(W)
        cy = np.random.randint(H)

        bbx1 = np.clip(cx - cut_w // 2, 0, W)
        bby1 = np.clip(cy - cut_h // 2, 0, H)
        bbx2 = np.clip(cx + cut_w // 2, 0, W)
        bby2 = np.clip(cy + cut_h // 2, 0, H)

        return bbx1, bby1, bbx2, bby2

    class BiomassDataset(Dataset):
        def __init__(self, df, transform=None, target_stats=None, bin_edges=None, is_train=True):
            self.df = df.reset_index(drop=True)
            self.transform = transform
            self.target_stats = target_stats
            self.bin_edges = bin_edges
            self.is_train = is_train

        def __len__(self):
            return len(self.df)

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            img_path = Path(DATA_DIR) / row['image_path']

            image = cv2.imread(str(img_path))
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            if self.transform:
                augmented = self.transform(image=image)
                image = augmented['image']

            # Get raw targets
            raw_targets = torch.tensor([row[col] for col in TARGET_COLS], dtype=torch.float32)

            # Apply log scaling for specific targets
            targets = raw_targets.clone()
            for i, col in enumerate(TARGET_COLS):
                if col in LOG_SCALE_TARGETS:
                    targets[i] = torch.log1p(raw_targets[i])

            # Normalize
            if self.target_stats is not None:
                targets = (targets - self.target_stats['mean']) / (self.target_stats['std'] + 1e-8)

            # Get classification labels for bins
            bin_labels = torch.zeros(len(TARGET_COLS), dtype=torch.long)
            if self.bin_edges is not None:
                for i, col in enumerate(TARGET_COLS):
                    val = row[col]
                    if col in LOG_SCALE_TARGETS:
                        val = np.log1p(val)
                    bin_labels[i] = np.searchsorted(self.bin_edges[col], val) - 1
                    bin_labels[i] = np.clip(bin_labels[i], 0, NUM_BINS - 1)

            return image, targets, bin_labels, raw_targets

    class MultiHeadBiomassModel(nn.Module):
        """
        Multi-head model with:
        1. Regression head for continuous prediction
        2. Classification head for binned prediction
        3. Final combination
        """
        def __init__(self, backbone_name='convnextv2_base', num_targets=5, num_bins=20, dropout=0.3):
            super().__init__()

            # Backbone
            self.backbone = timm.create_model(
                backbone_name,
                pretrained=True,
                num_classes=0,  # Remove classifier
                drop_rate=dropout,
            )

            feature_dim = self.backbone.num_features
            hidden_dim = 512

            # Shared feature extractor
            self.shared = nn.Sequential(
                nn.Linear(feature_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )

            # Regression head
            self.reg_head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.LayerNorm(hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, num_targets),
            )

            # Classification heads (one per target)
            self.cls_heads = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim // 2),
                    nn.LayerNorm(hidden_dim // 2),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim // 2, num_bins),
                ) for _ in range(num_targets)
            ])

        def forward(self, x):
            features = self.backbone(x)
            shared = self.shared(features)

            # Regression predictions
            reg_preds = self.reg_head(shared)

            # Classification predictions for each target
            cls_preds = [head(shared) for head in self.cls_heads]
            cls_preds = torch.stack(cls_preds, dim=1)  # (B, num_targets, num_bins)

            return reg_preds, cls_preds

    class MultiHeadLoss(nn.Module):
        """Combined regression and classification loss."""
        def __init__(self, reg_weight=1.0, cls_weight=0.5):
            super().__init__()
            self.reg_weight = reg_weight
            self.cls_weight = cls_weight
            self.reg_loss = nn.HuberLoss(delta=1.0)
            self.cls_loss = nn.CrossEntropyLoss(label_smoothing=0.1)

        def forward(self, reg_preds, cls_preds, reg_targets, cls_targets):
            # Regression loss
            reg_l = self.reg_loss(reg_preds, reg_targets)

            # Classification loss (for each target)
            cls_l = 0
            for i in range(cls_preds.shape[1]):
                cls_l += self.cls_loss(cls_preds[:, i], cls_targets[:, i])
            cls_l /= cls_preds.shape[1]

            return self.reg_weight * reg_l + self.cls_weight * cls_l

    def get_transforms(image_size, is_train=True):
        if is_train:
            return A.Compose([
                A.RandomResizedCrop(size=(image_size, image_size), scale=(0.7, 1.0)),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.OneOf([
                    A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=1.0),
                    A.HueSaturationValue(hue_shift_limit=20, sat_shift_limit=30, val_shift_limit=30, p=1.0),
                ], p=0.5),
                A.OneOf([
                    A.GaussNoise(var_limit=(10.0, 50.0), p=1.0),
                    A.GaussianBlur(blur_limit=(3, 7), p=1.0),
                ], p=0.3),
                A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.2, rotate_limit=30, p=0.5),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2(),
            ])
        else:
            return A.Compose([
                A.Resize(height=image_size, width=image_size),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2(),
            ])

    def train_epoch(model, loader, optimizer, criterion, scaler, cutmix_prob=0.5):
        model.train()
        total_loss = 0

        for images, reg_targets, cls_targets, _ in tqdm(loader, desc="Training"):
            images = images.to(DEVICE)
            reg_targets = reg_targets.to(DEVICE)
            cls_targets = cls_targets.to(DEVICE)

            optimizer.zero_grad()

            # Apply CutMix with probability
            if np.random.rand() < cutmix_prob:
                lam = np.random.beta(1.0, 1.0)
                rand_index = torch.randperm(images.size(0)).to(DEVICE)

                bbx1, bby1, bbx2, bby2 = rand_bbox(images.size(), lam)
                images[:, :, bbx1:bbx2, bby1:bby2] = images[rand_index, :, bbx1:bbx2, bby1:bby2]

                # Mix targets
                lam_adjusted = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (images.size(2) * images.size(3)))
                reg_targets = lam_adjusted * reg_targets + (1 - lam_adjusted) * reg_targets[rand_index]

            with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                reg_preds, cls_preds = model(images)
                loss = criterion(reg_preds, cls_preds, reg_targets, cls_targets)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()

        return total_loss / len(loader)

    @torch.no_grad()
    def validate(model, loader, target_stats):
        model.eval()
        all_preds = []
        all_targets = []

        for images, _, _, raw_targets in tqdm(loader, desc="Validating"):
            images = images.to(DEVICE)

            with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                reg_preds, _ = model(images)

            all_preds.append(reg_preds.cpu())
            all_targets.append(raw_targets.cpu())

        preds = torch.cat(all_preds, dim=0)
        targets = torch.cat(all_targets, dim=0)

        # Denormalize predictions
        preds_denorm = preds * target_stats['std'] + target_stats['mean']

        # Reverse log scaling
        for i, col in enumerate(TARGET_COLS):
            if col in LOG_SCALE_TARGETS:
                preds_denorm[:, i] = torch.expm1(preds_denorm[:, i])

        # Calculate R² for each target
        r2_scores = []
        for i, col in enumerate(TARGET_COLS):
            y_true = targets[:, i].numpy()
            y_pred = preds_denorm[:, i].numpy()

            # Clip negative predictions
            y_pred = np.maximum(y_pred, 0)

            ss_res = np.sum((y_true - y_pred) ** 2)
            ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)

            r2 = 1 - (ss_res / (ss_tot + 1e-8))
            r2_scores.append(r2)
            print(f"  {col}: R² = {r2:.4f}")

        return np.mean(r2_scores), preds_denorm

    # Main training
    print("=" * 60)
    print("Multi-Head Regression + Classification")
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

    # Calculate target statistics (with log scaling applied)
    target_values = train_df[TARGET_COLS].copy()
    for col in LOG_SCALE_TARGETS:
        target_values[col] = np.log1p(target_values[col])

    target_stats = {
        'mean': torch.tensor([target_values[col].mean() for col in TARGET_COLS], dtype=torch.float32),
        'std': torch.tensor([target_values[col].std() for col in TARGET_COLS], dtype=torch.float32),
    }
    print(f"\nTarget means (log-scaled where applicable): {target_stats['mean'].numpy()}")
    print(f"Target stds: {target_stats['std'].numpy()}")

    # Calculate bin edges for classification
    bin_edges = {}
    for col in TARGET_COLS:
        vals = target_values[col].values
        bin_edges[col] = np.quantile(vals, np.linspace(0, 1, NUM_BINS + 1))
    print(f"Created {NUM_BINS} bins for classification heads")

    # Transforms
    train_transform = get_transforms(IMAGE_SIZE, is_train=True)
    val_transform = get_transforms(IMAGE_SIZE, is_train=False)

    # GroupKFold by State
    groups = train_df['State'].values
    gkfold = GroupKFold(n_splits=NUM_FOLDS)

    fold_scores = []

    # Train multiple backbones
    backbones = [
        ('convnextv2_base', 0.4),  # (backbone, dropout)
    ]

    for backbone_name, dropout in backbones:
        print(f"\n{'#'*60}")
        print(f"Training backbone: {backbone_name}")
        print(f"{'#'*60}")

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
                target_stats=target_stats, bin_edges=bin_edges
            )
            val_dataset = BiomassDataset(
                val_subset, val_transform,
                target_stats=target_stats, bin_edges=bin_edges
            )

            train_loader = DataLoader(
                train_dataset, batch_size=BATCH_SIZE,
                shuffle=True, num_workers=4, pin_memory=True
            )
            val_loader = DataLoader(
                val_dataset, batch_size=BATCH_SIZE,
                shuffle=False, num_workers=4, pin_memory=True
            )

            # Model
            model = MultiHeadBiomassModel(
                backbone_name=backbone_name,
                num_targets=5,
                num_bins=NUM_BINS,
                dropout=dropout
            ).to(DEVICE)

            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            total_params = sum(p.numel() for p in model.parameters())
            print(f"Trainable params: {trainable_params:,} / {total_params:,}")

            # Optimizer with layer-wise learning rate decay
            backbone_params = [p for n, p in model.named_parameters() if 'backbone' in n]
            head_params = [p for n, p in model.named_parameters() if 'backbone' not in n]

            optimizer = torch.optim.AdamW([
                {'params': backbone_params, 'lr': LR * 0.1},
                {'params': head_params, 'lr': LR},
            ], weight_decay=WEIGHT_DECAY)

            scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                optimizer, T_0=10, T_mult=2, eta_min=1e-6
            )

            criterion = MultiHeadLoss(reg_weight=1.0, cls_weight=0.3)
            scaler = torch.amp.GradScaler()

            best_r2 = -float('inf')
            best_state = None
            patience_counter = 0

            for epoch in range(NUM_EPOCHS):
                print(f"\nEpoch {epoch + 1}/{NUM_EPOCHS}")

                train_loss = train_epoch(model, train_loader, optimizer, criterion, scaler, cutmix_prob=0.3)
                print(f"Train Loss: {train_loss:.4f}")

                val_r2, _ = validate(model, val_loader, target_stats)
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
            save_path = Path(DATA_DIR) / f"multihead_{backbone_name}_fold{fold}.pth"
            torch.save({
                'model_state': best_state,
                'target_stats': target_stats,
                'bin_edges': bin_edges,
                'backbone_name': backbone_name,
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
            scores = train_multihead.remote()
            print(f"Training complete. Scores: {scores}")
