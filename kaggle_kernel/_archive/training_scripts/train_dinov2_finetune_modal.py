"""
DINOv2 Fine-tuning for Biomass Prediction
==========================================
Unfreeze backbone with layer-wise learning rate decay.
This allows DINOv2 to adapt to agricultural imagery.
"""

import modal
import os

app = modal.App("dinov2-finetune-biomass")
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
        "tqdm",
        "albumentations",
    )
)

@app.function(
    image=image,
    gpu="A100",
    timeout=10800,
    volumes={DATA_DIR: vol},
)
def train_dinov2_finetune():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    from torchvision import transforms
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    from PIL import Image
    import numpy as np
    import pandas as pd
    from pathlib import Path
    from sklearn.model_selection import KFold
    from tqdm import tqdm
    import gc

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {DEVICE}")

    # Hyperparameters
    IMAGE_SIZE = 518  # DINOv2 optimal size
    BATCH_SIZE = 8  # Smaller for fine-tuning
    NUM_EPOCHS = 30
    BASE_LR = 1e-5  # Lower LR for backbone
    HEAD_LR = 1e-3  # Higher LR for head
    WEIGHT_DECAY = 0.05
    NUM_FOLDS = 5
    PATIENCE = 8
    LAYER_DECAY = 0.75  # Learning rate decay per layer

    TARGET_COLS = ['Dry_Green_g', 'Dry_Dead_g', 'Dry_Clover_g', 'GDM_g', 'Dry_Total_g']

    class BiomassDataset(Dataset):
        def __init__(self, df, transform=None, target_mean=None, target_std=None):
            self.df = df.reset_index(drop=True)
            self.transform = transform
            self.target_mean = target_mean
            self.target_std = target_std

        def __len__(self):
            return len(self.df)

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            img_path = Path(DATA_DIR) / row['image_path']

            image = np.array(Image.open(img_path).convert('RGB'))

            if self.transform:
                augmented = self.transform(image=image)
                image = augmented['image']

            targets = torch.tensor([row[col] for col in TARGET_COLS], dtype=torch.float32)

            if self.target_mean is not None and self.target_std is not None:
                targets = (targets - self.target_mean) / (self.target_std + 1e-8)

            return image, targets

    class DINOv2FineTune(nn.Module):
        """
        DINOv2 with unfrozen backbone for fine-tuning.
        Uses attention pooling over patch tokens.
        """
        def __init__(self, num_targets=5, hidden_dim=256, dropout=0.4):
            super().__init__()

            # Load DINOv2 ViT-B/14
            self.backbone = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14')

            # Unfreeze backbone for fine-tuning
            for param in self.backbone.parameters():
                param.requires_grad = True

            feature_dim = 768

            # Spatial attention over patches
            self.attention = nn.Sequential(
                nn.Linear(feature_dim, hidden_dim),
                nn.Tanh(),
                nn.Linear(hidden_dim, 1),
            )

            # MLP head with stronger regularization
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
            # Get patch tokens (with gradients now!)
            outputs = self.backbone.forward_features(x)
            patch_tokens = outputs['x_norm_patchtokens']  # (B, N, 768)

            # Attention-weighted pooling
            attn_weights = F.softmax(self.attention(patch_tokens), dim=1)
            pooled = (patch_tokens * attn_weights).sum(dim=1)

            return self.head(pooled)

    def get_layer_wise_lr_groups(model, base_lr, head_lr, layer_decay):
        """Create parameter groups with layer-wise learning rate decay."""
        param_groups = []

        # Head parameters - highest LR
        head_params = list(model.attention.parameters()) + list(model.head.parameters())
        param_groups.append({
            'params': head_params,
            'lr': head_lr,
            'name': 'head'
        })

        # Backbone parameters with layer-wise decay
        # DINOv2 ViT-B has 12 transformer blocks
        num_layers = 12

        for name, param in model.backbone.named_parameters():
            if 'blocks' in name:
                # Extract block number
                block_num = int(name.split('blocks.')[1].split('.')[0])
                # Earlier blocks get smaller LR
                lr = base_lr * (layer_decay ** (num_layers - block_num - 1))
            else:
                # Patch embed, cls token, etc. - use smallest LR
                lr = base_lr * (layer_decay ** num_layers)

            param_groups.append({
                'params': [param],
                'lr': lr,
                'name': name
            })

        return param_groups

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

        # Denormalize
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
    print("DINOv2 Fine-tuning (Unfrozen Backbone)")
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

    # Target statistics
    target_mean = torch.tensor([train_df[col].mean() for col in TARGET_COLS], dtype=torch.float32)
    target_std = torch.tensor([train_df[col].std() for col in TARGET_COLS], dtype=torch.float32)
    print(f"\nTarget means: {target_mean.numpy()}")
    print(f"Target stds: {target_std.numpy()}")

    # Augmentations
    train_transform = A.Compose([
        A.Resize(IMAGE_SIZE, IMAGE_SIZE),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1, p=0.8),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.GaussNoise(p=0.3),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])

    val_transform = A.Compose([
        A.Resize(IMAGE_SIZE, IMAGE_SIZE),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])

    # Random KFold (more training data, but CV may be optimistic)
    kfold = KFold(n_splits=NUM_FOLDS, shuffle=True, random_state=42)

    fold_scores = []

    for fold, (train_idx, val_idx) in enumerate(kfold.split(train_df)):
        print(f"\n{'='*60}")
        print(f"Fold {fold + 1}/{NUM_FOLDS}")
        print(f"{'='*60}")

        train_subset = train_df.iloc[train_idx]
        val_subset = train_df.iloc[val_idx]

        print(f"Train: {len(train_subset)}, Val: {len(val_subset)}")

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

        # Model
        model = DINOv2FineTune(
            num_targets=5,
            hidden_dim=256,
            dropout=0.4
        ).to(DEVICE)

        # Parameter count
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in model.parameters())
        print(f"Trainable params: {trainable_params:,} / {total_params:,}")

        # Optimizer with layer-wise LR
        param_groups = get_layer_wise_lr_groups(model, BASE_LR, HEAD_LR, LAYER_DECAY)
        optimizer = torch.optim.AdamW(param_groups, weight_decay=WEIGHT_DECAY)

        # Cosine annealing with warmup
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=[HEAD_LR] + [BASE_LR * (LAYER_DECAY ** i) for i in range(12, -1, -1)] * 10,
            epochs=NUM_EPOCHS,
            steps_per_epoch=len(train_loader),
            pct_start=0.1,  # 10% warmup
        )

        criterion = nn.HuberLoss(delta=1.0)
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
        save_path = Path(DATA_DIR) / f"dinov2_finetune_fold{fold}.pth"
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
            scores = train_dinov2_finetune.remote()
            print(f"Training complete. Scores: {scores}")
