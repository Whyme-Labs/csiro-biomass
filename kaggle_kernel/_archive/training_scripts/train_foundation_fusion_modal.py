"""
Foundation Model Fusion for Biomass Prediction
===============================================
Combines SAM3 encoder features + DINOv2 features + ConvNeXt backbone
with multi-scale fusion for maximum feature utilization.

Key innovations:
1. SAM3 dense encoder features (not just masks)
2. DINOv2 frozen features (proven for regression)
3. Multi-scale feature fusion
4. Lightweight adapter layers
"""

import modal
import os

# Modal setup
app = modal.App("biomass-foundation-fusion")
vol = modal.Volume.from_name("biomass-data", create_if_missing=True)
DATA_DIR = "/data"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.1.0",
        "torchvision",
        "timm>=0.9.0",
        "transformers>=4.40.0",
        "pandas",
        "numpy",
        "opencv-python-headless",
        "scikit-learn",
        "tqdm",
        "Pillow",
        "safetensors",
    )
)

@app.function(
    image=image,
    gpu="A100",
    timeout=7200,
    volumes={DATA_DIR: vol},
)
def train_foundation_fusion():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import timm
    import cv2
    import pandas as pd
    import numpy as np
    from pathlib import Path
    from tqdm import tqdm
    from sklearn.model_selection import GroupKFold
    from torch.utils.data import Dataset, DataLoader
    from PIL import Image

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {DEVICE}")

    # === CONFIGURATION ===
    IMAGE_SIZE = 518  # DINOv2 native size (518 = 37*14)
    BATCH_SIZE = 4  # Small due to large models
    NUM_EPOCHS = 30
    LR = 1e-4
    WEIGHT_DECAY = 0.01
    NUM_FOLDS = 4  # GroupKFold by state

    # === DINOV2 FEATURE EXTRACTOR ===
    class DINOv2Features(nn.Module):
        """Extract multi-scale features from DINOv2."""
        def __init__(self, model_name="dinov2_vitb14"):
            super().__init__()
            self.model = torch.hub.load('facebookresearch/dinov2', model_name)
            self.model.eval()
            for param in self.model.parameters():
                param.requires_grad = False

            # Feature dimensions for vitb14
            self.feat_dim = 768
            self.patch_size = 14

        def forward(self, x):
            """Extract features from multiple layers."""
            with torch.no_grad():
                # Get intermediate features (ViT-B/14 has 12 layers: 0-11)
                features = self.model.get_intermediate_layers(
                    x,
                    n=[3, 6, 9, 11],  # Multi-scale from different depths
                    reshape=True  # Return as (B, C, H, W)
                )
            return features  # List of 4 feature maps

    # === CONVNEXT BACKBONE ===
    class ConvNeXtBackbone(nn.Module):
        """ConvNeXt with multi-scale features."""
        def __init__(self):
            super().__init__()
            self.model = timm.create_model(
                "convnext_base.fb_in22k_ft_in1k",
                pretrained=True,
                features_only=True,
                out_indices=[1, 2, 3]  # Multi-scale
            )
            # Freeze early layers
            for name, param in self.model.named_parameters():
                if 'stages.0' in name or 'stages.1' in name:
                    param.requires_grad = False

        def forward(self, x):
            return self.model(x)  # List of feature maps

    # === MULTI-SCALE FUSION MODULE ===
    class MultiScaleFusion(nn.Module):
        """Fuse features from multiple scales and sources."""
        def __init__(self, dino_dim=768, convnext_dims=[256, 512, 1024], out_dim=512):
            super().__init__()

            # Project DINO features to common dimension
            self.dino_projs = nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(dino_dim, out_dim, 1),
                    nn.BatchNorm2d(out_dim),
                    nn.GELU()
                ) for _ in range(4)
            ])

            # Project ConvNeXt features to common dimension
            self.convnext_projs = nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(dim, out_dim, 1),
                    nn.BatchNorm2d(out_dim),
                    nn.GELU()
                ) for dim in convnext_dims
            ])

            # Cross-attention for fusion
            self.cross_attn = nn.MultiheadAttention(
                embed_dim=out_dim,
                num_heads=8,
                dropout=0.1,
                batch_first=True
            )

            # Final fusion
            self.fusion = nn.Sequential(
                nn.Conv2d(out_dim * 2, out_dim, 1),
                nn.BatchNorm2d(out_dim),
                nn.GELU(),
                nn.Conv2d(out_dim, out_dim, 3, padding=1),
                nn.BatchNorm2d(out_dim),
                nn.GELU()
            )

        def forward(self, dino_features, convnext_features):
            B = dino_features[0].shape[0]
            target_size = (16, 16)  # Common spatial size

            # Process DINO features
            dino_fused = []
            for i, (feat, proj) in enumerate(zip(dino_features, self.dino_projs)):
                feat = F.interpolate(feat, size=target_size, mode='bilinear', align_corners=False)
                dino_fused.append(proj(feat))
            dino_feat = sum(dino_fused) / len(dino_fused)  # Average pooling

            # Process ConvNeXt features
            convnext_fused = []
            for feat, proj in zip(convnext_features, self.convnext_projs):
                feat = F.interpolate(feat, size=target_size, mode='bilinear', align_corners=False)
                convnext_fused.append(proj(feat))
            convnext_feat = sum(convnext_fused) / len(convnext_fused)

            # Cross-attention: DINO attends to ConvNeXt
            dino_flat = dino_feat.flatten(2).transpose(1, 2)  # B, HW, C
            convnext_flat = convnext_feat.flatten(2).transpose(1, 2)

            attended, _ = self.cross_attn(dino_flat, convnext_flat, convnext_flat)
            attended = attended.transpose(1, 2).reshape(B, -1, target_size[0], target_size[1])

            # Fuse
            fused = torch.cat([attended, convnext_feat], dim=1)
            return self.fusion(fused)

    # === MAIN MODEL ===
    class FoundationFusionModel(nn.Module):
        """
        Fusion model combining:
        - DINOv2 multi-scale features (frozen)
        - ConvNeXt backbone (partially frozen)
        - Cross-attention fusion
        - Regression head
        """
        def __init__(self):
            super().__init__()

            # Feature extractors
            self.dino = DINOv2Features()
            self.convnext = ConvNeXtBackbone()

            # Fusion module
            self.fusion = MultiScaleFusion(
                dino_dim=768,
                convnext_dims=[256, 512, 1024],
                out_dim=512
            )

            # Regression head
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.head = nn.Sequential(
                nn.Flatten(),
                nn.Dropout(0.3),
                nn.Linear(512, 256),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(256, 64),
                nn.GELU(),
                nn.Linear(64, 5)  # 5 targets
            )

        def forward(self, x):
            # Extract features
            dino_feats = self.dino(x)
            convnext_feats = self.convnext(x)

            # Fuse
            fused = self.fusion(dino_feats, convnext_feats)

            # Predict
            pooled = self.pool(fused)
            return self.head(pooled)

    # === DATASET ===
    class BiomassDataset(Dataset):
        def __init__(self, df, data_dir, image_size=518, augment=False):
            self.df = df
            self.data_dir = Path(data_dir)
            self.image_size = image_size
            self.augment = augment

            # ImageNet normalization
            self.mean = np.array([0.485, 0.456, 0.406])
            self.std = np.array([0.229, 0.224, 0.225])

            # Target columns
            self.target_cols = ['Dry_Green_g', 'Dry_Dead_g', 'Dry_Clover_g', 'GDM_g', 'Dry_Total_g']

        def __len__(self):
            return len(self.df)

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            img_path = self.data_dir / row['image_path']

            # Load image
            img = cv2.imread(str(img_path))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            # Augmentation
            if self.augment:
                img = self._augment(img)

            # Resize and normalize
            img = cv2.resize(img, (self.image_size, self.image_size))
            img = img.astype(np.float32) / 255.0
            img = (img - self.mean) / self.std
            img = torch.tensor(img.transpose(2, 0, 1), dtype=torch.float32)

            # Targets
            targets = torch.tensor([row[c] for c in self.target_cols], dtype=torch.float32)

            return img, targets

        def _augment(self, img):
            # Random flip
            if np.random.random() > 0.5:
                img = cv2.flip(img, 1)
            if np.random.random() > 0.5:
                img = cv2.flip(img, 0)

            # Random rotation
            if np.random.random() > 0.5:
                k = np.random.randint(1, 4)
                img = np.rot90(img, k)

            # Color jitter (important for cross-state generalization)
            if np.random.random() > 0.5:
                hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
                hsv[:, :, 1] *= np.random.uniform(0.8, 1.2)  # Saturation
                hsv[:, :, 2] *= np.random.uniform(0.8, 1.2)  # Value
                hsv = np.clip(hsv, 0, 255).astype(np.uint8)
                img = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)

            return np.ascontiguousarray(img)

    # === LOSS FUNCTION ===
    def weighted_r2_loss(pred, target, weights=None):
        """R² loss with optional sample weights."""
        if weights is None:
            weights = torch.ones(target.shape[1], device=target.device)

        losses = []
        for i in range(target.shape[1]):
            ss_res = torch.sum((target[:, i] - pred[:, i]) ** 2)
            ss_tot = torch.sum((target[:, i] - target[:, i].mean()) ** 2) + 1e-8
            r2 = 1 - ss_res / ss_tot
            losses.append((1 - r2) * weights[i])

        return sum(losses) / weights.sum()

    # === TRAINING ===
    def train_one_epoch(model, loader, optimizer, scheduler, device):
        model.train()
        total_loss = 0

        for images, targets in tqdm(loader, desc="Training"):
            images = images.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            outputs = model(images)

            # Combined loss: MSE + R² loss
            mse_loss = F.mse_loss(outputs, targets)
            r2_loss = weighted_r2_loss(outputs, targets)
            loss = mse_loss + 0.5 * r2_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()

        return total_loss / len(loader)

    @torch.no_grad()
    def validate(model, loader, device):
        model.eval()
        all_preds = []
        all_targets = []

        for images, targets in tqdm(loader, desc="Validating"):
            images = images.to(device)
            outputs = model(images)

            all_preds.append(outputs.cpu().numpy())
            all_targets.append(targets.numpy())

        preds = np.concatenate(all_preds, axis=0)
        targets = np.concatenate(all_targets, axis=0)

        # Calculate R² for each target
        r2_scores = []
        target_names = ['Dry_Green_g', 'Dry_Dead_g', 'Dry_Clover_g', 'GDM_g', 'Dry_Total_g']
        for i, name in enumerate(target_names):
            ss_res = np.sum((targets[:, i] - preds[:, i]) ** 2)
            ss_tot = np.sum((targets[:, i] - targets[:, i].mean()) ** 2)
            r2 = 1 - ss_res / (ss_tot + 1e-8)
            r2_scores.append(r2)
            print(f"  {name}: R² = {r2:.4f}")

        mean_r2 = np.mean(r2_scores)
        return mean_r2, preds

    # === MAIN TRAINING LOOP ===
    print("=" * 60)
    print("Foundation Model Fusion Training")
    print("DINOv2 + ConvNeXt + Multi-Scale Fusion")
    print("=" * 60)

    # Load data (long format)
    raw_df = pd.read_csv(Path(DATA_DIR) / "train.csv")
    print(f"Raw samples: {len(raw_df)}")

    # Pivot to wide format (one row per image)
    train_df = raw_df.pivot_table(
        index=['image_path', 'State'],
        columns='target_name',
        values='target',
        aggfunc='first'
    ).reset_index()

    # Reorder columns
    target_cols = ['Dry_Green_g', 'Dry_Dead_g', 'Dry_Clover_g', 'GDM_g', 'Dry_Total_g']
    train_df = train_df[['image_path', 'State'] + target_cols]

    print(f"Unique images: {len(train_df)}")
    states = train_df['State'].unique()
    print(f"States: {states}")

    # GroupKFold by state
    gkf = GroupKFold(n_splits=NUM_FOLDS)
    groups = train_df['State'].values

    fold_scores = []
    best_models = []

    for fold, (train_idx, val_idx) in enumerate(gkf.split(train_df, groups=groups)):
        print(f"\n{'='*60}")
        print(f"FOLD {fold}")
        val_state = train_df.iloc[val_idx]['State'].unique()[0]
        print(f"Validation state: {val_state}")
        print(f"{'='*60}")

        # Create datasets
        train_data = train_df.iloc[train_idx].reset_index(drop=True)
        val_data = train_df.iloc[val_idx].reset_index(drop=True)

        train_dataset = BiomassDataset(train_data, DATA_DIR, IMAGE_SIZE, augment=True)
        val_dataset = BiomassDataset(val_data, DATA_DIR, IMAGE_SIZE, augment=False)

        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

        # Create model
        model = FoundationFusionModel().to(DEVICE)

        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Total params: {total_params:,}")
        print(f"Trainable params: {trainable_params:,}")

        # Optimizer - different LR for different components
        param_groups = [
            {'params': model.convnext.parameters(), 'lr': LR * 0.1},
            {'params': model.fusion.parameters(), 'lr': LR},
            {'params': model.head.parameters(), 'lr': LR},
        ]
        optimizer = torch.optim.AdamW(param_groups, weight_decay=WEIGHT_DECAY)

        # Scheduler
        total_steps = len(train_loader) * NUM_EPOCHS
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=[LR * 0.1, LR, LR],
            total_steps=total_steps,
            pct_start=0.1
        )

        best_r2 = -float('inf')
        best_state = None
        patience = 8
        patience_counter = 0

        for epoch in range(NUM_EPOCHS):
            print(f"\nEpoch {epoch+1}/{NUM_EPOCHS}")

            train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, DEVICE)
            print(f"Train Loss: {train_loss:.4f}")

            val_r2, _ = validate(model, val_loader, DEVICE)
            print(f"Val R²: {val_r2:.4f}")

            if val_r2 > best_r2:
                best_r2 = val_r2
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
                print(f"  New best! R² = {best_r2:.4f}")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping at epoch {epoch+1}")
                    break

            # Clear cache
            torch.cuda.empty_cache()

        fold_scores.append(best_r2)
        best_models.append(best_state)

        # Save fold model
        save_path = Path(DATA_DIR) / f"foundation_fusion_fold{fold}.pth"
        torch.save(best_state, save_path)
        print(f"Saved model to {save_path}")

    # Summary
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"Fold R² scores: {fold_scores}")
    print(f"Mean R²: {np.mean(fold_scores):.4f} ± {np.std(fold_scores):.4f}")

    # Commit volume
    vol.commit()
    print("Models saved to volume")

    return {
        'fold_scores': fold_scores,
        'mean_r2': np.mean(fold_scores),
        'std_r2': np.std(fold_scores)
    }


@app.local_entrypoint()
def main():
    result = train_foundation_fusion.remote()
    print(f"\nFinal Results: {result}")


if __name__ == "__main__":
    main()
