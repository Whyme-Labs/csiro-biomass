"""
Fine-tune on Biomass with Pretrained Vegetation Encoder
========================================================
Uses ConvNeXt encoder pretrained on VegAnn segmentation task
to transfer vegetation-specific features to biomass prediction.

Key improvements:
1. Encoder has learned vegetation vs background from 3.7k+ images
2. Better vegetation representation for biomass prediction
3. Optional SAM3 background masking for cleaner inputs
"""
import modal
app = modal.App("train-pretrained-vegetation-biomass")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.6.0", "torchvision",
        extra_options="--index-url https://download.pytorch.org/whl/cu124"
    )
    .pip_install(
        "timm", "albumentations", "opencv-python-headless",
        "pandas", "numpy<2", "tqdm", "scikit-learn"
    )
)

vol = modal.Volume.from_name("biomass-data", create_if_missing=True)


@app.function(image=image, gpu="A100", timeout=14400, volumes={"/data": vol})
def train():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import timm
    import albumentations as A
    import cv2
    import pandas as pd
    import numpy as np
    from pathlib import Path
    from torch.utils.data import Dataset, DataLoader
    from tqdm import tqdm
    from sklearn.model_selection import KFold

    DATA_DIR = Path("/data")
    PRETRAINED_DIR = DATA_DIR / "pretrained_combined"  # Combined VegAnn + GrassClover
    MASK_DIR = DATA_DIR / "vegetation_masks"
    DEVICE = "cuda"
    IMAGE_SIZE = 384
    BATCH_SIZE = 16
    NUM_EPOCHS = 150
    LR = 3e-4
    WEIGHT_DECAY = 0.05
    PATIENCE = 20
    USE_SAM3_MASKS = MASK_DIR.exists()  # Auto-detect if masks available

    print("=" * 60)
    print("FINE-TUNING WITH PRETRAINED VEGETATION ENCODER")
    print("=" * 60)
    print(f"Image size: {IMAGE_SIZE}")
    print(f"SAM3 masks available: {USE_SAM3_MASKS}")

    # =========================================
    # Vegetation Indices
    # =========================================
    def compute_veg_indices(img):
        img_float = img.astype(np.float32) / 255.0
        R, G, B = img_float[:,:,0], img_float[:,:,1], img_float[:,:,2]
        eps = 1e-6
        exg = np.clip((2*G - R - B + 1) / 2, 0, 1)
        vari = np.clip(((G - R) / (G + R - B + eps) + 1) / 2, 0, 1)
        gli = np.clip(((2*G - R - B) / (2*G + R + B + eps) + 1) / 2, 0, 1)
        return np.stack([R, G, B, exg, vari, gli], axis=-1)

    MEAN = np.array([0.485, 0.456, 0.406, 0.5, 0.5, 0.5])
    STD = np.array([0.229, 0.224, 0.225, 0.25, 0.25, 0.25])

    train_transform = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.3),
    ])

    # =========================================
    # Dataset
    # =========================================
    class BiomassDataset(Dataset):
        def __init__(self, df, data_dir, transform=None, is_train=True, use_masks=False, mask_dir=None):
            self.df = df.groupby("image_path").first().reset_index()
            self.data_dir = data_dir
            self.transform = transform
            self.is_train = is_train
            self.use_masks = use_masks
            self.mask_dir = mask_dir

            # Pre-load targets
            self.targets = {}
            for _, row in df.iterrows():
                img_path = row["image_path"]
                if img_path not in self.targets:
                    self.targets[img_path] = {}
                self.targets[img_path][row["target_name"]] = row["target"]

        def __len__(self):
            return len(self.df)

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            img_path = self.data_dir / row["image_path"]
            img = cv2.imread(str(img_path))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

            # Optionally apply SAM3 mask
            if self.use_masks and self.mask_dir is not None:
                safe_name = row["image_path"].replace('/', '_').replace('.jpg', '.npy')
                mask_path = self.mask_dir / f"mask_384_{safe_name}"
                if mask_path.exists():
                    mask = np.load(mask_path).astype(np.float32)
                    mask = cv2.resize(mask, (IMAGE_SIZE, IMAGE_SIZE))
                    # Apply mask - multiply by mask to remove background
                    mask_3ch = np.stack([mask, mask, mask], axis=-1)
                    # Keep 50% of background for context
                    img = (img * (0.5 + 0.5 * mask_3ch)).astype(np.uint8)

            if self.transform and self.is_train:
                img = self.transform(image=img)["image"]

            img_6ch = compute_veg_indices(img)
            img_6ch = (img_6ch - MEAN) / STD
            img_6ch = np.transpose(img_6ch, (2, 0, 1)).astype(np.float32)

            targets = self.targets[row["image_path"]]
            y = np.array([
                targets.get("Dry_Green_g", 0),
                targets.get("Dry_Dead_g", 0),
                targets.get("Dry_Clover_g", 0),
            ], dtype=np.float32)

            return torch.tensor(img_6ch), torch.tensor(y)

    # =========================================
    # Model with Pretrained Encoder
    # =========================================
    class PretrainedVegetationModel(nn.Module):
        def __init__(self, encoder_name="convnext_base.fb_in22k_ft_in1k", in_channels=6,
                     pretrained_encoder_path=None):
            super().__init__()

            # Create encoder with SAME config as pretraining (features_only=True)
            # This ensures weight keys match
            self.encoder = timm.create_model(
                encoder_name,
                pretrained=True,
                features_only=True,
                out_indices=[0, 1, 2, 3],  # Same as pretraining
                in_chans=in_channels
            )

            # Load pretrained vegetation encoder if available
            if pretrained_encoder_path is not None and pretrained_encoder_path.exists():
                print(f"Loading pretrained vegetation encoder from: {pretrained_encoder_path}")
                pretrained_state = torch.load(pretrained_encoder_path, map_location="cpu")

                print(f"  Pretrained keys: {len(pretrained_state)} layers")
                print(f"  Model keys: {len(self.encoder.state_dict())} layers")

                # Map weights - handle channel expansion for first conv
                model_state = self.encoder.state_dict()
                loaded_count = 0
                skipped = []

                for key, value in pretrained_state.items():
                    if key in model_state:
                        if value.shape == model_state[key].shape:
                            model_state[key] = value
                            loaded_count += 1
                        elif 'stem.0.weight' in key and value.shape[1] == 3:
                            # Expand 3ch -> 6ch: copy RGB, init extra with mean
                            print(f"  Expanding {key}: {value.shape} -> {model_state[key].shape}")
                            new_weight = model_state[key].clone()
                            new_weight[:, :3, :, :] = value
                            new_weight[:, 3:, :, :] = value.mean(dim=1, keepdim=True).expand_as(new_weight[:, 3:, :, :])
                            new_weight[:, 3:, :, :] += torch.randn_like(new_weight[:, 3:, :, :]) * 0.01
                            model_state[key] = new_weight
                            loaded_count += 1
                        else:
                            skipped.append(f"{key}: {value.shape} vs {model_state[key].shape}")
                    else:
                        skipped.append(f"{key}: not in model")

                if skipped:
                    print(f"  Skipped {len(skipped)} layers")

                self.encoder.load_state_dict(model_state, strict=False)
                print(f"  Loaded {loaded_count}/{len(pretrained_state)} layers")
            else:
                print("No pretrained vegetation encoder found, using ImageNet weights")

            # Get feature dimensions from encoder stages
            with torch.no_grad():
                dummy = torch.zeros(1, in_channels, IMAGE_SIZE, IMAGE_SIZE)
                features = self.encoder(dummy)
                # Use last stage features (highest level)
                feat_dim = features[-1].shape[1]
            print(f"Feature dimension (last stage): {feat_dim}")

            # Global pooling + head
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.head = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(feat_dim, 256),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(256, 3)
            )

        def forward(self, x):
            features = self.encoder(x)
            # Use last stage (deepest features)
            feat = self.pool(features[-1]).flatten(1)
            out = self.head(feat)
            return F.softplus(out)  # Ensure positive outputs

    # =========================================
    # Training
    # =========================================
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    print(f"\nLoaded {len(train_df)} rows")

    # Check for pretrained encoder (from combined VegAnn + GrassClover training)
    encoder_path = PRETRAINED_DIR / "convnext_combined_encoder.pth"
    print(f"Pretrained encoder exists: {encoder_path.exists()}")

    # K-Fold cross-validation
    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    unique_images = train_df["image_path"].unique()
    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(kfold.split(unique_images)):
        print(f"\n{'='*60}")
        print(f"FOLD {fold + 1}")
        print(f"{'='*60}")

        train_images = unique_images[train_idx]
        val_images = unique_images[val_idx]

        train_fold_df = train_df[train_df["image_path"].isin(train_images)]
        val_fold_df = train_df[train_df["image_path"].isin(val_images)]

        train_dataset = BiomassDataset(
            train_fold_df, DATA_DIR, train_transform, is_train=True,
            use_masks=USE_SAM3_MASKS, mask_dir=MASK_DIR
        )
        val_dataset = BiomassDataset(
            val_fold_df, DATA_DIR, None, is_train=False,
            use_masks=USE_SAM3_MASKS, mask_dir=MASK_DIR
        )

        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

        # Create model with pretrained encoder
        model = PretrainedVegetationModel(
            encoder_name="convnext_base.fb_in22k_ft_in1k",
            in_channels=6,
            pretrained_encoder_path=encoder_path if encoder_path.exists() else None
        ).to(DEVICE)

        # Loss and optimizer
        criterion = nn.HuberLoss(delta=5.0)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, NUM_EPOCHS)

        best_val_loss = float('inf')
        best_model_state = None
        patience_counter = 0

        for epoch in range(NUM_EPOCHS):
            # Training
            model.train()
            train_loss = 0.0

            pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}")
            for images, targets in pbar:
                images = images.to(DEVICE)
                targets = targets.to(DEVICE)

                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, targets)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                train_loss += loss.item()
                pbar.set_postfix({'loss': loss.item()})

            train_loss /= len(train_loader)

            # Validation
            model.eval()
            val_loss = 0.0
            all_preds = []
            all_targets = []

            with torch.no_grad():
                for images, targets in val_loader:
                    images = images.to(DEVICE)
                    targets = targets.to(DEVICE)

                    outputs = model(images)
                    loss = criterion(outputs, targets)
                    val_loss += loss.item()

                    all_preds.append(outputs.cpu().numpy())
                    all_targets.append(targets.cpu().numpy())

            val_loss /= len(val_loader)
            scheduler.step()

            # Calculate R²
            all_preds = np.vstack(all_preds)
            all_targets = np.vstack(all_targets)
            total_pred = all_preds.sum(axis=1)
            total_target = all_targets.sum(axis=1)

            ss_res = ((total_pred - total_target) ** 2).sum()
            ss_tot = ((total_target - total_target.mean()) ** 2).sum()
            r2 = 1 - ss_res / (ss_tot + 1e-8)

            print(f"Epoch {epoch+1}: Train Loss={train_loss:.4f}, Val Loss={val_loss:.4f}, R²={r2:.4f}")

            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_r2 = r2
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
                print(f"  New best! R²={r2:.4f}")
            else:
                patience_counter += 1
                if patience_counter >= PATIENCE:
                    print(f"  Early stopping at epoch {epoch+1}")
                    break

        # Save best model for this fold
        save_path = DATA_DIR / f"pretrained_veg_fold{fold}.pth"
        torch.save(best_model_state, save_path)
        print(f"Saved to {save_path}")

        fold_results.append({'fold': fold, 'best_r2': best_r2, 'best_loss': best_val_loss})

        # Clear memory
        del model
        torch.cuda.empty_cache()

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    mean_r2 = np.mean([r['best_r2'] for r in fold_results])
    print(f"Mean CV R²: {mean_r2:.4f}")
    for r in fold_results:
        print(f"  Fold {r['fold']}: R²={r['best_r2']:.4f}")

    vol.commit()
    return fold_results


if __name__ == "__main__":
    with app.run():
        results = train.remote()
        print(f"\nResults: {results}")
