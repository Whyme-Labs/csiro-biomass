"""
Simple Robust Model - Focus on Generalization
=============================================
Key changes from comprehensive model:
1. NO multi-task learning (simpler)
2. Huber loss (robust to outliers)
3. Strong regularization (dropout=0.5, weight_decay=0.05)
4. Early stopping based on validation
5. Shorter training (100 epochs max)
"""
import modal
app = modal.App("train-simple-robust-biomass")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "torchvision", "timm", "albumentations", "opencv-python-headless", "pandas", "numpy", "tqdm", "scikit-learn")
)
vol = modal.Volume.from_name("biomass-data", create_if_missing=True)

@app.function(image=image, gpu="A100", timeout=7200, volumes={"/data": vol})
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
    DEVICE = "cuda"
    IMAGE_SIZE = 384
    BATCH_SIZE = 16
    NUM_EPOCHS = 100
    LR = 5e-4  # Lower LR for stability
    WEIGHT_DECAY = 0.05  # Strong regularization
    PATIENCE = 15  # Early stopping

    # Simple 6-channel vegetation indices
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
        # Light augmentation only
        A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.3),
    ])

    class BiomassDataset(Dataset):
        def __init__(self, df, data_dir, transform=None, is_train=True):
            self.df = df.groupby("image_path").first().reset_index()
            self.data_dir = data_dir
            self.transform = transform
            self.is_train = is_train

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

    # Simple model with strong regularization
    class SimpleRobustModel(nn.Module):
        def __init__(self, backbone_name, in_channels=6):
            super().__init__()
            self.backbone = timm.create_model(backbone_name, pretrained=True, num_classes=0, in_chans=3)

            # Modify first conv for 6 channels
            if hasattr(self.backbone, 'stem') and hasattr(self.backbone.stem, '__getitem__'):
                old_conv = self.backbone.stem[0]
                new_conv = nn.Conv2d(in_channels, old_conv.out_channels, old_conv.kernel_size, old_conv.stride, old_conv.padding)
                with torch.no_grad():
                    new_conv.weight[:, :3] = old_conv.weight
                    new_conv.weight[:, 3:] = old_conv.weight.mean(dim=1, keepdim=True).expand(-1, 3, -1, -1)
                self.backbone.stem[0] = new_conv
            elif hasattr(self.backbone, 'patch_embed'):
                old_proj = self.backbone.patch_embed.proj
                new_proj = nn.Conv2d(in_channels, old_proj.out_channels, old_proj.kernel_size, old_proj.stride, old_proj.padding)
                with torch.no_grad():
                    new_proj.weight[:, :3] = old_proj.weight
                    new_proj.weight[:, 3:] = old_proj.weight.mean(dim=1, keepdim=True).expand(-1, 3, -1, -1)
                self.backbone.patch_embed.proj = new_proj
            elif hasattr(self.backbone, 'conv_stem'):
                old_conv = self.backbone.conv_stem
                new_conv = nn.Conv2d(in_channels, old_conv.out_channels, old_conv.kernel_size, old_conv.stride, old_conv.padding, bias=old_conv.bias is not None)
                with torch.no_grad():
                    new_conv.weight[:, :3] = old_conv.weight
                    new_conv.weight[:, 3:] = old_conv.weight.mean(dim=1, keepdim=True).expand(-1, 3, -1, -1)
                self.backbone.conv_stem = new_conv

            # Get feature dim
            with torch.no_grad():
                dummy = torch.zeros(1, in_channels, IMAGE_SIZE, IMAGE_SIZE)
                feat_dim = self.backbone(dummy).shape[1]

            # Simple head with strong dropout
            self.head = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(feat_dim, 256),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(256, 3)
            )

        def forward(self, x):
            feat = self.backbone(x)
            out = self.head(feat)
            return F.softplus(out)  # Ensure positive outputs

    # Huber loss (robust to outliers)
    def huber_loss(pred, target, delta=10.0):
        """Huber loss - less sensitive to outliers than MSE"""
        diff = torch.abs(pred - target)
        loss = torch.where(diff < delta, 0.5 * diff ** 2, delta * (diff - 0.5 * delta))
        return loss.mean()

    # Load data
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    print(f"Loaded {len(train_df)} training samples from {train_df['image_path'].nunique()} images")

    # 5-fold CV to get better validation signal
    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    unique_images = train_df["image_path"].unique()

    all_val_losses = []

    for fold, (train_idx, val_idx) in enumerate(kfold.split(unique_images)):
        print(f"\n{'='*50}")
        print(f"FOLD {fold+1}/5")
        print(f"{'='*50}")

        train_images = unique_images[train_idx]
        val_images = unique_images[val_idx]

        train_subset = train_df[train_df["image_path"].isin(train_images)]
        val_subset = train_df[train_df["image_path"].isin(val_images)]

        train_ds = BiomassDataset(train_subset, DATA_DIR, train_transform, is_train=True)
        val_ds = BiomassDataset(val_subset, DATA_DIR, None, is_train=False)

        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
        val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

        # Use ConvNeXt-Base (smaller than Large, less overfitting)
        model = SimpleRobustModel("convnext_base.fb_in22k_ft_in1k_384").to(DEVICE)

        optimizer = torch.optim.AdamW([
            {"params": model.backbone.parameters(), "lr": LR * 0.1},
            {"params": model.head.parameters(), "lr": LR},
        ], weight_decay=WEIGHT_DECAY)

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)
        scaler = torch.amp.GradScaler()

        best_val_loss = float('inf')
        patience_counter = 0

        for epoch in range(NUM_EPOCHS):
            # Training
            model.train()
            train_loss = 0
            for imgs, targets in train_loader:
                imgs, targets = imgs.to(DEVICE), targets.to(DEVICE)

                optimizer.zero_grad()
                with torch.amp.autocast(device_type='cuda'):
                    preds = model(imgs)
                    loss = huber_loss(preds, targets)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()

                train_loss += loss.item()

            train_loss /= len(train_loader)
            scheduler.step()

            # Validation
            model.eval()
            val_loss = 0
            with torch.no_grad():
                for imgs, targets in val_loader:
                    imgs, targets = imgs.to(DEVICE), targets.to(DEVICE)
                    with torch.amp.autocast(device_type='cuda'):
                        preds = model(imgs)
                        loss = huber_loss(preds, targets)
                    val_loss += loss.item()
            val_loss /= len(val_loader)

            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1}: train={train_loss:.4f}, val={val_loss:.4f}")

            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                if fold == 0:  # Only save from first fold
                    torch.save({
                        "model_state_dict": model.state_dict(),
                        "val_loss": best_val_loss,
                        "epoch": epoch,
                    }, DATA_DIR / "simple_robust_best.pth")
            else:
                patience_counter += 1
                if patience_counter >= PATIENCE:
                    print(f"Early stopping at epoch {epoch+1}")
                    break

        print(f"Fold {fold+1} best val_loss: {best_val_loss:.4f}")
        all_val_losses.append(best_val_loss)

    print(f"\n{'='*50}")
    print(f"5-FOLD CV RESULTS")
    print(f"{'='*50}")
    print(f"Val losses: {[f'{v:.4f}' for v in all_val_losses]}")
    print(f"Mean: {np.mean(all_val_losses):.4f} ± {np.std(all_val_losses):.4f}")

    # Final training on ALL data
    print(f"\n{'='*50}")
    print("FINAL TRAINING ON ALL DATA")
    print(f"{'='*50}")

    full_ds = BiomassDataset(train_df, DATA_DIR, train_transform, is_train=True)
    full_loader = DataLoader(full_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)

    model = SimpleRobustModel("convnext_base.fb_in22k_ft_in1k_384").to(DEVICE)
    optimizer = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": LR * 0.1},
        {"params": model.head.parameters(), "lr": LR},
    ], weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)
    scaler = torch.amp.GradScaler()

    # Use mean CV epochs as stopping point (avoid overfitting)
    target_epochs = 60  # Conservative

    for epoch in range(target_epochs):
        model.train()
        train_loss = 0
        pbar = tqdm(full_loader, desc=f"Epoch {epoch+1}/{target_epochs}")
        for imgs, targets in pbar:
            imgs, targets = imgs.to(DEVICE), targets.to(DEVICE)

            optimizer.zero_grad()
            with torch.amp.autocast(device_type='cuda'):
                preds = model(imgs)
                loss = huber_loss(preds, targets)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        train_loss /= len(full_loader)
        scheduler.step()

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}: train_loss={train_loss:.4f}")

    # Save final model
    torch.save({
        "model_state_dict": model.state_dict(),
        "train_loss": train_loss,
        "cv_val_losses": all_val_losses,
        "cv_mean": np.mean(all_val_losses),
    }, DATA_DIR / "simple_robust_final.pth")

    vol.commit()
    print(f"\nFinal model saved. CV mean: {np.mean(all_val_losses):.4f}")

if __name__ == "__main__":
    with app.run():
        train.remote()
