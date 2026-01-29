"""
Enhanced Swin-L with comprehensive vegetation indices + multi-scale processing.

Vegetation indices (all RGB-derived):
- ExG (Excess Green) = 2G - R - B
- VARI = (G - R) / (G + R - B)
- GLI (Green Leaf Index) = (2G - R - B) / (2G + R + B)
- RGBVI = (G² - R*B) / (G² + R*B)
- NGRDI = (G - R) / (G + R)
- TGI (Triangular Greenness Index) = G - 0.39*R - 0.61*B
- ExGR (Excess Green minus Red) = ExG - 1.4*R

Total: RGB (3) + 7 indices = 10 channels

Multi-scale: Feature fusion from 384 and 256 resolution branches
"""
import modal
import os

app = modal.App("train-enhanced-biomass")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1-mesa-glx", "libglib2.0-0")
    .pip_install(
        "torch",
        "torchvision",
        "timm",
        "pandas",
        "numpy",
        "opencv-python-headless",
        "pillow",
        "albumentations",
        "tqdm",
    )
)

volume = modal.Volume.from_name("biomass-data", create_if_missing=True)


@app.function(
    image=image,
    gpu="A100",
    timeout=10800,  # 3 hours for larger model
    volumes={"/data": volume},
)
def train():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    import timm
    import pandas as pd
    import numpy as np
    import cv2
    from pathlib import Path
    import albumentations as A
    from tqdm import tqdm

    DATA_DIR = Path("/data")
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {DEVICE}")

    # Hyperparameters
    IMAGE_SIZE_MAIN = 384
    IMAGE_SIZE_AUX = 224  # Secondary scale (matches Swin-S pretrained)
    BATCH_SIZE = 4  # Smaller batch for Swin-L + multi-scale
    NUM_EPOCHS = 200
    LR = 5e-5  # Lower LR for larger model
    WEIGHT_DECAY = 1e-4
    NUM_CHANNELS = 10  # RGB (3) + 7 vegetation indices

    def compute_enhanced_vegindex(img):
        """
        Compute comprehensive vegetation indices from RGB.
        Input: img (H, W, 3) uint8 RGB
        Output: (H, W, 10) float32
        """
        img_float = img.astype(np.float32) / 255.0
        R = img_float[:, :, 0]
        G = img_float[:, :, 1]
        B = img_float[:, :, 2]
        eps = 1e-6

        # ExG (Excess Green): highlights green vegetation
        exg = 2 * G - R - B
        exg_norm = (exg + 2) / 4  # Normalize from [-2, 2] to [0, 1]

        # VARI (Visible Atmospherically Resistant Index)
        vari = (G - R) / (G + R - B + eps)
        vari_norm = np.clip((vari + 1) / 2, 0, 1)

        # GLI (Green Leaf Index)
        gli = (2 * G - R - B) / (2 * G + R + B + eps)
        gli_norm = np.clip((gli + 1) / 2, 0, 1)

        # RGBVI (Red Green Blue Vegetation Index)
        g_sq = G * G
        rb = R * B
        rgbvi = (g_sq - rb) / (g_sq + rb + eps)
        rgbvi_norm = np.clip((rgbvi + 1) / 2, 0, 1)

        # NGRDI (Normalized Green-Red Difference Index)
        ngrdi = (G - R) / (G + R + eps)
        ngrdi_norm = np.clip((ngrdi + 1) / 2, 0, 1)

        # TGI (Triangular Greenness Index)
        tgi = G - 0.39 * R - 0.61 * B
        tgi_norm = np.clip((tgi + 0.5) / 1.0, 0, 1)

        # ExGR (Excess Green minus Excess Red)
        exgr = exg - 1.4 * (R - G)
        exgr_norm = np.clip((exgr + 2) / 4, 0, 1)

        result = np.stack([
            R, G, B,
            exg_norm,
            vari_norm,
            gli_norm,
            rgbvi_norm,
            ngrdi_norm,
            tgi_norm,
            exgr_norm,
        ], axis=-1)

        return result.astype(np.float32)

    # Normalization stats
    MEAN = np.array([0.485, 0.456, 0.406, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
    STD = np.array([0.229, 0.224, 0.225, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25])

    class BiomassDataset(Dataset):
        def __init__(self, df, data_dir, transform=None, is_train=True):
            self.df = df.copy()
            self.data_dir = Path(data_dir)
            self.transform = transform
            self.is_train = is_train

            self.unique_images = df["image_path"].unique()
            self.image_to_targets = {}

            for img_path in self.unique_images:
                img_df = df[df["image_path"] == img_path]
                targets = {}
                for _, row in img_df.iterrows():
                    targets[row["target_name"]] = row["target"]
                self.image_to_targets[img_path] = targets

        def __len__(self):
            return len(self.unique_images)

        def __getitem__(self, idx):
            img_path = self.unique_images[idx]
            full_path = self.data_dir / img_path

            img = cv2.imread(str(full_path))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            if self.transform:
                transformed = self.transform(image=img)
                img = transformed["image"]

            # Process at two scales
            img_main = cv2.resize(img, (IMAGE_SIZE_MAIN, IMAGE_SIZE_MAIN))
            img_aux = cv2.resize(img, (IMAGE_SIZE_AUX, IMAGE_SIZE_AUX))

            # Compute vegetation indices for both scales
            feat_main = compute_enhanced_vegindex(img_main)
            feat_aux = compute_enhanced_vegindex(img_aux)

            # Normalize
            feat_main = (feat_main - MEAN) / STD
            feat_aux = (feat_aux - MEAN) / STD

            # Convert to tensors (C, H, W)
            tensor_main = torch.tensor(feat_main).permute(2, 0, 1).float()
            tensor_aux = torch.tensor(feat_aux).permute(2, 0, 1).float()

            targets = self.image_to_targets[img_path]
            green = targets.get("Dry_Green_g", 0)
            dead = targets.get("Dry_Dead_g", 0)
            clover = targets.get("Dry_Clover_g", 0)

            target_tensor = torch.tensor([green, dead, clover], dtype=torch.float32)

            return tensor_main, tensor_aux, target_tensor

    # Multi-scale Swin-L model
    class MultiScaleSwinL(nn.Module):
        def __init__(self, num_outputs=3, in_channels=10):
            super().__init__()

            # Main branch: Swin-L at 384
            self.backbone_main = timm.create_model(
                "swin_large_patch4_window12_384",
                pretrained=True,
                num_classes=0,
                in_chans=3
            )

            # Modify first conv for 10 channels
            old_proj = self.backbone_main.patch_embed.proj
            new_proj = nn.Conv2d(
                in_channels=in_channels,
                out_channels=old_proj.out_channels,
                kernel_size=old_proj.kernel_size,
                stride=old_proj.stride,
                padding=old_proj.padding,
            )
            with torch.no_grad():
                # Copy RGB weights
                new_proj.weight[:, :3, :, :] = old_proj.weight
                # Initialize vegetation index channels from green channel (most relevant)
                for i in range(3, in_channels):
                    new_proj.weight[:, i:i+1, :, :] = old_proj.weight[:, 1:2, :, :] * 0.5
                new_proj.bias[:] = old_proj.bias
            self.backbone_main.patch_embed.proj = new_proj

            # Auxiliary branch: Swin-S at 256 (lighter weight for efficiency)
            self.backbone_aux = timm.create_model(
                "swin_small_patch4_window7_224",  # Works with 256 input
                pretrained=True,
                num_classes=0,
                in_chans=3
            )

            # Modify aux branch for 10 channels
            old_proj_aux = self.backbone_aux.patch_embed.proj
            new_proj_aux = nn.Conv2d(
                in_channels=in_channels,
                out_channels=old_proj_aux.out_channels,
                kernel_size=old_proj_aux.kernel_size,
                stride=old_proj_aux.stride,
                padding=old_proj_aux.padding,
            )
            with torch.no_grad():
                new_proj_aux.weight[:, :3, :, :] = old_proj_aux.weight
                for i in range(3, in_channels):
                    new_proj_aux.weight[:, i:i+1, :, :] = old_proj_aux.weight[:, 1:2, :, :] * 0.5
                new_proj_aux.bias[:] = old_proj_aux.bias
            self.backbone_aux.patch_embed.proj = new_proj_aux

            # Feature dimensions
            feat_dim_main = self.backbone_main.num_features  # 1536 for Swin-L
            feat_dim_aux = self.backbone_aux.num_features    # 768 for Swin-S

            # Fusion and head
            self.fusion = nn.Sequential(
                nn.Linear(feat_dim_main + feat_dim_aux, 1024),
                nn.LayerNorm(1024),
                nn.GELU(),
                nn.Dropout(0.3),
            )

            self.head = nn.Sequential(
                nn.Linear(1024, 256),
                nn.LayerNorm(256),
                nn.GELU(),
                nn.Dropout(0.3),
                nn.Linear(256, num_outputs),
            )

        def forward(self, x_main, x_aux):
            # Extract features from both scales
            feat_main = self.backbone_main(x_main)  # (B, 1536)
            feat_aux = self.backbone_aux(x_aux)     # (B, 768)

            # Concatenate and fuse
            feat_combined = torch.cat([feat_main, feat_aux], dim=1)  # (B, 2304)
            feat_fused = self.fusion(feat_combined)  # (B, 1024)

            # Predict
            output = self.head(feat_fused)
            return F.softplus(output)

    # Competition weights
    TARGET_WEIGHTS = {
        "Dry_Green_g": 0.10,
        "Dry_Dead_g": 0.10,
        "Dry_Clover_g": 0.10,
        "GDM_g": 0.20,
        "Dry_Total_g": 0.50,
    }

    def weighted_loss(pred, target):
        green_pred, dead_pred, clover_pred = pred[:, 0], pred[:, 1], pred[:, 2]
        green_true, dead_true, clover_true = target[:, 0], target[:, 1], target[:, 2]

        gdm_pred = green_pred + clover_pred
        total_pred = green_pred + dead_pred + clover_pred
        gdm_true = green_true + clover_true
        total_true = green_true + dead_true + clover_true

        log_pred = {
            "Dry_Green_g": torch.log1p(green_pred),
            "Dry_Dead_g": torch.log1p(dead_pred),
            "Dry_Clover_g": torch.log1p(clover_pred),
            "GDM_g": torch.log1p(gdm_pred),
            "Dry_Total_g": torch.log1p(total_pred),
        }
        log_true = {
            "Dry_Green_g": torch.log1p(green_true),
            "Dry_Dead_g": torch.log1p(dead_true),
            "Dry_Clover_g": torch.log1p(clover_true),
            "GDM_g": torch.log1p(gdm_true),
            "Dry_Total_g": torch.log1p(total_true),
        }

        total_loss = 0
        for name, weight in TARGET_WEIGHTS.items():
            mse = F.mse_loss(log_pred[name], log_true[name])
            total_loss += weight * mse

        return total_loss

    # Strong augmentation
    train_transform = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.15, rotate_limit=20, p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=25, val_shift_limit=25, p=0.4),
        A.OneOf([
            A.GaussianBlur(blur_limit=(3, 5), p=1.0),
            A.MedianBlur(blur_limit=5, p=1.0),
        ], p=0.2),
        A.CoarseDropout(max_holes=8, max_height=32, max_width=32, p=0.2),
    ])

    # Load data
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    print(f"Total train samples: {len(train_df)}")

    # Split
    unique_images = train_df["image_path"].unique()
    np.random.seed(42)
    np.random.shuffle(unique_images)
    split_idx = int(len(unique_images) * 0.9)
    train_images = unique_images[:split_idx]
    val_images = unique_images[split_idx:]

    train_data = train_df[train_df["image_path"].isin(train_images)]
    val_data = train_df[train_df["image_path"].isin(val_images)]
    print(f"Train images: {len(train_images)}, Val images: {len(val_images)}")

    train_dataset = BiomassDataset(train_data, DATA_DIR, transform=train_transform, is_train=True)
    val_dataset = BiomassDataset(val_data, DATA_DIR, transform=None, is_train=False)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    # Model
    model = MultiScaleSwinL(in_channels=NUM_CHANNELS)
    model = model.to(DEVICE)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params: {total_params:,}, Trainable: {trainable_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=50, T_mult=2)

    best_val_loss = float("inf")
    best_epoch = 0

    for epoch in range(NUM_EPOCHS):
        model.train()
        train_loss = 0
        for batch_idx, (inputs_main, inputs_aux, targets) in enumerate(train_loader):
            inputs_main = inputs_main.to(DEVICE)
            inputs_aux = inputs_aux.to(DEVICE)
            targets = targets.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(inputs_main, inputs_aux)
            loss = weighted_loss(outputs, targets)
            loss.backward()

            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            train_loss += loss.item()

        train_loss /= len(train_loader)

        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for inputs_main, inputs_aux, targets in val_loader:
                inputs_main = inputs_main.to(DEVICE)
                inputs_aux = inputs_aux.to(DEVICE)
                targets = targets.to(DEVICE)
                outputs = model(inputs_main, inputs_aux)
                loss = weighted_loss(outputs, targets)
                val_loss += loss.item()

        val_loss /= len(val_loader)
        scheduler.step()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": val_loss,
            }, "/data/enhanced_best.pth")

        if epoch % 10 == 0 or epoch == NUM_EPOCHS - 1:
            print(f"Epoch {epoch}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, best={best_val_loss:.4f} (epoch {best_epoch})")

    print(f"\nTraining complete. Best loss: {best_val_loss:.4f} at epoch {best_epoch}")

    return {"best_loss": best_val_loss, "best_epoch": best_epoch}


@app.local_entrypoint()
def main():
    result = train.remote()
    print(f"Training result: {result}")
