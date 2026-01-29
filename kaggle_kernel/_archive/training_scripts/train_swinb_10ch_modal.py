"""
Swin-B with 10-channel enhanced VegIndex
Test if adding more vegetation indices helps with the original backbone.
"""
import modal
import os

app = modal.App("train-swinb-10ch-biomass")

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
    timeout=7200,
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
    IMAGE_SIZE = 384
    BATCH_SIZE = 8
    NUM_EPOCHS = 200
    LR = 1e-4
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

        # ExG (Excess Green)
        exg = 2 * G - R - B
        exg_norm = (exg + 2) / 4

        # VARI
        vari = (G - R) / (G + R - B + eps)
        vari_norm = np.clip((vari + 1) / 2, 0, 1)

        # GLI
        gli = (2 * G - R - B) / (2 * G + R + B + eps)
        gli_norm = np.clip((gli + 1) / 2, 0, 1)

        # RGBVI
        g_sq = G * G
        rb = R * B
        rgbvi = (g_sq - rb) / (g_sq + rb + eps)
        rgbvi_norm = np.clip((rgbvi + 1) / 2, 0, 1)

        # NGRDI
        ngrdi = (G - R) / (G + R + eps)
        ngrdi_norm = np.clip((ngrdi + 1) / 2, 0, 1)

        # TGI
        tgi = G - 0.39 * R - 0.61 * B
        tgi_norm = np.clip((tgi + 0.5) / 1.0, 0, 1)

        # ExGR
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
            img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

            if self.transform:
                transformed = self.transform(image=img)
                img = transformed["image"]

            features = compute_enhanced_vegindex(img)
            features = (features - MEAN) / STD
            tensor = torch.tensor(features).permute(2, 0, 1).float()

            targets = self.image_to_targets[img_path]
            green = targets.get("Dry_Green_g", 0)
            dead = targets.get("Dry_Dead_g", 0)
            clover = targets.get("Dry_Clover_g", 0)

            target_tensor = torch.tensor([green, dead, clover], dtype=torch.float32)

            return tensor, target_tensor

    # Swin-B model with 10-channel input
    class SwinB10ChRegressor(nn.Module):
        def __init__(self, num_outputs=3, in_channels=10):
            super().__init__()

            self.backbone = timm.create_model(
                "swin_base_patch4_window12_384",
                pretrained=True,
                num_classes=0,
                in_chans=3
            )

            old_proj = self.backbone.patch_embed.proj
            new_proj = nn.Conv2d(
                in_channels=in_channels,
                out_channels=old_proj.out_channels,
                kernel_size=old_proj.kernel_size,
                stride=old_proj.stride,
                padding=old_proj.padding,
            )

            with torch.no_grad():
                new_proj.weight[:, :3, :, :] = old_proj.weight
                for i in range(3, in_channels):
                    new_proj.weight[:, i:i+1, :, :] = old_proj.weight[:, 1:2, :, :] * 0.5
                new_proj.bias[:] = old_proj.bias

            self.backbone.patch_embed.proj = new_proj

            feat_dim = self.backbone.num_features

            self.head = nn.Sequential(
                nn.Linear(feat_dim, 512),
                nn.LayerNorm(512),
                nn.GELU(),
                nn.Dropout(0.3),
                nn.Linear(512, 128),
                nn.LayerNorm(128),
                nn.GELU(),
                nn.Dropout(0.3),
                nn.Linear(128, num_outputs),
            )

        def forward(self, x):
            features = self.backbone(x)
            output = self.head(features)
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

    train_transform = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=15, p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=20, p=0.3),
    ])

    # Load data
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    print(f"Total train samples: {len(train_df)}")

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

    model = SwinB10ChRegressor(in_channels=NUM_CHANNELS)
    model = model.to(DEVICE)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total params: {total_params:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)

    best_val_loss = float("inf")
    best_epoch = 0

    for epoch in range(NUM_EPOCHS):
        model.train()
        train_loss = 0
        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs = inputs.to(DEVICE)
            targets = targets.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = weighted_loss(outputs, targets)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs = inputs.to(DEVICE)
                targets = targets.to(DEVICE)
                outputs = model(inputs)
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
            }, "/data/swinb_10ch_best.pth")

        if epoch % 10 == 0 or epoch == NUM_EPOCHS - 1:
            print(f"Epoch {epoch}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, best={best_val_loss:.4f} (epoch {best_epoch})")

    print(f"\nTraining complete. Best loss: {best_val_loss:.4f} at epoch {best_epoch}")

    return {"best_loss": best_val_loss, "best_epoch": best_epoch}


@app.local_entrypoint()
def main():
    result = train.remote()
    print(f"Training result: {result}")
