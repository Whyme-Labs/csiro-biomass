"""
Swin-B with proper 8x8 block DCT (CVPR 2020 "Learning in the Frequency Domain")
Key differences from my previous wrong approach:
- 8x8 block DCT instead of global DCT
- YCbCr color space instead of RGB
- 192 channels (3 colors × 64 DCT positions) with spatial reduction H/8 × W/8
- Channel selection to reduce to most important frequency components
"""
import modal
import os

app = modal.App("train-dct-block-biomass")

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
        "scipy",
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
    from scipy.fftpack import dctn
    from tqdm import tqdm

    DATA_DIR = Path("/data")
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {DEVICE}")

    # Hyperparameters
    IMAGE_SIZE = 384  # Will become 48x48 after 8x8 block DCT
    BATCH_SIZE = 8  # Smaller batch due to 192 channels
    NUM_EPOCHS = 200
    LR = 1e-4
    WEIGHT_DECAY = 1e-4

    # Channel selection: use top-K most important DCT coefficients
    # From the paper, ~24-64 channels work well
    # We'll use 48 channels: top 16 per color channel (Y, Cb, Cr)
    NUM_DCT_CHANNELS = 48

    # Pre-define which DCT coefficients to keep (zigzag order, low frequency first)
    # For each 8x8 block, coefficients are indexed 0-63
    # Zigzag order prioritizes low frequency (top-left) coefficients
    ZIGZAG_ORDER = [
        0, 1, 8, 16, 9, 2, 3, 10,
        17, 24, 32, 25, 18, 11, 4, 5,
        12, 19, 26, 33, 40, 48, 41, 34,
        27, 20, 13, 6, 7, 14, 21, 28,
        35, 42, 49, 56, 57, 50, 43, 36,
        29, 22, 15, 23, 30, 37, 44, 51,
        58, 59, 52, 45, 38, 31, 39, 46,
        53, 60, 61, 54, 47, 55, 62, 63
    ]
    # Keep first 16 coefficients per channel in zigzag order
    KEEP_COEFFS = ZIGZAG_ORDER[:16]

    def rgb_to_ycbcr(img):
        """Convert RGB to YCbCr color space (JPEG standard)."""
        R, G, B = img[:, :, 0], img[:, :, 1], img[:, :, 2]
        Y = 0.299 * R + 0.587 * G + 0.114 * B
        Cb = 128 + (-0.168736 * R - 0.331264 * G + 0.5 * B)
        Cr = 128 + (0.5 * R - 0.418688 * G - 0.081312 * B)
        return np.stack([Y, Cb, Cr], axis=-1)

    def compute_block_dct(img, block_size=8):
        """
        Compute 8x8 block DCT in YCbCr space.
        Input: img (H, W, 3) uint8 RGB image, H and W must be divisible by 8
        Output: (H//8, W//8, 48) float32 array with selected DCT coefficients
        """
        h, w = img.shape[:2]
        # Ensure divisible by block_size
        h_blocks = h // block_size
        w_blocks = w // block_size
        h_crop = h_blocks * block_size
        w_crop = w_blocks * block_size
        img = img[:h_crop, :w_crop]

        # Convert to YCbCr
        img_float = img.astype(np.float32)
        ycbcr = rgb_to_ycbcr(img_float)

        # Center values around 0 (JPEG style: subtract 128 for 8-bit, we use 0-255 range)
        ycbcr[:, :, 0] -= 128  # Y
        ycbcr[:, :, 1] -= 128  # Cb
        ycbcr[:, :, 2] -= 128  # Cr

        # Reshape into blocks: (h_blocks, 8, w_blocks, 8, 3)
        blocks = ycbcr.reshape(h_blocks, block_size, w_blocks, block_size, 3)
        # Transpose to (h_blocks, w_blocks, 8, 8, 3)
        blocks = blocks.transpose(0, 2, 1, 3, 4)

        # Compute DCT for each 8x8 block in each channel
        # Result shape: (h_blocks, w_blocks, 64, 3) - 64 DCT coefficients per block per channel
        dct_coeffs = np.zeros((h_blocks, w_blocks, 64, 3), dtype=np.float32)

        for c in range(3):
            for i in range(h_blocks):
                for j in range(w_blocks):
                    block = blocks[i, j, :, :, c]
                    # 2D DCT
                    dct_block = dctn(block, type=2, norm='ortho')
                    dct_coeffs[i, j, :, c] = dct_block.flatten()

        # Select only the important coefficients (zigzag order)
        # Shape: (h_blocks, w_blocks, 16, 3)
        selected = dct_coeffs[:, :, KEEP_COEFFS, :]

        # Rearrange to (h_blocks, w_blocks, 48) - all channels concatenated
        # This gives us 16 Y + 16 Cb + 16 Cr = 48 channels
        selected = selected.reshape(h_blocks, w_blocks, -1)

        return selected.astype(np.float32)

    def compute_block_dct_fast(img, block_size=8):
        """
        Faster vectorized version of block DCT computation.
        """
        h, w = img.shape[:2]
        h_blocks = h // block_size
        w_blocks = w // block_size
        h_crop = h_blocks * block_size
        w_crop = w_blocks * block_size
        img = img[:h_crop, :w_crop]

        # Convert to YCbCr
        img_float = img.astype(np.float32)
        ycbcr = rgb_to_ycbcr(img_float)

        # Center around 0
        ycbcr -= 128

        # Reshape into blocks: (h_blocks, w_blocks, 8, 8, 3)
        blocks = ycbcr.reshape(h_blocks, block_size, w_blocks, block_size, 3)
        blocks = blocks.transpose(0, 2, 1, 3, 4)

        # DCT basis functions for 8x8 (precompute)
        # Using separable 1D DCT
        n = block_size
        dct_matrix = np.zeros((n, n), dtype=np.float32)
        for k in range(n):
            for i in range(n):
                if k == 0:
                    dct_matrix[k, i] = 1.0 / np.sqrt(n)
                else:
                    dct_matrix[k, i] = np.sqrt(2.0 / n) * np.cos(np.pi * k * (2 * i + 1) / (2 * n))

        # Apply DCT: DCT = D @ block @ D.T
        # For all blocks at once
        dct_coeffs = np.zeros((h_blocks, w_blocks, 64, 3), dtype=np.float32)

        for c in range(3):
            channel_blocks = blocks[:, :, :, :, c]  # (h_blocks, w_blocks, 8, 8)
            # Apply row-wise DCT
            temp = np.tensordot(channel_blocks, dct_matrix.T, axes=([3], [0]))
            # Apply column-wise DCT
            result = np.tensordot(dct_matrix, temp, axes=([1], [2]))
            # result shape: (8, h_blocks, w_blocks, 8) -> transpose to (h_blocks, w_blocks, 8, 8)
            result = result.transpose(1, 2, 0, 3)
            dct_coeffs[:, :, :, c] = result.reshape(h_blocks, w_blocks, 64)

        # Select important coefficients
        selected = dct_coeffs[:, :, KEEP_COEFFS, :]
        selected = selected.reshape(h_blocks, w_blocks, -1)

        return selected.astype(np.float32)

    # Normalization stats for 48 DCT channels (will be computed from data)
    # For now, use simple normalization
    DCT_MEAN = np.zeros(NUM_DCT_CHANNELS, dtype=np.float32)
    DCT_STD = np.ones(NUM_DCT_CHANNELS, dtype=np.float32) * 100.0  # DCT coeffs can be large

    class BiomassDataset(Dataset):
        def __init__(self, df, data_dir, transform=None, is_train=True):
            self.df = df.copy()
            self.data_dir = Path(data_dir)
            self.transform = transform
            self.is_train = is_train

            # Group by image for efficient processing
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

            # First resize to IMAGE_SIZE (must be divisible by 8)
            img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

            if self.transform:
                transformed = self.transform(image=img)
                img = transformed["image"]

            # Compute block DCT features
            dct_features = compute_block_dct_fast(img)  # (48, 48, 48)

            # Normalize
            dct_features = (dct_features - DCT_MEAN) / (DCT_STD + 1e-6)

            # Convert to tensor: (C, H, W)
            dct_tensor = torch.tensor(dct_features).permute(2, 0, 1).float()

            targets = self.image_to_targets[img_path]
            green = targets.get("Dry_Green_g", 0)
            dead = targets.get("Dry_Dead_g", 0)
            clover = targets.get("Dry_Clover_g", 0)

            target_tensor = torch.tensor([green, dead, clover], dtype=torch.float32)

            return dct_tensor, target_tensor

    # Model: Modified for DCT input (48x48 spatial, 48 channels)
    class DCTBlockRegressor(nn.Module):
        def __init__(self, num_outputs=3, in_channels=48):
            super().__init__()

            # Use a ResNet backbone since spatial resolution is smaller (48x48)
            # Swin-B expects larger input, ResNet is more flexible
            self.backbone = timm.create_model(
                "resnet50",
                pretrained=True,
                num_classes=0,
                in_chans=in_channels,  # 48 DCT channels
            )

            feat_dim = self.backbone.num_features  # 2048 for ResNet50

            self.head = nn.Sequential(
                nn.Linear(feat_dim, 512),
                nn.BatchNorm1d(512),
                nn.ReLU(inplace=True),
                nn.Dropout(0.3),
                nn.Linear(512, 128),
                nn.BatchNorm1d(128),
                nn.ReLU(inplace=True),
                nn.Dropout(0.3),
                nn.Linear(128, num_outputs),
            )

        def forward(self, x):
            features = self.backbone(x)
            output = self.head(features)
            return F.softplus(output)

    # Alternative: Use ConvNeXt which handles various input sizes well
    class DCTBlockRegressorV2(nn.Module):
        def __init__(self, num_outputs=3, in_channels=48):
            super().__init__()

            # ConvNeXt-Small works well with smaller inputs
            self.backbone = timm.create_model(
                "convnext_small",
                pretrained=True,
                num_classes=0,
                in_chans=in_channels,
            )

            feat_dim = self.backbone.num_features

            # Use LayerNorm instead of BatchNorm1d to avoid issues with batch_size=1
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

    # Data augmentation (applied before DCT)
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

    # First pass: compute DCT statistics for normalization
    print("Computing DCT statistics...")
    sample_dcts = []
    sample_images = train_images[:min(100, len(train_images))]
    for img_path in tqdm(sample_images, desc="Computing stats"):
        full_path = DATA_DIR / img_path
        img = cv2.imread(str(full_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
        dct_feat = compute_block_dct_fast(img)
        sample_dcts.append(dct_feat.reshape(-1, NUM_DCT_CHANNELS))

    all_dcts = np.concatenate(sample_dcts, axis=0)
    DCT_MEAN = all_dcts.mean(axis=0).astype(np.float32)
    DCT_STD = all_dcts.std(axis=0).astype(np.float32)
    DCT_STD = np.maximum(DCT_STD, 1.0)  # Avoid division by zero
    print(f"DCT mean range: [{DCT_MEAN.min():.2f}, {DCT_MEAN.max():.2f}]")
    print(f"DCT std range: [{DCT_STD.min():.2f}, {DCT_STD.max():.2f}]")

    # Update global stats
    # Create datasets with updated stats
    class BiomassDatasetWithStats(Dataset):
        def __init__(self, df, data_dir, transform=None, is_train=True, dct_mean=None, dct_std=None):
            self.df = df.copy()
            self.data_dir = Path(data_dir)
            self.transform = transform
            self.is_train = is_train
            self.dct_mean = dct_mean if dct_mean is not None else np.zeros(NUM_DCT_CHANNELS)
            self.dct_std = dct_std if dct_std is not None else np.ones(NUM_DCT_CHANNELS)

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

            dct_features = compute_block_dct_fast(img)
            dct_features = (dct_features - self.dct_mean) / (self.dct_std + 1e-6)
            dct_tensor = torch.tensor(dct_features).permute(2, 0, 1).float()

            targets = self.image_to_targets[img_path]
            green = targets.get("Dry_Green_g", 0)
            dead = targets.get("Dry_Dead_g", 0)
            clover = targets.get("Dry_Clover_g", 0)

            target_tensor = torch.tensor([green, dead, clover], dtype=torch.float32)

            return dct_tensor, target_tensor

    train_dataset = BiomassDatasetWithStats(
        train_data, DATA_DIR, transform=train_transform, is_train=True,
        dct_mean=DCT_MEAN, dct_std=DCT_STD
    )
    val_dataset = BiomassDatasetWithStats(
        val_data, DATA_DIR, transform=None, is_train=False,
        dct_mean=DCT_MEAN, dct_std=DCT_STD
    )

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    # Model
    model = DCTBlockRegressorV2(in_channels=NUM_DCT_CHANNELS)
    model = model.to(DEVICE)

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

        # Validation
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
                "dct_mean": DCT_MEAN,
                "dct_std": DCT_STD,
            }, "/data/dct_block_best.pth")

        if epoch % 10 == 0 or epoch == NUM_EPOCHS - 1:
            print(f"Epoch {epoch}: train_loss={train_loss:.4f}, val_loss={val_loss:.4f}, best={best_val_loss:.4f} (epoch {best_epoch})")

    print(f"\nTraining complete. Best loss: {best_val_loss:.4f} at epoch {best_epoch}")

    return {"best_loss": best_val_loss, "best_epoch": best_epoch}


@app.local_entrypoint()
def main():
    result = train.remote()
    print(f"Training result: {result}")
