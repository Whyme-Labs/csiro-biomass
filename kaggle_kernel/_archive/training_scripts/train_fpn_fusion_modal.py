"""
Multi-Scale FPN Fusion
Extract features at multiple scales and fuse them for better multi-scale understanding
"""
import modal

app = modal.App("train-fpn-fusion-biomass")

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
        "scikit-learn",
    )
)

volume = modal.Volume.from_name("biomass-data", create_if_missing=True)


@app.function(
    image=image,
    gpu="A100",
    timeout=14400,
    volumes={"/data": volume},
)
def train():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    from torch.cuda.amp import GradScaler, autocast
    import timm
    import pandas as pd
    import numpy as np
    import cv2
    from pathlib import Path
    import albumentations as A
    from tqdm import tqdm
    from sklearn.model_selection import train_test_split

    DATA_DIR = Path("/data")
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {DEVICE}")

    IMAGE_SIZE = 384
    BATCH_SIZE = 8
    NUM_EPOCHS = 200
    LR = 1e-3
    BACKBONE_LR_MULT = 0.01
    WEIGHT_DECAY = 0.01
    NUM_CHANNELS = 6
    VAL_SPLIT = 0.1

    def compute_vegetation_indices(img):
        img_float = img.astype(np.float32) / 255.0
        R, G, B = img_float[:, :, 0], img_float[:, :, 1], img_float[:, :, 2]
        eps = 1e-6
        exg = np.clip((2 * G - R - B + 1) / 2, 0, 1)
        vari = np.clip(((G - R) / (G + R - B + eps) + 1) / 2, 0, 1)
        gli = np.clip(((2 * G - R - B) / (2 * G + R + B + eps) + 1) / 2, 0, 1)
        return np.stack([R, G, B, exg, vari, gli], axis=-1)

    MEAN = np.array([0.485, 0.456, 0.406, 0.5, 0.5, 0.5])
    STD = np.array([0.229, 0.224, 0.225, 0.25, 0.25, 0.25])

    train_transform = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.OneOf([
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2),
            A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=20),
        ], p=0.3),
    ])

    class BiomassDataset(Dataset):
        def __init__(self, df, data_dir, transform=None):
            self.df = df.reset_index(drop=True)
            self.data_dir = Path(data_dir)
            self.transform = transform

        def __len__(self):
            return len(self.df)

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            img_path = self.data_dir / row["image_path"]
            img = cv2.imread(str(img_path))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

            if self.transform:
                augmented = self.transform(image=img)
                img = augmented["image"]

            img_6ch = compute_vegetation_indices(img)
            img_6ch = (img_6ch - MEAN) / STD
            img_6ch = np.transpose(img_6ch, (2, 0, 1)).astype(np.float32)

            targets = torch.tensor([
                row["Dry_Green_g"], row["Dry_Dead_g"], row["Dry_Clover_g"],
            ], dtype=torch.float32)

            return torch.tensor(img_6ch), targets

    class FPNFusionRegressor(nn.Module):
        """Multi-scale FPN fusion for capturing features at different scales"""
        def __init__(self, num_outputs=3, in_channels=6):
            super().__init__()

            # First create a normal model to get the stem for modification
            temp_model = timm.create_model(
                "convnext_base.fb_in22k_ft_in1k_384",
                pretrained=True,
                in_chans=3
            )

            # Create 6-channel input conv
            old_conv = temp_model.stem[0]
            new_conv = nn.Conv2d(
                in_channels=in_channels,
                out_channels=old_conv.out_channels,
                kernel_size=old_conv.kernel_size,
                stride=old_conv.stride,
                padding=old_conv.padding,
            )
            with torch.no_grad():
                new_conv.weight[:, :3, :, :] = old_conv.weight
                rgb_mean = old_conv.weight.mean(dim=1, keepdim=True)
                new_conv.weight[:, 3:, :, :] = rgb_mean.expand(-1, in_channels - 3, -1, -1)
                if old_conv.bias is not None:
                    new_conv.bias = old_conv.bias
            temp_model.stem[0] = new_conv

            # Now create features_only version with modified model
            self.backbone = timm.create_model(
                "convnext_base.fb_in22k_ft_in1k_384",
                pretrained=False,  # Don't load weights, we'll copy from temp_model
                features_only=True,
                out_indices=(1, 2, 3),  # Get features from stages 2, 3, 4
                in_chans=in_channels  # Set correct input channels
            )

            # Copy weights from modified temp_model
            self.backbone.load_state_dict(temp_model.state_dict(), strict=False)
            del temp_model

            # Feature dimensions for ConvNeXt-Base: [256, 512, 1024] at stages 2, 3, 4
            self.fpn_dim = 256

            # Lateral connections (1x1 conv to reduce channels)
            self.lateral3 = nn.Conv2d(1024, self.fpn_dim, 1)
            self.lateral2 = nn.Conv2d(512, self.fpn_dim, 1)
            self.lateral1 = nn.Conv2d(256, self.fpn_dim, 1)

            # Smooth layers (3x3 conv after upsampling)
            self.smooth3 = nn.Conv2d(self.fpn_dim, self.fpn_dim, 3, padding=1)
            self.smooth2 = nn.Conv2d(self.fpn_dim, self.fpn_dim, 3, padding=1)
            self.smooth1 = nn.Conv2d(self.fpn_dim, self.fpn_dim, 3, padding=1)

            # Attention-based feature fusion
            self.attention = nn.Sequential(
                nn.Conv2d(self.fpn_dim * 3, self.fpn_dim, 1),
                nn.BatchNorm2d(self.fpn_dim),
                nn.ReLU(inplace=True),
                nn.Conv2d(self.fpn_dim, 3, 1),
                nn.Softmax(dim=1),
            )

            # Final pooling and head
            self.pool = nn.AdaptiveAvgPool2d(1)

            self.head = nn.Sequential(
                nn.Linear(self.fpn_dim, 256),
                nn.BatchNorm1d(256),
                nn.ReLU(inplace=True),
                nn.Dropout(0.3),
                nn.Linear(256, 64),
                nn.BatchNorm1d(64),
                nn.ReLU(inplace=True),
                nn.Dropout(0.3),
                nn.Linear(64, num_outputs),
            )

        def forward(self, x):
            # Get multi-scale features
            features = self.backbone(x)
            c1, c2, c3 = features  # stages 2, 3, 4

            # FPN top-down pathway
            p3 = self.lateral3(c3)
            p3 = self.smooth3(p3)

            p2 = self.lateral2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode='nearest')
            p2 = self.smooth2(p2)

            p1 = self.lateral1(c1) + F.interpolate(p2, size=c1.shape[-2:], mode='nearest')
            p1 = self.smooth1(p1)

            # Upsample all to same size
            size = p1.shape[-2:]
            p2_up = F.interpolate(p2, size=size, mode='nearest')
            p3_up = F.interpolate(p3, size=size, mode='nearest')

            # Attention-based fusion
            concat = torch.cat([p1, p2_up, p3_up], dim=1)
            attn = self.attention(concat)  # [B, 3, H, W]

            # Weighted sum
            fused = (attn[:, 0:1] * p1 + attn[:, 1:2] * p2_up + attn[:, 2:3] * p3_up)

            # Pool and predict
            pooled = self.pool(fused).flatten(1)
            output = self.head(pooled)

            return F.softplus(output)

        def get_trainable_params(self, lr, backbone_lr_mult):
            backbone_params, head_params = [], []
            for name, param in self.named_parameters():
                if not param.requires_grad:
                    continue
                if "backbone" in name:
                    backbone_params.append(param)
                else:
                    head_params.append(param)
            return [
                {"params": backbone_params, "lr": lr * backbone_lr_mult},
                {"params": head_params, "lr": lr},
            ]

    TARGET_WEIGHTS = {
        "Dry_Green_g": 0.1, "Dry_Dead_g": 0.1, "Dry_Clover_g": 0.1,
        "GDM_g": 0.2, "Dry_Total_g": 0.5,
    }
    TARGET_NAMES = ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g", "GDM_g", "Dry_Total_g"]
    weights_tensor = None

    def competition_loss(pred_primitives, target_primitives):
        nonlocal weights_tensor
        if weights_tensor is None:
            weights_tensor = torch.tensor([TARGET_WEIGHTS[name] for name in TARGET_NAMES]).to(pred_primitives.device)

        pred_green, pred_dead, pred_clover = pred_primitives[:, 0], pred_primitives[:, 1], pred_primitives[:, 2]
        true_green, true_dead, true_clover = target_primitives[:, 0], target_primitives[:, 1], target_primitives[:, 2]

        pred_gdm = pred_green + pred_clover
        pred_total = pred_green + pred_dead + pred_clover
        true_gdm = true_green + true_clover
        true_total = true_green + true_dead + true_clover

        pred_all = torch.stack([pred_green, pred_dead, pred_clover, pred_gdm, pred_total], dim=1)
        true_all = torch.stack([true_green, true_dead, true_clover, true_gdm, true_total], dim=1)

        per_target_loss = F.mse_loss(torch.log1p(pred_all), torch.log1p(true_all), reduction="none").mean(dim=0)
        return (per_target_loss * weights_tensor).sum()

    # Load and split data
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    image_data = []
    for img_path in train_df["image_path"].unique():
        img_rows = train_df[train_df["image_path"] == img_path]
        row_data = {"image_path": img_path}
        for _, row in img_rows.iterrows():
            row_data[row["target_name"]] = row["target"]
        if all(t in row_data for t in ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g"]):
            image_data.append(row_data)

    image_df = pd.DataFrame(image_data)
    train_df_split, val_df_split = train_test_split(image_df, test_size=VAL_SPLIT, random_state=42)
    print(f"Train: {len(train_df_split)}, Val: {len(val_df_split)}")

    train_dataset = BiomassDataset(train_df_split, DATA_DIR, transform=train_transform)
    val_dataset = BiomassDataset(val_df_split, DATA_DIR, transform=None)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

    model = FPNFusionRegressor(in_channels=NUM_CHANNELS).to(DEVICE)
    print(f"Total params: {sum(p.numel() for p in model.parameters()):,}")

    param_groups = model.get_trainable_params(LR, BACKBONE_LR_MULT)
    optimizer = torch.optim.AdamW(param_groups, weight_decay=WEIGHT_DECAY)

    total_steps = len(train_loader) * NUM_EPOCHS
    warmup_steps = len(train_loader) * 5

    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        return 0.5 * (1 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = GradScaler()

    best_val_loss = float("inf")
    best_state = None

    print(f"\nStarting FPN Fusion training for {NUM_EPOCHS} epochs...")

    for epoch in range(NUM_EPOCHS):
        model.train()
        train_loss = 0
        for imgs, targets in tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}"):
            imgs, targets = imgs.to(DEVICE), targets.to(DEVICE)
            optimizer.zero_grad()
            with autocast():
                preds = model(imgs)
                loss = competition_loss(preds, targets)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for imgs, targets in val_loader:
                imgs, targets = imgs.to(DEVICE), targets.to(DEVICE)
                preds = model(imgs)
                loss = competition_loss(preds, targets)
                val_loss += loss.item()

        avg_val_loss = val_loss / len(val_loader)

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}: train={avg_train_loss:.4f}, val={avg_val_loss:.4f}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_state = {
                "model_state_dict": model.state_dict(),
                "val_loss": best_val_loss,
                "train_loss": avg_train_loss,
                "epoch": epoch + 1,
            }
            print(f"  ** New best val_loss: {best_val_loss:.4f} **")

    if best_state:
        torch.save(best_state, DATA_DIR / "fpn_fusion_best.pth")

    return {"best_val_loss": best_val_loss, "best_epoch": best_state["epoch"] if best_state else 0}


@app.local_entrypoint()
def main():
    result = train.remote()
    print(f"\n=== FPN Fusion Training Complete ===")
    print(f"Best Val Loss: {result['best_val_loss']:.4f}")
    print(f"Best Epoch: {result['best_epoch']}")
