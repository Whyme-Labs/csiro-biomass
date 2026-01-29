"""
SAM-Style Detail Encoder
Combines main semantic encoder with a lightweight detail-focused encoder
Inspired by DeepSeek-VL's use of SAM encoder for low-level features
"""
import modal

app = modal.App("train-detail-encoder-biomass")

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
    BATCH_SIZE = 6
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

    class DetailEncoder(nn.Module):
        """Lightweight encoder for capturing fine-grained texture details"""
        def __init__(self, in_channels=6, out_channels=256):
            super().__init__()
            # Simple CNN for low-level features (edges, textures)
            self.conv1 = nn.Sequential(
                nn.Conv2d(in_channels, 64, 3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 64, 3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )
            self.conv2 = nn.Sequential(
                nn.Conv2d(64, 128, 3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.Conv2d(128, 128, 3, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )
            self.conv3 = nn.Sequential(
                nn.Conv2d(128, 256, 3, padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.Conv2d(256, out_channels, 3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            )
            self.pool = nn.AdaptiveAvgPool2d(1)

        def forward(self, x):
            x = self.conv1(x)
            x = self.conv2(x)
            x = self.conv3(x)
            x = self.pool(x)
            return x.flatten(1)

    class SemanticDetailRegressor(nn.Module):
        """Combines semantic encoder (ConvNeXt) with detail encoder"""
        def __init__(self, num_outputs=3, in_channels=6):
            super().__init__()

            # Semantic encoder (ConvNeXt for high-level features)
            self.semantic_encoder = timm.create_model(
                "convnext_base.fb_in22k_ft_in1k_384",
                pretrained=True,
                num_classes=0,
                in_chans=3
            )

            # Modify for 6 channels
            old_conv = self.semantic_encoder.stem[0]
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
            self.semantic_encoder.stem[0] = new_conv
            semantic_dim = self.semantic_encoder.num_features  # 1024

            # Detail encoder (lightweight CNN for textures)
            detail_dim = 256
            self.detail_encoder = DetailEncoder(in_channels=in_channels, out_channels=detail_dim)

            # Cross-attention to fuse semantic and detail features
            self.cross_attn = nn.MultiheadAttention(
                embed_dim=semantic_dim,
                num_heads=8,
                batch_first=True,
            )

            # Project detail features to semantic dimension for attention
            self.detail_proj = nn.Linear(detail_dim, semantic_dim)

            # Fusion layer
            self.fusion = nn.Sequential(
                nn.Linear(semantic_dim + detail_dim, 512),
                nn.LayerNorm(512),
                nn.GELU(),
                nn.Dropout(0.3),
            )

            self.head = nn.Sequential(
                nn.Linear(512, 128),
                nn.LayerNorm(128),
                nn.GELU(),
                nn.Dropout(0.3),
                nn.Linear(128, num_outputs),
            )

        def forward(self, x):
            # Semantic features (high-level)
            semantic_feat = self.semantic_encoder(x)  # [B, 1024]

            # Detail features (low-level textures)
            detail_feat = self.detail_encoder(x)  # [B, 256]

            # Cross-attention: semantic attends to detail
            semantic_q = semantic_feat.unsqueeze(1)  # [B, 1, 1024]
            detail_kv = self.detail_proj(detail_feat).unsqueeze(1)  # [B, 1, 1024]

            attn_out, _ = self.cross_attn(semantic_q, detail_kv, detail_kv)
            semantic_enhanced = (semantic_feat + attn_out.squeeze(1))  # Residual

            # Concatenate and fuse
            combined = torch.cat([semantic_enhanced, detail_feat], dim=1)
            fused = self.fusion(combined)
            output = self.head(fused)

            return F.softplus(output)

        def get_trainable_params(self, lr, backbone_lr_mult):
            semantic_params, other_params = [], []
            for name, param in self.named_parameters():
                if not param.requires_grad:
                    continue
                if "semantic_encoder" in name:
                    semantic_params.append(param)
                else:
                    other_params.append(param)
            return [
                {"params": semantic_params, "lr": lr * backbone_lr_mult},
                {"params": other_params, "lr": lr},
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

    model = SemanticDetailRegressor(in_channels=NUM_CHANNELS).to(DEVICE)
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

    print(f"\nStarting Semantic+Detail Encoder training for {NUM_EPOCHS} epochs...")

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
        torch.save(best_state, DATA_DIR / "detail_encoder_best.pth")

    return {"best_val_loss": best_val_loss, "best_epoch": best_state["epoch"] if best_state else 0}


@app.local_entrypoint()
def main():
    result = train.remote()
    print(f"\n=== Semantic+Detail Encoder Training Complete ===")
    print(f"Best Val Loss: {result['best_val_loss']:.4f}")
    print(f"Best Epoch: {result['best_epoch']}")
