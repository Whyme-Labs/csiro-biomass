"""
Dual Encoder: ConvNeXt-L + DINOv2
Inspired by DeepSeek-VL: Combine semantic features (DINOv2) with texture features (ConvNeXt)
"""
import modal

app = modal.App("train-dual-encoder-biomass")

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

    # Hyperparameters
    IMAGE_SIZE = 384
    BATCH_SIZE = 4  # Reduced due to dual encoder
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

    MEAN_6CH = np.array([0.485, 0.456, 0.406, 0.5, 0.5, 0.5])
    STD_6CH = np.array([0.229, 0.224, 0.225, 0.25, 0.25, 0.25])
    MEAN_3CH = np.array([0.485, 0.456, 0.406])
    STD_3CH = np.array([0.229, 0.224, 0.225])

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

            # 6-channel for ConvNeXt
            img_6ch = compute_vegetation_indices(img)
            img_6ch = (img_6ch - MEAN_6CH) / STD_6CH
            img_6ch = np.transpose(img_6ch, (2, 0, 1)).astype(np.float32)

            # 3-channel for DINOv2
            img_3ch = img.astype(np.float32) / 255.0
            img_3ch = (img_3ch - MEAN_3CH) / STD_3CH
            img_3ch = np.transpose(img_3ch, (2, 0, 1)).astype(np.float32)

            targets = torch.tensor([
                row["Dry_Green_g"], row["Dry_Dead_g"], row["Dry_Clover_g"],
            ], dtype=torch.float32)

            return torch.tensor(img_6ch), torch.tensor(img_3ch), targets

    class DualEncoderRegressor(nn.Module):
        """Dual encoder combining ConvNeXt (texture) + DINOv2 (semantic)"""
        def __init__(self, num_outputs=3, in_channels=6):
            super().__init__()

            # ConvNeXt encoder for texture/vegetation indices
            self.convnext = timm.create_model(
                "convnext_base.fb_in22k_ft_in1k_384",  # Use base for memory
                pretrained=True,
                num_classes=0,
                in_chans=3
            )

            # Modify ConvNeXt for 6 channels
            old_conv = self.convnext.stem[0]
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
            self.convnext.stem[0] = new_conv
            convnext_dim = self.convnext.num_features  # 1024 for base

            # DINOv2 encoder for semantic features
            self.dinov2 = timm.create_model(
                "vit_base_patch14_dinov2.lvd142m",
                pretrained=True,
                num_classes=0,
            )
            dinov2_dim = self.dinov2.num_features  # 768 for base

            # Fusion and head
            combined_dim = convnext_dim + dinov2_dim

            self.fusion = nn.Sequential(
                nn.Linear(combined_dim, 512),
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

        def forward(self, x_6ch, x_3ch):
            # ConvNeXt features (texture + vegetation indices)
            convnext_feat = self.convnext(x_6ch)

            # DINOv2 requires 518x518 input (14*37=518, native resolution)
            # Resize 3ch input to 518x518
            x_3ch_resized = F.interpolate(x_3ch, size=(518, 518), mode='bilinear', align_corners=False)
            dinov2_feat = self.dinov2(x_3ch_resized)

            # Concatenate and fuse
            combined = torch.cat([convnext_feat, dinov2_feat], dim=1)
            fused = self.fusion(combined)
            output = self.head(fused)

            return F.softplus(output)

        def get_trainable_params(self, lr, backbone_lr_mult):
            convnext_params, dinov2_params, head_params = [], [], []
            for name, param in self.named_parameters():
                if not param.requires_grad:
                    continue
                if "convnext" in name:
                    convnext_params.append(param)
                elif "dinov2" in name:
                    dinov2_params.append(param)
                else:
                    head_params.append(param)
            return [
                {"params": convnext_params, "lr": lr * backbone_lr_mult},
                {"params": dinov2_params, "lr": lr * backbone_lr_mult},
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

    model = DualEncoderRegressor(in_channels=NUM_CHANNELS).to(DEVICE)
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

    print(f"\nStarting Dual Encoder (ConvNeXt + DINOv2) training for {NUM_EPOCHS} epochs...")

    for epoch in range(NUM_EPOCHS):
        model.train()
        train_loss = 0
        for img_6ch, img_3ch, targets in tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}"):
            img_6ch, img_3ch, targets = img_6ch.to(DEVICE), img_3ch.to(DEVICE), targets.to(DEVICE)
            optimizer.zero_grad()
            with autocast():
                preds = model(img_6ch, img_3ch)
                loss = competition_loss(preds, targets)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)

        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for img_6ch, img_3ch, targets in val_loader:
                img_6ch, img_3ch, targets = img_6ch.to(DEVICE), img_3ch.to(DEVICE), targets.to(DEVICE)
                preds = model(img_6ch, img_3ch)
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
        torch.save(best_state, DATA_DIR / "dual_encoder_best.pth")

    return {
        "best_val_loss": best_val_loss,
        "best_epoch": best_state["epoch"] if best_state else 0,
    }


@app.local_entrypoint()
def main():
    result = train.remote()
    print(f"\n=== Dual Encoder Training Complete ===")
    print(f"Best Val Loss: {result['best_val_loss']:.4f}")
    print(f"Best Epoch: {result['best_epoch']}")
