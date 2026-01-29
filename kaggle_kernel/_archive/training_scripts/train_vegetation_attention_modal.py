"""
Vegetation Attention Model
Inspired by OCR-style attention: Learn to focus on vegetation regions
Uses vegetation indices as attention prior + learned spatial attention
"""
import modal

app = modal.App("train-vegetation-attention-biomass")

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

    DATA_DIR = Path("/data")
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {DEVICE}")

    # Hyperparameters
    IMAGE_SIZE = 384
    BATCH_SIZE = 8
    NUM_EPOCHS = 200
    LR = 1e-3
    BACKBONE_LR_MULT = 0.01
    WEIGHT_DECAY = 0.01
    NUM_CHANNELS = 6

    def compute_vegetation_indices(img):
        """Compute 6-channel vegetation indices"""
        img_float = img.astype(np.float32) / 255.0
        R, G, B = img_float[:, :, 0], img_float[:, :, 1], img_float[:, :, 2]
        eps = 1e-6

        exg = np.clip((2 * G - R - B + 1) / 2, 0, 1)
        vari = np.clip(((G - R) / (G + R - B + eps) + 1) / 2, 0, 1)
        gli = np.clip(((2 * G - R - B) / (2 * G + R + B + eps) + 1) / 2, 0, 1)

        return np.stack([R, G, B, exg, vari, gli], axis=-1)

    def compute_vegetation_prior(img):
        """
        Compute vegetation attention prior from image
        High values = likely vegetation, low values = likely background
        """
        img_float = img.astype(np.float32) / 255.0
        R, G, B = img_float[:, :, 0], img_float[:, :, 1], img_float[:, :, 2]
        eps = 1e-6

        # ExG is a strong indicator of vegetation
        exg = 2 * G - R - B

        # Normalize to [0, 1] with sigmoid-like scaling
        # exg ranges roughly from -1 to 1, vegetation is positive
        veg_prior = 1 / (1 + np.exp(-5 * exg))  # Sigmoid with steepness 5

        return veg_prior.astype(np.float32)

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

            # Compute vegetation prior BEFORE normalization
            veg_prior = compute_vegetation_prior(img)

            # Resize prior to feature map size (384 -> 12 for ConvNeXt)
            veg_prior_small = cv2.resize(veg_prior, (12, 12), interpolation=cv2.INTER_AREA)

            # 6-channel image
            img_6ch = compute_vegetation_indices(img)
            img_6ch = (img_6ch - MEAN) / STD
            img_6ch = np.transpose(img_6ch, (2, 0, 1)).astype(np.float32)

            targets = torch.tensor([
                row["Dry_Green_g"], row["Dry_Dead_g"], row["Dry_Clover_g"],
            ], dtype=torch.float32)

            return (
                torch.tensor(img_6ch),
                torch.tensor(veg_prior_small).unsqueeze(0),  # [1, 12, 12]
                targets
            )

    class VegetationAttentionRegressor(nn.Module):
        """
        ConvNeXt backbone with vegetation-guided spatial attention

        Key idea: Use vegetation indices as attention prior, then learn
        to refine this attention based on the task
        """
        def __init__(self, num_outputs=3, in_channels=6):
            super().__init__()

            # ConvNeXt backbone with features_only
            self.backbone = timm.create_model(
                "convnext_base.fb_in22k_ft_in1k_384",
                pretrained=True,
                num_classes=0,
                features_only=True,  # Get intermediate features
                in_chans=3,  # Will modify first conv manually
            )

            # Get the actual model to modify first conv
            # For features_only models, we need to access the underlying model
            # Find the first conv layer
            first_conv = None
            for name, module in self.backbone.named_modules():
                if isinstance(module, nn.Conv2d) and module.in_channels == 3:
                    first_conv = (name, module)
                    break

            if first_conv:
                name, old_conv = first_conv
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

                # Set the new conv
                parts = name.split('.')
                parent = self.backbone
                for part in parts[:-1]:
                    parent = getattr(parent, part)
                setattr(parent, parts[-1], new_conv)

            # Feature dim from last stage (ConvNeXt-B = 1024)
            feature_dim = self.backbone.feature_info[-1]['num_chs']
            print(f"Feature dim: {feature_dim}")

            # Learned attention refinement
            # Takes vegetation prior + features -> refined attention map
            self.attention_refine = nn.Sequential(
                nn.Conv2d(feature_dim + 1, 256, kernel_size=1),
                nn.BatchNorm2d(256),
                nn.GELU(),
                nn.Conv2d(256, 64, kernel_size=1),
                nn.BatchNorm2d(64),
                nn.GELU(),
                nn.Conv2d(64, 1, kernel_size=1),
                nn.Sigmoid(),
            )

            # Global pooling will be attention-weighted
            self.head = nn.Sequential(
                nn.Linear(feature_dim, 512),
                nn.LayerNorm(512),
                nn.GELU(),
                nn.Dropout(0.3),
                nn.Linear(512, 128),
                nn.LayerNorm(128),
                nn.GELU(),
                nn.Dropout(0.3),
                nn.Linear(128, num_outputs),
            )

        def forward(self, x, veg_prior):
            """
            x: [B, 6, 384, 384] - 6-channel image
            veg_prior: [B, 1, 12, 12] - vegetation attention prior
            """
            # Get features from backbone (list of feature maps at different scales)
            features = self.backbone(x)

            # Use last stage features [B, 1024, 12, 12]
            feat = features[-1]
            B, C, H, W = feat.shape

            # Resize veg_prior to match feature size if needed
            if veg_prior.shape[-1] != W:
                veg_prior = F.interpolate(veg_prior, size=(H, W), mode='bilinear', align_corners=False)

            # Concatenate features with vegetation prior
            feat_with_prior = torch.cat([feat, veg_prior], dim=1)  # [B, 1025, H, W]

            # Learn refined attention map
            attention = self.attention_refine(feat_with_prior)  # [B, 1, H, W]

            # Apply attention-weighted global average pooling
            # Normalize attention to sum to 1
            attention_norm = attention / (attention.sum(dim=(2, 3), keepdim=True) + 1e-6)

            # Weighted pooling
            weighted_feat = (feat * attention_norm).sum(dim=(2, 3))  # [B, C]

            # Regression head
            output = self.head(weighted_feat)

            return F.softplus(output), attention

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

    # Loss function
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

    # Load ALL training data (full data training)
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
    print(f"Training on ALL {len(image_df)} images (no validation split)")

    train_dataset = BiomassDataset(image_df, DATA_DIR, transform=train_transform)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)

    model = VegetationAttentionRegressor(in_channels=NUM_CHANNELS).to(DEVICE)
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

    best_train_loss = float("inf")
    best_state = None

    print(f"\nStarting Vegetation Attention training for {NUM_EPOCHS} epochs...")

    for epoch in range(NUM_EPOCHS):
        model.train()
        train_loss = 0
        for img, veg_prior, targets in tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}"):
            img, veg_prior, targets = img.to(DEVICE), veg_prior.to(DEVICE), targets.to(DEVICE)
            optimizer.zero_grad()
            with autocast():
                preds, attention = model(img, veg_prior)
                loss = competition_loss(preds, targets)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            train_loss += loss.item()

        avg_train_loss = train_loss / len(train_loader)

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}: train_loss={avg_train_loss:.4f}")

        if avg_train_loss < best_train_loss:
            best_train_loss = avg_train_loss
            best_state = {
                "model_state_dict": model.state_dict(),
                "train_loss": best_train_loss,
                "epoch": epoch + 1,
            }
            print(f"  ** New best train_loss: {best_train_loss:.4f} **")

    # Save checkpoints
    if best_state:
        torch.save(best_state, DATA_DIR / "vegetation_attention_best.pth")
        print(f"\nSaved best model: train_loss={best_train_loss:.4f} at epoch {best_state['epoch']}")

    final_state = {
        "model_state_dict": model.state_dict(),
        "train_loss": avg_train_loss,
        "epoch": NUM_EPOCHS,
    }
    torch.save(final_state, DATA_DIR / "vegetation_attention_final.pth")
    print(f"Saved final model: train_loss={avg_train_loss:.4f}")

    volume.commit()

    return {
        "best_train_loss": best_train_loss,
        "best_epoch": best_state["epoch"] if best_state else 0,
        "final_train_loss": avg_train_loss,
    }


@app.local_entrypoint()
def main():
    result = train.remote()
    print(f"\n=== Vegetation Attention Training Complete ===")
    print(f"Best Train Loss: {result['best_train_loss']:.4f}")
    print(f"Best Epoch: {result['best_epoch']}")
    print(f"Final Train Loss: {result['final_train_loss']:.4f}")
