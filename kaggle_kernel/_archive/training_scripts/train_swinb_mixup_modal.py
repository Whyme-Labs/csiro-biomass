"""
Swin-B with MixUp/CutMix Augmentation
Training strategy experiment: Better regularization
"""
import modal
import os

app = modal.App("train-swinb-mixup-biomass")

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
    timeout=10800,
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

    # MixUp and CutMix implementation
    def mixup_data(x, y, alpha=0.4):
        """MixUp: Mix inputs and targets"""
        if alpha > 0:
            lam = np.random.beta(alpha, alpha)
        else:
            lam = 1

        batch_size = x.size(0)
        index = torch.randperm(batch_size).to(x.device)

        mixed_x = lam * x + (1 - lam) * x[index]
        y_a, y_b = y, y[index]
        return mixed_x, y_a, y_b, lam

    def cutmix_data(x, y, alpha=1.0):
        """CutMix: Cut and paste patches between images"""
        if alpha > 0:
            lam = np.random.beta(alpha, alpha)
        else:
            lam = 1

        batch_size = x.size(0)
        index = torch.randperm(batch_size).to(x.device)

        # Get bounding box
        W, H = x.size(2), x.size(3)
        cut_rat = np.sqrt(1.0 - lam)
        cut_w = int(W * cut_rat)
        cut_h = int(H * cut_rat)

        cx = np.random.randint(W)
        cy = np.random.randint(H)

        bbx1 = np.clip(cx - cut_w // 2, 0, W)
        bby1 = np.clip(cy - cut_h // 2, 0, H)
        bbx2 = np.clip(cx + cut_w // 2, 0, W)
        bby2 = np.clip(cy + cut_h // 2, 0, H)

        mixed_x = x.clone()
        mixed_x[:, :, bbx1:bbx2, bby1:bby2] = x[index, :, bbx1:bbx2, bby1:bby2]

        # Adjust lambda based on actual box area
        lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (W * H))

        y_a, y_b = y, y[index]
        return mixed_x, y_a, y_b, lam

    # Hyperparameters
    IMAGE_SIZE = 384
    BATCH_SIZE = 10
    NUM_EPOCHS = 200
    LR = 1e-3
    BACKBONE_LR_MULT = 0.01
    WEIGHT_DECAY = 0.01
    NUM_CHANNELS = 6
    MIXUP_ALPHA = 0.4
    CUTMIX_ALPHA = 1.0
    MIXUP_PROB = 0.5  # Probability of applying MixUp vs CutMix

    def compute_vegetation_indices(img):
        img_float = img.astype(np.float32) / 255.0
        R = img_float[:, :, 0]
        G = img_float[:, :, 1]
        B = img_float[:, :, 2]
        eps = 1e-6

        exg = 2 * G - R - B
        exg = (exg + 1) / 2
        exg = np.clip(exg, 0, 1)

        vari = (G - R) / (G + R - B + eps)
        vari = (vari + 1) / 2
        vari = np.clip(vari, 0, 1)

        gli = (2 * G - R - B) / (2 * G + R + B + eps)
        gli = (gli + 1) / 2
        gli = np.clip(gli, 0, 1)

        result = np.stack([R, G, B, exg, vari, gli], axis=-1)
        return result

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
                row["Dry_Green_g"],
                row["Dry_Dead_g"],
                row["Dry_Clover_g"],
            ], dtype=torch.float32)

            return torch.tensor(img_6ch), targets

    class SwinB6ChRegressor(nn.Module):
        def __init__(self, num_outputs=3, in_channels=6):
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
                rgb_mean = old_proj.weight.mean(dim=1, keepdim=True)
                new_proj.weight[:, 3:, :, :] = rgb_mean.expand(-1, in_channels - 3, -1, -1)
                if old_proj.bias is not None:
                    new_proj.bias = old_proj.bias

            self.backbone.patch_embed.proj = new_proj

            feat_dim = self.backbone.num_features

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

        def get_trainable_params(self, lr, backbone_lr_mult):
            backbone_params = []
            head_params = []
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
        "Dry_Green_g": 0.1,
        "Dry_Dead_g": 0.1,
        "Dry_Clover_g": 0.1,
        "GDM_g": 0.2,
        "Dry_Total_g": 0.5,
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

        pred_log = torch.log1p(pred_all)
        true_log = torch.log1p(true_all)

        per_target_loss = F.mse_loss(pred_log, true_log, reduction="none").mean(dim=0)
        return (per_target_loss * weights_tensor).sum()

    def mixup_competition_loss(pred, targets_a, targets_b, lam):
        """Compute loss for mixed samples"""
        loss_a = competition_loss(pred, targets_a)
        loss_b = competition_loss(pred, targets_b)
        return lam * loss_a + (1 - lam) * loss_b

    # Load data - FULL DATA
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
    print(f"Training on FULL DATA: {len(image_df)} images")

    train_dataset = BiomassDataset(image_df, DATA_DIR, transform=train_transform)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)

    model = SwinB6ChRegressor(in_channels=NUM_CHANNELS)
    model = model.to(DEVICE)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total params: {total_params:,}")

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

    best_loss = float("inf")
    best_state = None

    print(f"\nStarting Swin-B + MixUp/CutMix training for {NUM_EPOCHS} epochs...")
    print(f"LR: head={LR}, backbone={LR * BACKBONE_LR_MULT}")
    print(f"MixUp alpha: {MIXUP_ALPHA}, CutMix alpha: {CUTMIX_ALPHA}")

    for epoch in range(NUM_EPOCHS):
        model.train()
        epoch_loss = 0
        num_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}")
        for imgs, targets in pbar:
            imgs = imgs.to(DEVICE)
            targets = targets.to(DEVICE)

            optimizer.zero_grad()

            # Apply MixUp or CutMix with 50% probability each
            r = np.random.rand()
            if r < 0.33:
                # MixUp
                mixed_imgs, targets_a, targets_b, lam = mixup_data(imgs, targets, MIXUP_ALPHA)
            elif r < 0.66:
                # CutMix
                mixed_imgs, targets_a, targets_b, lam = cutmix_data(imgs, targets, CUTMIX_ALPHA)
            else:
                # No mixing
                mixed_imgs = imgs
                targets_a = targets_b = targets
                lam = 1.0

            with autocast():
                preds = model(mixed_imgs)
                loss = mixup_competition_loss(preds, targets_a, targets_b, lam)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            epoch_loss += loss.item()
            num_batches += 1

            pbar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "lr": f"{scheduler.get_last_lr()[0]:.2e}",
            })

        avg_loss = epoch_loss / num_batches

        if (epoch + 1) % 10 == 0 or epoch == NUM_EPOCHS - 1:
            print(f"Epoch {epoch+1}: avg_loss={avg_loss:.4f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            best_state = {
                "model_state_dict": model.state_dict(),
                "loss": best_loss,
                "epoch": epoch + 1,
                "in_channels": NUM_CHANNELS,
            }
            print(f"  ** New best loss: {best_loss:.4f} **")

    if best_state:
        torch.save(best_state, DATA_DIR / "swinb_mixup_best.pth")
        print(f"\nSaved best model with loss={best_loss:.4f}")

    return {"best_loss": best_loss, "best_epoch": best_state["epoch"] if best_state else 0}


@app.local_entrypoint()
def main():
    result = train.remote()
    print(f"\n=== Swin-B + MixUp/CutMix Training Complete ===")
    print(f"Best Loss: {result['best_loss']:.4f}")
    print(f"Best Epoch: {result['best_epoch']}")
