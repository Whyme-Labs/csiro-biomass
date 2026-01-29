"""
Continue PreTraining (CPT) DINOv2 on Vegetation Datasets
========================================================
Fine-tune DINOv2-Large backbone on VegAnn + GrassClover segmentation datasets
to learn vegetation-specific features before biomass prediction.

Datasets:
- VegAnn: 3,775 vegetation/background images (binary segmentation)
- GrassClover: 8,000 synthetic images with multi-class labels:
  - 0: Background/soil
  - 1: Grass
  - 2: White clover
  - 3: Red clover
  - 4: Weeds

This teaches DINOv2 to distinguish grass from clover - exactly what we need!
"""

import modal
import os

app = modal.App("cpt-dinov2-vegetation")
vol = modal.Volume.from_name("biomass-data", create_if_missing=True)
DATA_DIR = "/data"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1-mesa-glx", "libglib2.0-0", "git", "unzip")
    .pip_install(
        "torch==2.1.0",
        "torchvision==0.16.0",
        "transformers==4.36.0",
        "datasets",
        "albumentations==1.3.1",
        "opencv-python-headless==4.8.1.78",
        "pandas==2.1.3",
        "numpy==1.26.2",
        "scikit-learn==1.3.2",
        "tqdm==4.66.1",
        "Pillow==10.1.0",
        "kaggle",
    )
)


@app.function(
    image=image,
    gpu="A100-40GB",
    volumes={DATA_DIR: vol},
    timeout=21600,  # 6 hours
    secrets=[
        modal.Secret.from_name("huggingface-secret"),
    ],
)
def continue_pretrain_dinov2():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader, ConcatDataset
    from torch.cuda.amp import GradScaler, autocast
    import cv2
    import numpy as np
    from pathlib import Path
    from tqdm import tqdm
    from transformers import Dinov2Model
    from datasets import load_dataset
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    import subprocess
    import zipfile
    import warnings
    warnings.filterwarnings("ignore")

    # =========================================
    # Configuration
    # =========================================
    CONFIG = {
        "seed": 42,
        "epochs": 30,
        "batch_size": 8,
        "lr": 5e-5,  # Fine-tuning LR
        "backbone_lr_mult": 0.1,  # Lower for backbone
        "weight_decay": 1e-4,
        "img_size": 448,
        "patience": 8,
        "num_classes": 5,  # Background, Grass, White Clover, Red Clover, Weeds
        "model_name": "facebook/dinov2-large",
    }

    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Config: {CONFIG}")

    data_path = Path(DATA_DIR)

    # =========================================
    # Check for GrassClover Dataset (optional)
    # =========================================
    grassclover_dir = data_path / "grassclover"
    grassclover_available = False

    if grassclover_dir.exists() and any(grassclover_dir.rglob("*.png")):
        print("GrassClover dataset found!")
        grassclover_available = True
    else:
        print("GrassClover dataset not available - using VegAnn only")
        print("(To add GrassClover, download from Kaggle and upload to Modal volume)")

    # =========================================
    # Load VegAnn Dataset
    # =========================================
    print("\n=== Loading VegAnn Dataset ===")
    vegann = load_dataset("simonMadec/VegAnn")
    print(f"VegAnn samples: {len(vegann['train'])}")

    # =========================================
    # Model Architecture
    # =========================================
    class DINOv2SegmentationHead(nn.Module):
        """Decoder head for DINOv2 segmentation."""
        def __init__(self, embed_dim=1024, num_classes=5, patch_size=14):
            super().__init__()
            self.patch_size = patch_size

            self.decoder = nn.Sequential(
                nn.Conv2d(embed_dim, 512, 3, padding=1),
                nn.BatchNorm2d(512),
                nn.GELU(),
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),

                nn.Conv2d(512, 256, 3, padding=1),
                nn.BatchNorm2d(256),
                nn.GELU(),
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),

                nn.Conv2d(256, 128, 3, padding=1),
                nn.BatchNorm2d(128),
                nn.GELU(),
                nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),

                nn.Conv2d(128, 64, 3, padding=1),
                nn.BatchNorm2d(64),
                nn.GELU(),

                nn.Upsample(scale_factor=14/8, mode='bilinear', align_corners=False),
                nn.Conv2d(64, num_classes, 1),
            )

        def forward(self, patch_tokens, h, w):
            B, N, D = patch_tokens.shape
            x = patch_tokens.permute(0, 2, 1).reshape(B, D, h, w)
            return self.decoder(x)

    class DINOv2Segmentation(nn.Module):
        """DINOv2 with multi-class segmentation head."""
        def __init__(self, model_name="facebook/dinov2-large", num_classes=5):
            super().__init__()

            print(f"Loading DINOv2 from {model_name}...")
            self.backbone = Dinov2Model.from_pretrained(model_name)
            embed_dim = self.backbone.config.hidden_size
            self.patch_size = self.backbone.config.patch_size

            self.seg_head = DINOv2SegmentationHead(
                embed_dim=embed_dim,
                num_classes=num_classes,
                patch_size=self.patch_size
            )

        def forward(self, pixel_values):
            B, C, H, W = pixel_values.shape

            outputs = self.backbone(pixel_values=pixel_values)
            patch_tokens = outputs.last_hidden_state[:, 1:]

            h = H // self.patch_size
            w = W // self.patch_size

            logits = self.seg_head(patch_tokens, h, w)

            if logits.shape[-2:] != (H, W):
                logits = F.interpolate(logits, size=(H, W), mode='bilinear', align_corners=False)

            return logits

    # =========================================
    # Datasets
    # =========================================
    class VegAnnDataset(Dataset):
        """VegAnn: Binary vegetation/background segmentation."""
        def __init__(self, hf_dataset, img_size=448, is_train=True, num_classes=5):
            self.dataset = hf_dataset
            self.img_size = img_size
            self.num_classes = num_classes

            if is_train:
                self.transforms = A.Compose([
                    A.Resize(img_size, img_size),
                    A.HorizontalFlip(p=0.5),
                    A.VerticalFlip(p=0.5),
                    A.RandomRotate90(p=0.5),
                    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.3),
                    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                    ToTensorV2(),
                ])
            else:
                self.transforms = A.Compose([
                    A.Resize(img_size, img_size),
                    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                    ToTensorV2(),
                ])

        def __len__(self):
            return len(self.dataset)

        def __getitem__(self, idx):
            sample = self.dataset[idx]
            img = np.array(sample['image'].convert('RGB'))
            mask = np.array(sample['mask'])

            # VegAnn: binary mask -> map to class 1 (grass) for vegetation
            # 0 = background, 1 = vegetation (treat as grass for unified labels)
            mask = (mask > 0).astype(np.int64)

            augmented = self.transforms(image=img, mask=mask)
            img = augmented['image']
            mask = augmented['mask']

            return {
                'pixel_values': img,
                'mask': torch.tensor(mask, dtype=torch.long),
            }

    class GrassCloverDataset(Dataset):
        """
        GrassClover: Multi-class segmentation
        Classes: 0=soil, 1=grass, 2=white_clover, 3=red_clover, 4=weeds
        """
        def __init__(self, data_dir, img_size=448, is_train=True):
            self.data_dir = Path(data_dir)
            self.img_size = img_size

            # Find all image files
            # GrassClover structure: data/synthetic/images/*.png, data/synthetic/masks/*.png
            img_dir = self.data_dir / "data" / "synthetic" / "images"
            if not img_dir.exists():
                # Try alternative structure
                img_dir = self.data_dir / "synthetic" / "images"
            if not img_dir.exists():
                # Search for images
                all_pngs = list(self.data_dir.rglob("*.png"))
                img_files = [p for p in all_pngs if "mask" not in str(p).lower()]
                self.img_files = sorted(img_files)[:8000]  # Limit
                self.mask_dir = None
            else:
                self.img_files = sorted(list(img_dir.glob("*.png")))
                self.mask_dir = img_dir.parent / "masks"

            print(f"GrassClover: Found {len(self.img_files)} images")

            if is_train:
                self.transforms = A.Compose([
                    A.Resize(img_size, img_size),
                    A.HorizontalFlip(p=0.5),
                    A.VerticalFlip(p=0.5),
                    A.RandomRotate90(p=0.5),
                    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.3),
                    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                    ToTensorV2(),
                ])
            else:
                self.transforms = A.Compose([
                    A.Resize(img_size, img_size),
                    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                    ToTensorV2(),
                ])

        def __len__(self):
            return len(self.img_files)

        def __getitem__(self, idx):
            img_path = self.img_files[idx]

            # Load image
            img = cv2.imread(str(img_path))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            # Load mask
            if self.mask_dir:
                mask_path = self.mask_dir / img_path.name
            else:
                mask_path = img_path.parent.parent / "masks" / img_path.name

            if mask_path.exists():
                mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                # GrassClover masks are indexed: 0=soil, 1=grass, 2=white_clover, 3=red_clover, 4=weeds
                mask = np.clip(mask, 0, 4).astype(np.int64)
            else:
                # If no mask, create dummy (shouldn't happen)
                mask = np.zeros((img.shape[0], img.shape[1]), dtype=np.int64)

            augmented = self.transforms(image=img, mask=mask)
            img = augmented['image']
            mask = augmented['mask']

            return {
                'pixel_values': img,
                'mask': torch.tensor(mask, dtype=torch.long),
            }

    # =========================================
    # Training Functions
    # =========================================
    def compute_iou(pred, target, num_classes=5):
        """Compute mean IoU across classes."""
        pred = pred.argmax(dim=1)
        ious = []

        for cls in range(num_classes):
            pred_cls = (pred == cls)
            target_cls = (target == cls)

            intersection = (pred_cls & target_cls).sum().float()
            union = (pred_cls | target_cls).sum().float()

            if union > 0:
                ious.append((intersection / union).item())

        return np.mean(ious) if ious else 0.0

    def train_epoch(model, loader, optimizer, criterion, scaler, device):
        model.train()
        total_loss = 0
        total_iou = 0

        pbar = tqdm(loader, desc="Training")
        for batch in pbar:
            pixel_values = batch['pixel_values'].to(device)
            mask = batch['mask'].to(device)

            optimizer.zero_grad()

            with autocast():
                logits = model(pixel_values)
                loss = criterion(logits, mask)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()

            with torch.no_grad():
                iou = compute_iou(logits, mask, num_classes=CONFIG["num_classes"])
                total_iou += iou

            pbar.set_postfix({"loss": f"{loss.item():.4f}", "iou": f"{iou:.4f}"})

        return total_loss / len(loader), total_iou / len(loader)

    @torch.no_grad()
    def validate(model, loader, criterion, device):
        model.eval()
        total_loss = 0
        total_iou = 0

        for batch in tqdm(loader, desc="Validating"):
            pixel_values = batch['pixel_values'].to(device)
            mask = batch['mask'].to(device)

            with autocast():
                logits = model(pixel_values)
                loss = criterion(logits, mask)

            total_loss += loss.item()
            iou = compute_iou(logits, mask, num_classes=CONFIG["num_classes"])
            total_iou += iou

        return total_loss / len(loader), total_iou / len(loader)

    # =========================================
    # Main Training Loop
    # =========================================
    print("\n" + "=" * 60)
    print("DINOv2 CONTINUE PRETRAINING")
    print("Learning to distinguish: Soil, Grass, White Clover, Red Clover, Weeds")
    print("=" * 60)

    # Create datasets
    vegann_split = vegann['train'].train_test_split(test_size=0.1, seed=CONFIG["seed"])

    vegann_train = VegAnnDataset(vegann_split['train'], img_size=CONFIG["img_size"], is_train=True)
    vegann_val = VegAnnDataset(vegann_split['test'], img_size=CONFIG["img_size"], is_train=False)

    # Check if GrassClover is available
    if grassclover_available:
        try:
            grassclover_train = GrassCloverDataset(grassclover_dir, img_size=CONFIG["img_size"], is_train=True)
            if len(grassclover_train) > 0:
                # Split GrassClover 90/10
                n_val = int(len(grassclover_train) * 0.1)
                n_train = len(grassclover_train) - n_val

                gc_train, gc_val = torch.utils.data.random_split(
                    grassclover_train,
                    [n_train, n_val],
                    generator=torch.Generator().manual_seed(CONFIG["seed"])
                )

                # Combine datasets
                train_dataset = ConcatDataset([vegann_train, gc_train])
                val_dataset = ConcatDataset([vegann_val, gc_val])

                print(f"Combined train: {len(train_dataset)} (VegAnn: {len(vegann_train)}, GrassClover: {n_train})")
                print(f"Combined val: {len(val_dataset)}")
            else:
                print("GrassClover empty, using VegAnn only")
                train_dataset = vegann_train
                val_dataset = vegann_val
        except Exception as e:
            print(f"GrassClover load failed: {e}")
            print("Using VegAnn only")
            train_dataset = vegann_train
            val_dataset = vegann_val
    else:
        print("Using VegAnn only")
        train_dataset = vegann_train
        val_dataset = vegann_val

    train_loader = DataLoader(
        train_dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=True,
        num_workers=4,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    # Model
    model = DINOv2Segmentation(
        model_name=CONFIG["model_name"],
        num_classes=CONFIG["num_classes"],
    ).to(device)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {trainable:,} trainable / {total:,} total")

    # Optimizer with differential LR
    backbone_params = list(model.backbone.parameters())
    head_params = list(model.seg_head.parameters())

    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": CONFIG["lr"] * CONFIG["backbone_lr_mult"]},
        {"params": head_params, "lr": CONFIG["lr"]},
    ], weight_decay=CONFIG["weight_decay"])

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=CONFIG["epochs"], eta_min=1e-7
    )

    # Class-weighted loss
    # Give more weight to clover classes since they're important for our task
    class_weights = torch.tensor([0.1, 0.2, 0.3, 0.3, 0.1]).to(device)  # soil, grass, white_clover, red_clover, weeds
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    scaler = GradScaler()

    # Training
    best_iou = 0
    best_state = None
    patience_counter = 0

    for epoch in range(CONFIG["epochs"]):
        print(f"\nEpoch {epoch+1}/{CONFIG['epochs']}")

        train_loss, train_iou = train_epoch(model, train_loader, optimizer, criterion, scaler, device)
        val_loss, val_iou = validate(model, val_loader, criterion, device)

        scheduler.step()

        print(f"Train - Loss: {train_loss:.4f}, IoU: {train_iou:.4f}")
        print(f"Val   - Loss: {val_loss:.4f}, IoU: {val_iou:.4f}")

        if val_iou > best_iou:
            best_iou = val_iou
            best_state = {k: v.cpu().clone() for k, v in model.backbone.state_dict().items()}
            patience_counter = 0
            print(f"  -> New best IoU: {best_iou:.4f}")
        else:
            patience_counter += 1
            if patience_counter >= CONFIG["patience"]:
                print(f"Early stopping at epoch {epoch+1}")
                break

    # Save
    save_path = data_path / "dinov2_vegetation_cpt.pth"
    torch.save(best_state, save_path)
    print(f"\nSaved CPT backbone to {save_path}")
    print(f"Best validation IoU: {best_iou:.4f}")

    config_save = {
        "config": CONFIG,
        "best_iou": best_iou,
        "base_model": CONFIG["model_name"],
        "classes": ["soil", "grass", "white_clover", "red_clover", "weeds"],
    }
    torch.save(config_save, data_path / "dinov2_vegetation_cpt_config.pth")

    vol.commit()
    print("Volume committed!")

    return {"best_iou": float(best_iou), "epochs_trained": epoch + 1}


@app.local_entrypoint()
def main():
    result = continue_pretrain_dinov2.remote()
    print(f"\nCPT Results: IoU={result['best_iou']:.4f}, Epochs={result['epochs_trained']}")
