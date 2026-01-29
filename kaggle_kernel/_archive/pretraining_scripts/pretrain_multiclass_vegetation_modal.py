"""
Multi-Task Vegetation Pretraining for Biomass Transfer
=======================================================
Pretrain ConvNeXt on multi-class vegetation segmentation + coverage regression.
Designed for maximum transfer to biomass prediction.

Key improvements:
1. 6-channel input (RGB + ExG + VARI + GLI) - same as fine-tuning
2. Multi-class segmentation (grass, clover, dead, soil)
3. Coverage regression head - proxy for biomass prediction
4. 512px resolution
"""
import modal

app = modal.App("pretrain-multiclass-vegetation")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1-mesa-glx", "libglib2.0-0", "unzip")
    .pip_install(
        "torch==2.6.0", "torchvision",
        extra_options="--index-url https://download.pytorch.org/whl/cu124"
    )
    .pip_install(
        "timm", "opencv-python-headless", "pandas", "numpy<2",
        "tqdm", "pillow", "albumentations", "datasets", "kaggle"
    )
)

vol = modal.Volume.from_name("biomass-data", create_if_missing=True)


@app.function(
    image=image,
    gpu="A100",
    timeout=28800,  # 8 hours
    volumes={"/data": vol}
)
def pretrain_multiclass():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader, ConcatDataset
    import timm
    import cv2
    import numpy as np
    from pathlib import Path
    from PIL import Image
    from tqdm import tqdm
    from datasets import load_dataset
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
    import subprocess
    import zipfile

    DATA_DIR = Path("/data")
    OUTPUT_DIR = DATA_DIR / "pretrained_multiclass"
    OUTPUT_DIR.mkdir(exist_ok=True)
    GRASSCLOVER_DIR = DATA_DIR / "grassclover"

    DEVICE = "cuda"
    IMAGE_SIZE = 512  # Higher resolution
    BATCH_SIZE = 24   # Optimized for A100 40GB with AMP
    NUM_EPOCHS = 100
    LR = 1e-4
    NUM_CLASSES = 4   # grass, clover, dead/weed, soil/background

    print("=" * 60)
    print("MULTI-TASK VEGETATION PRETRAINING")
    print("=" * 60)
    print(f"Image size: {IMAGE_SIZE}")
    print(f"Input channels: 6 (RGB + ExG + VARI + GLI)")
    print(f"Classes: {NUM_CLASSES} (grass, clover, dead, soil)")

    # =========================================
    # Vegetation Indices (same as fine-tuning!)
    # =========================================
    def compute_veg_indices(img):
        """Compute vegetation indices - MUST MATCH fine-tuning exactly!"""
        img_float = img.astype(np.float32) / 255.0
        R, G, B = img_float[:,:,0], img_float[:,:,1], img_float[:,:,2]
        eps = 1e-6
        exg = np.clip((2*G - R - B + 1) / 2, 0, 1)
        vari = np.clip(((G - R) / (G + R - B + eps) + 1) / 2, 0, 1)
        gli = np.clip(((2*G - R - B) / (2*G + R + B + eps) + 1) / 2, 0, 1)
        return np.stack([R, G, B, exg, vari, gli], axis=-1)

    # Normalization - same as fine-tuning!
    MEAN_6CH = np.array([0.485, 0.456, 0.406, 0.5, 0.5, 0.5])
    STD_6CH = np.array([0.229, 0.224, 0.225, 0.25, 0.25, 0.25])

    # =========================================
    # Download GrassClover from Kaggle
    # =========================================
    if not GRASSCLOVER_DIR.exists():
        print("\n=== Downloading GrassClover from Kaggle ===")
        GRASSCLOVER_DIR.mkdir(exist_ok=True)
        result = subprocess.run(
            ["kaggle", "datasets", "download", "-d", "usharengaraju/grassclover-dataset",
             "-p", str(GRASSCLOVER_DIR)],
            capture_output=True, text=True
        )
        print(result.stdout)
        if result.returncode != 0:
            print(f"Kaggle download error: {result.stderr}")

        zip_path = GRASSCLOVER_DIR / "grassclover-dataset.zip"
        if zip_path.exists():
            print("Extracting GrassClover...")
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(GRASSCLOVER_DIR)
            print("Extracted!")
        vol.commit()

    # List GrassClover contents
    print("\n=== GrassClover Dataset Structure ===")
    for item in GRASSCLOVER_DIR.iterdir():
        if item.is_dir():
            files = list(item.rglob("*"))
            print(f"  {item.name}/: {len(files)} files")
        else:
            print(f"  {item.name}: {item.stat().st_size / 1024 / 1024:.1f} MB")

    # =========================================
    # Load VegAnn from HuggingFace
    # =========================================
    print("\n=== Loading VegAnn from HuggingFace ===")
    vegann = load_dataset("simonMadec/VegAnn")
    print(f"VegAnn: {len(vegann['train'])} images")

    # =========================================
    # Augmentations (apply to image, then compute veg indices)
    # =========================================
    spatial_transform = A.Compose([
        A.RandomResizedCrop(size=(IMAGE_SIZE, IMAGE_SIZE), scale=(0.5, 1.0)),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
    ], additional_targets={'mask': 'mask'})

    color_transform = A.Compose([
        A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1, p=0.5),
        A.GaussianBlur(blur_limit=(3, 7), p=0.3),
    ])

    val_spatial = A.Compose([
        A.Resize(height=IMAGE_SIZE, width=IMAGE_SIZE),
    ], additional_targets={'mask': 'mask'})

    # =========================================
    # VegAnn Dataset (binary -> pseudo multi-class)
    # =========================================
    class VegAnnDataset(Dataset):
        """VegAnn: binary vegetation/background -> convert to multi-class."""
        def __init__(self, hf_dataset, is_train=True):
            self.dataset = hf_dataset
            self.is_train = is_train
            self.spatial = spatial_transform if is_train else val_spatial
            self.color = color_transform if is_train else None

        def __len__(self):
            return len(self.dataset)

        def __getitem__(self, idx):
            sample = self.dataset[idx]
            image = np.array(sample['image'].convert('RGB'))
            mask = np.array(sample['mask'].convert('L'))

            # Apply spatial transforms
            transformed = self.spatial(image=image, mask=mask)
            image = transformed['image']
            mask = transformed['mask']

            # Apply color transforms (before computing veg indices)
            if self.color:
                image = self.color(image=image)['image']

            # Compute 6-channel input
            img_6ch = compute_veg_indices(image)
            img_6ch = (img_6ch - MEAN_6CH) / STD_6CH
            img_6ch = np.transpose(img_6ch, (2, 0, 1)).astype(np.float32)

            # VegAnn only has binary mask - convert to multi-class
            # Class 0: soil/background, Class 1: grass (assume all vegetation is grass)
            # We'll use VegAnn for general vegetation detection
            mask_binary = (mask > 127).astype(np.int64)
            # Map: 0=soil, 1=grass (VegAnn doesn't distinguish clover/dead)
            mask_multiclass = mask_binary  # 0=soil, 1=grass

            # Compute coverage for regression task
            veg_coverage = mask_binary.mean()  # % vegetation
            # For VegAnn, assume all vegetation is green grass
            coverage = np.array([veg_coverage, 0.0, 0.0], dtype=np.float32)  # [grass, clover, dead]

            return (
                torch.from_numpy(img_6ch),
                torch.from_numpy(mask_multiclass),
                torch.from_numpy(coverage)
            )

    # =========================================
    # GrassClover Dataset (true multi-class)
    # =========================================
    class GrassCloverDataset(Dataset):
        """GrassClover: multi-class segmentation with coverage regression."""
        def __init__(self, data_dir, is_train=True):
            self.data_dir = Path(data_dir)
            self.is_train = is_train
            self.spatial = spatial_transform if is_train else val_spatial
            self.color = color_transform if is_train else None

            self.images = []
            self.masks = []

            # Find image-mask pairs
            possible_image_dirs = [
                self.data_dir / "synthetic_images",
                self.data_dir / "Synthetic_Images",
                self.data_dir / "images",
            ]
            possible_mask_dirs = [
                self.data_dir / "synthetic_labels",
                self.data_dir / "Synthetic_Labels",
                self.data_dir / "labels",
            ]

            image_dir = None
            mask_dir = None

            for d in possible_image_dirs:
                if d.exists():
                    image_dir = d
                    break

            for d in possible_mask_dirs:
                if d.exists():
                    mask_dir = d
                    break

            if image_dir and mask_dir:
                image_files = sorted(list(image_dir.glob("*.png")) + list(image_dir.glob("*.jpg")))
                for img_path in image_files:
                    mask_path = mask_dir / img_path.name
                    if not mask_path.exists():
                        mask_path = mask_dir / (img_path.stem + ".png")
                    if mask_path.exists():
                        self.images.append(img_path)
                        self.masks.append(mask_path)

            print(f"GrassClover: Found {len(self.images)} image-mask pairs")
            if len(self.images) > 0:
                # Check mask format
                test_mask = cv2.imread(str(self.masks[0]))
                print(f"  Mask shape: {test_mask.shape if test_mask is not None else 'None'}")

        def __len__(self):
            return len(self.images)

        def __getitem__(self, idx):
            img_path = self.images[idx]
            mask_path = self.masks[idx]

            image = cv2.imread(str(img_path))
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # GrassClover masks are RGB with different colors for each class
            mask_rgb = cv2.imread(str(mask_path))
            mask_rgb = cv2.cvtColor(mask_rgb, cv2.COLOR_BGR2RGB)

            # Convert RGB mask to class indices
            # GrassClover color scheme (approximate):
            # Grass: green shades, Clover: specific green/white, Weed: brown/yellow, Soil: dark
            # We'll use a simplified mapping based on color
            mask_multiclass = self._rgb_to_class(mask_rgb)

            # Apply spatial transforms
            transformed = self.spatial(image=image, mask=mask_multiclass)
            image = transformed['image']
            mask_multiclass = transformed['mask']

            # Apply color transforms
            if self.color:
                image = self.color(image=image)['image']

            # Compute 6-channel input
            img_6ch = compute_veg_indices(image)
            img_6ch = (img_6ch - MEAN_6CH) / STD_6CH
            img_6ch = np.transpose(img_6ch, (2, 0, 1)).astype(np.float32)

            # Compute coverage for regression task
            h, w = mask_multiclass.shape
            total_pixels = h * w
            grass_coverage = (mask_multiclass == 1).sum() / total_pixels
            clover_coverage = (mask_multiclass == 2).sum() / total_pixels
            dead_coverage = (mask_multiclass == 3).sum() / total_pixels
            coverage = np.array([grass_coverage, clover_coverage, dead_coverage], dtype=np.float32)

            return (
                torch.from_numpy(img_6ch),
                torch.from_numpy(mask_multiclass.astype(np.int64)),
                torch.from_numpy(coverage)
            )

        def _rgb_to_class(self, mask_rgb):
            """Convert RGB mask to class indices."""
            # GrassClover typical colors (may need adjustment):
            # Class 0: Soil/Background - dark colors
            # Class 1: Grass - green
            # Class 2: Clover - lighter green / white-ish
            # Class 3: Weed/Dead - brown/yellow

            h, w, _ = mask_rgb.shape
            mask = np.zeros((h, w), dtype=np.uint8)

            # Convert to HSV for better color separation
            hsv = cv2.cvtColor(mask_rgb, cv2.COLOR_RGB2HSV)
            hue, sat, val = hsv[:,:,0], hsv[:,:,1], hsv[:,:,2]

            # Soil: low saturation and low value (dark)
            soil = (val < 50) | ((sat < 30) & (val < 100))

            # Green vegetation: hue around 60 (green in HSV)
            green_mask = (hue > 35) & (hue < 85) & (sat > 30) & (val > 50)

            # Clover vs Grass: clover often lighter/different saturation
            # This is approximate - adjust based on actual dataset
            clover = green_mask & (sat < 150) & (val > 150)
            grass = green_mask & ~clover

            # Dead/Weed: yellowish/brownish (hue 15-35 or low saturation green)
            dead = ((hue > 10) & (hue < 35) & (sat > 30)) | \
                   ((hue > 35) & (hue < 60) & (sat < 80) & (val > 50) & ~green_mask)

            mask[soil] = 0
            mask[grass] = 1
            mask[clover] = 2
            mask[dead] = 3

            # Handle remaining pixels (anything not classified)
            remaining = ~(soil | grass | clover | dead)
            # If green-ish, call it grass; otherwise soil
            mask[remaining & (hue > 30) & (hue < 90)] = 1
            mask[remaining & ~((hue > 30) & (hue < 90))] = 0

            return mask

    # =========================================
    # Create Combined Dataset
    # =========================================
    print("\n=== Creating Combined Dataset ===")

    # VegAnn split
    n_vegann = len(vegann['train'])
    n_train_vegann = int(0.9 * n_vegann)

    vegann_train = VegAnnDataset(
        vegann['train'].select(range(n_train_vegann)),
        is_train=True
    )
    vegann_val = VegAnnDataset(
        vegann['train'].select(range(n_train_vegann, n_vegann)),
        is_train=False
    )

    # GrassClover
    grassclover_full = GrassCloverDataset(GRASSCLOVER_DIR, is_train=True)

    if len(grassclover_full) > 0:
        n_gc = len(grassclover_full)
        n_train_gc = int(0.9 * n_gc)
        train_indices = list(range(n_train_gc))
        val_indices = list(range(n_train_gc, n_gc))

        class GCSubset(Dataset):
            def __init__(self, parent, indices, is_train):
                self.parent = parent
                self.indices = indices
                self.parent.is_train = is_train
                self.parent.spatial = spatial_transform if is_train else val_spatial
                self.parent.color = color_transform if is_train else None

            def __len__(self):
                return len(self.indices)

            def __getitem__(self, idx):
                return self.parent[self.indices[idx]]

        gc_train = GCSubset(grassclover_full, train_indices, is_train=True)
        gc_val = GCSubset(GrassCloverDataset(GRASSCLOVER_DIR, is_train=False), val_indices, is_train=False)

        train_dataset = ConcatDataset([vegann_train, gc_train])
        val_dataset = ConcatDataset([vegann_val, gc_val])

        print(f"VegAnn Train: {len(vegann_train)}, Val: {len(vegann_val)}")
        print(f"GrassClover Train: {len(gc_train)}, Val: {len(gc_val)}")
    else:
        train_dataset = vegann_train
        val_dataset = vegann_val
        print("Warning: GrassClover not loaded, using VegAnn only")

    print(f"\nCOMBINED - Train: {len(train_dataset)}, Val: {len(val_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=8, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=8, pin_memory=True)

    # =========================================
    # Multi-Task Model: Segmentation + Coverage Regression
    # =========================================
    class MultiTaskVegetationModel(nn.Module):
        """
        Multi-task model for vegetation understanding:
        - Task 1: Multi-class segmentation (4 classes)
        - Task 2: Coverage regression (proxy for biomass)
        """
        def __init__(self, encoder_name="convnext_base.fb_in22k_ft_in1k", in_channels=6, num_classes=4):
            super().__init__()

            # Encoder with 6 input channels
            self.encoder = timm.create_model(
                encoder_name,
                pretrained=True,
                features_only=True,
                out_indices=[0, 1, 2, 3],
                in_chans=in_channels
            )

            # Get feature dimensions
            with torch.no_grad():
                dummy = torch.randn(1, in_channels, IMAGE_SIZE, IMAGE_SIZE)
                features = self.encoder(dummy)
                self.feat_dims = [f.shape[1] for f in features]
                print(f"Encoder feature dims: {self.feat_dims}")

            # ===== Segmentation Decoder (FPN) =====
            self.lateral_convs = nn.ModuleList([
                nn.Conv2d(dim, 256, 1) for dim in self.feat_dims
            ])
            self.output_convs = nn.ModuleList([
                nn.Conv2d(256, 256, 3, padding=1) for _ in self.feat_dims
            ])
            self.seg_head = nn.Sequential(
                nn.Conv2d(256, 64, 3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, num_classes, 1)
            )

            # ===== Coverage Regression Head (for transfer to biomass) =====
            # Uses global pooling like fine-tuning will
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.coverage_head = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(self.feat_dims[-1], 256),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(256, 3)  # [grass_coverage, clover_coverage, dead_coverage]
            )

        def forward(self, x):
            features = self.encoder(x)

            # ===== Segmentation Path =====
            laterals = [conv(f) for conv, f in zip(self.lateral_convs, features)]
            for i in range(len(laterals) - 1, 0, -1):
                laterals[i-1] = laterals[i-1] + F.interpolate(
                    laterals[i], size=laterals[i-1].shape[2:], mode='bilinear', align_corners=False
                )
            seg_feat = self.output_convs[0](laterals[0])
            seg_out = F.interpolate(seg_feat, size=(IMAGE_SIZE, IMAGE_SIZE), mode='bilinear', align_corners=False)
            seg_out = self.seg_head(seg_out)

            # ===== Coverage Regression Path =====
            # Use deepest features with global pooling (like biomass fine-tuning)
            pooled = self.pool(features[-1]).flatten(1)
            coverage = torch.sigmoid(self.coverage_head(pooled))  # 0-1 range

            return seg_out, coverage

        def get_encoder_state_dict(self):
            """Get encoder weights for transfer to fine-tuning."""
            return self.encoder.state_dict()

        def get_regression_head_state_dict(self):
            """Get regression head weights (optional transfer)."""
            return {
                'pool': self.pool.state_dict(),
                'coverage_head': self.coverage_head.state_dict()
            }

    # =========================================
    # Training
    # =========================================
    print("\n=== Initializing Model ===")
    model = MultiTaskVegetationModel(in_channels=6, num_classes=NUM_CLASSES).to(DEVICE)

    # Loss functions
    seg_criterion = nn.CrossEntropyLoss(ignore_index=255)  # Multi-class segmentation
    reg_criterion = nn.MSELoss()  # Coverage regression

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, NUM_EPOCHS)

    # Mixed precision for faster training and lower memory
    scaler = torch.amp.GradScaler('cuda')

    best_val_loss = float('inf')
    best_iou = 0.0

    def compute_iou(pred, target, num_classes=4):
        """Compute mean IoU for multi-class segmentation."""
        pred_class = pred.argmax(dim=1)
        ious = []
        for c in range(num_classes):
            pred_c = (pred_class == c)
            target_c = (target == c)
            intersection = (pred_c & target_c).sum().float()
            union = (pred_c | target_c).sum().float()
            if union > 0:
                ious.append((intersection / union).item())
        return np.mean(ious) if ious else 0.0

    print("\n=== Starting Training ===")
    for epoch in range(NUM_EPOCHS):
        model.train()
        train_seg_loss = 0.0
        train_reg_loss = 0.0
        train_iou = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}")
        for images, masks, coverages in pbar:
            images = images.to(DEVICE)
            masks = masks.to(DEVICE)
            coverages = coverages.to(DEVICE)

            optimizer.zero_grad()

            # Mixed precision forward pass
            with torch.amp.autocast('cuda'):
                seg_out, coverage_pred = model(images)

                # Segmentation loss
                seg_loss = seg_criterion(seg_out, masks)

                # Coverage regression loss
                reg_loss = reg_criterion(coverage_pred, coverages)

                # Combined loss (weight segmentation more initially)
                loss = seg_loss + 0.5 * reg_loss

            # Mixed precision backward pass
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            train_seg_loss += seg_loss.item()
            train_reg_loss += reg_loss.item()
            train_iou += compute_iou(seg_out.float(), masks, NUM_CLASSES)

            pbar.set_postfix({
                'seg': seg_loss.item(),
                'reg': reg_loss.item(),
                'lr': scheduler.get_last_lr()[0]
            })

        train_seg_loss /= len(train_loader)
        train_reg_loss /= len(train_loader)
        train_iou /= len(train_loader)

        # Validation
        model.eval()
        val_seg_loss = 0.0
        val_reg_loss = 0.0
        val_iou = 0.0

        with torch.no_grad():
            for images, masks, coverages in val_loader:
                images = images.to(DEVICE)
                masks = masks.to(DEVICE)
                coverages = coverages.to(DEVICE)

                with torch.amp.autocast('cuda'):
                    seg_out, coverage_pred = model(images)
                    seg_loss = seg_criterion(seg_out, masks)
                    reg_loss = reg_criterion(coverage_pred, coverages)

                val_seg_loss += seg_loss.item()
                val_reg_loss += reg_loss.item()
                val_iou += compute_iou(seg_out.float(), masks, NUM_CLASSES)

        val_seg_loss /= len(val_loader)
        val_reg_loss /= len(val_loader)
        val_iou /= len(val_loader)
        val_total_loss = val_seg_loss + 0.5 * val_reg_loss

        scheduler.step()

        print(f"Epoch {epoch+1}: Train Seg={train_seg_loss:.4f} Reg={train_reg_loss:.4f} IoU={train_iou:.4f} | "
              f"Val Seg={val_seg_loss:.4f} Reg={val_reg_loss:.4f} IoU={val_iou:.4f}")

        # Save best model
        if val_total_loss < best_val_loss:
            best_val_loss = val_total_loss
            best_iou = val_iou
            print(f"  New best! Loss={val_total_loss:.4f}, IoU={val_iou:.4f}")

            # Save full model
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_total_loss,
                'val_iou': val_iou,
            }, OUTPUT_DIR / "multiclass_segmentation_best.pth")

            # Save just encoder (for fine-tuning)
            torch.save(
                model.get_encoder_state_dict(),
                OUTPUT_DIR / "convnext_multiclass_encoder.pth"
            )

            # Save regression head too (optional transfer)
            torch.save(
                model.get_regression_head_state_dict(),
                OUTPUT_DIR / "coverage_regression_head.pth"
            )

        if (epoch + 1) % 10 == 0:
            vol.commit()

    vol.commit()

    print(f"\n{'='*60}")
    print(f"Training Complete!")
    print(f"Best Val Loss: {best_val_loss:.4f}")
    print(f"Best Val IoU: {best_iou:.4f}")
    print(f"Encoder saved to: {OUTPUT_DIR / 'convnext_multiclass_encoder.pth'}")
    print(f"{'='*60}")

    return {
        'best_val_loss': best_val_loss,
        'best_iou': best_iou,
        'total_images': len(train_dataset) + len(val_dataset)
    }


if __name__ == "__main__":
    with app.run():
        result = pretrain_multiclass.remote()
        print(f"\nResult: {result}")
