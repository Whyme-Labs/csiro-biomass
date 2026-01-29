"""
Pretrain ConvNeXt on Combined Vegetation Datasets
==================================================
VegAnn (3.7k) + GrassClover (8k) = 12k+ images for robust pretraining.

VegAnn: Multi-crop vegetation segmentation from HuggingFace
GrassClover: Grass/clover/weed/soil segmentation from Kaggle
"""
import modal

app = modal.App("pretrain-combined-vegetation")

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
    timeout=21600,  # 6 hours
    volumes={"/data": vol}
)
def pretrain_combined():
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
    import os

    DATA_DIR = Path("/data")
    OUTPUT_DIR = DATA_DIR / "pretrained_combined"
    OUTPUT_DIR.mkdir(exist_ok=True)
    GRASSCLOVER_DIR = DATA_DIR / "grassclover"

    DEVICE = "cuda"
    IMAGE_SIZE = 512
    BATCH_SIZE = 16
    NUM_EPOCHS = 50
    LR = 1e-4

    print("=" * 60)
    print("COMBINED VEGETATION SEGMENTATION PRETRAINING")
    print("VegAnn (3.7k) + GrassClover (8k) = 12k+ images")
    print("=" * 60)

    # =========================================
    # Download GrassClover from Kaggle
    # =========================================
    if not GRASSCLOVER_DIR.exists():
        print("\n=== Downloading GrassClover from Kaggle ===")
        GRASSCLOVER_DIR.mkdir(exist_ok=True)

        # Download using kaggle CLI
        result = subprocess.run(
            ["kaggle", "datasets", "download", "-d", "usharengaraju/grassclover-dataset",
             "-p", str(GRASSCLOVER_DIR)],
            capture_output=True, text=True
        )
        print(result.stdout)
        if result.returncode != 0:
            print(f"Kaggle download error: {result.stderr}")

        # Extract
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
    # Augmentations
    # =========================================
    train_transform = A.Compose([
        A.RandomResizedCrop(size=(IMAGE_SIZE, IMAGE_SIZE), scale=(0.5, 1.0)),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1, p=0.5),
        A.GaussianBlur(blur_limit=(3, 7), p=0.3),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])

    val_transform = A.Compose([
        A.Resize(height=IMAGE_SIZE, width=IMAGE_SIZE),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])

    # =========================================
    # VegAnn Dataset Class
    # =========================================
    class VegAnnDataset(Dataset):
        """VegAnn: binary vegetation/background segmentation."""
        def __init__(self, hf_dataset, transform=None):
            self.dataset = hf_dataset
            self.transform = transform

        def __len__(self):
            return len(self.dataset)

        def __getitem__(self, idx):
            sample = self.dataset[idx]
            image = np.array(sample['image'].convert('RGB'))
            mask = np.array(sample['mask'].convert('L'))

            # VegAnn: 0=background, 255=vegetation -> binary
            mask = (mask > 127).astype(np.float32)

            if self.transform:
                transformed = self.transform(image=image, mask=mask)
                image = transformed['image']
                mask = transformed['mask']

            return image, mask.unsqueeze(0)

    # =========================================
    # GrassClover Dataset Class
    # =========================================
    class GrassCloverDataset(Dataset):
        """GrassClover: multi-class -> binary vegetation segmentation."""
        def __init__(self, data_dir, transform=None):
            self.data_dir = Path(data_dir)
            self.transform = transform

            # Find image and mask directories
            # GrassClover structure varies - try to find it
            self.images = []
            self.masks = []

            # Try different possible structures
            possible_image_dirs = [
                self.data_dir / "synthetic_images",
                self.data_dir / "images",
                self.data_dir / "train" / "images",
                self.data_dir / "Synthetic_Images",
            ]
            possible_mask_dirs = [
                self.data_dir / "synthetic_labels",
                self.data_dir / "masks",
                self.data_dir / "labels",
                self.data_dir / "train" / "masks",
                self.data_dir / "Synthetic_Labels",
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

            if image_dir is None or mask_dir is None:
                # Try to find any image/mask pairs
                print(f"Looking for images in {self.data_dir}...")
                all_files = list(self.data_dir.rglob("*.png")) + list(self.data_dir.rglob("*.jpg"))
                print(f"Found {len(all_files)} image files total")

                # Group by potential pairs
                for f in all_files:
                    if "label" in str(f).lower() or "mask" in str(f).lower():
                        continue
                    # Check if corresponding mask exists
                    possible_masks = [
                        f.parent / f.name.replace(".png", "_label.png"),
                        f.parent / f.name.replace(".jpg", "_label.png"),
                        f.parent.parent / "labels" / f.name,
                        f.parent.parent / "masks" / f.name,
                    ]
                    for m in possible_masks:
                        if m.exists():
                            self.images.append(f)
                            self.masks.append(m)
                            break
            else:
                # Standard structure
                image_files = sorted(list(image_dir.glob("*.png")) + list(image_dir.glob("*.jpg")))
                for img_path in image_files:
                    mask_path = mask_dir / img_path.name
                    if not mask_path.exists():
                        mask_path = mask_dir / img_path.stem + ".png"
                    if mask_path.exists():
                        self.images.append(img_path)
                        self.masks.append(mask_path)

            print(f"GrassClover: Found {len(self.images)} image-mask pairs")

        def __len__(self):
            return len(self.images)

        def __getitem__(self, idx):
            img_path = self.images[idx]
            mask_path = self.masks[idx]

            image = cv2.imread(str(img_path))
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                mask = cv2.imread(str(mask_path))
                if mask is not None:
                    # Multi-channel mask - convert to binary vegetation mask
                    # GrassClover: 0=soil, other classes are vegetation
                    mask = (mask.max(axis=-1) > 0).astype(np.float32)
                else:
                    mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.float32)
            else:
                # Single channel - soil is usually 0, vegetation is non-zero
                mask = (mask > 0).astype(np.float32)

            if self.transform:
                transformed = self.transform(image=image, mask=mask)
                image = transformed['image']
                mask = transformed['mask']

            return image, mask.unsqueeze(0)

    # =========================================
    # Create Combined Dataset
    # =========================================
    print("\n=== Creating Combined Dataset ===")

    # VegAnn split
    n_vegann = len(vegann['train'])
    n_train_vegann = int(0.9 * n_vegann)

    vegann_train = VegAnnDataset(
        vegann['train'].select(range(n_train_vegann)),
        transform=train_transform
    )
    vegann_val = VegAnnDataset(
        vegann['train'].select(range(n_train_vegann, n_vegann)),
        transform=val_transform
    )

    # GrassClover
    grassclover_full = GrassCloverDataset(GRASSCLOVER_DIR, transform=None)

    if len(grassclover_full) > 0:
        n_gc = len(grassclover_full)
        n_train_gc = int(0.9 * n_gc)

        # Create train/val splits with transforms
        class SubsetWithTransform(Dataset):
            def __init__(self, dataset, indices, transform):
                self.dataset = dataset
                self.indices = indices
                self.transform = transform

            def __len__(self):
                return len(self.indices)

            def __getitem__(self, idx):
                real_idx = self.indices[idx]
                img_path = self.dataset.images[real_idx]
                mask_path = self.dataset.masks[real_idx]

                image = cv2.imread(str(img_path))
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

                mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                if mask is None:
                    mask = cv2.imread(str(mask_path))
                    if mask is not None:
                        mask = (mask.max(axis=-1) > 0).astype(np.float32)
                    else:
                        mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.float32)
                else:
                    mask = (mask > 0).astype(np.float32)

                if self.transform:
                    transformed = self.transform(image=image, mask=mask)
                    image = transformed['image']
                    mask = transformed['mask']

                return image, mask.unsqueeze(0)

        gc_train_indices = list(range(n_train_gc))
        gc_val_indices = list(range(n_train_gc, n_gc))

        gc_train = SubsetWithTransform(grassclover_full, gc_train_indices, train_transform)
        gc_val = SubsetWithTransform(grassclover_full, gc_val_indices, val_transform)

        # Combine datasets
        train_dataset = ConcatDataset([vegann_train, gc_train])
        val_dataset = ConcatDataset([vegann_val, gc_val])

        print(f"VegAnn Train: {len(vegann_train)}, Val: {len(vegann_val)}")
        print(f"GrassClover Train: {len(gc_train)}, Val: {len(gc_val)}")
    else:
        # Just use VegAnn if GrassClover failed
        train_dataset = vegann_train
        val_dataset = vegann_val
        print("Warning: GrassClover not loaded, using VegAnn only")

    print(f"\nCOMBINED - Train: {len(train_dataset)}, Val: {len(val_dataset)}")
    print(f"Total: {len(train_dataset) + len(val_dataset)} images")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    # =========================================
    # Model: ConvNeXt Encoder + FPN Decoder
    # =========================================
    class SegmentationModel(nn.Module):
        def __init__(self, encoder_name="convnext_base.fb_in22k_ft_in1k"):
            super().__init__()

            self.encoder = timm.create_model(
                encoder_name,
                pretrained=True,
                features_only=True,
                out_indices=[0, 1, 2, 3]  # ConvNeXt has 4 stages: 0, 1, 2, 3
            )

            with torch.no_grad():
                dummy = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)
                features = self.encoder(dummy)
                self.feat_dims = [f.shape[1] for f in features]
                print(f"Encoder feature dims: {self.feat_dims}")

            # FPN decoder
            self.lateral_convs = nn.ModuleList([
                nn.Conv2d(dim, 256, 1) for dim in self.feat_dims
            ])
            self.output_convs = nn.ModuleList([
                nn.Conv2d(256, 256, 3, padding=1) for _ in self.feat_dims
            ])
            self.head = nn.Sequential(
                nn.Conv2d(256, 64, 3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 1, 1)
            )

        def forward(self, x):
            features = self.encoder(x)
            laterals = [conv(f) for conv, f in zip(self.lateral_convs, features)]

            for i in range(len(laterals) - 1, 0, -1):
                laterals[i-1] = laterals[i-1] + F.interpolate(
                    laterals[i], size=laterals[i-1].shape[2:], mode='bilinear', align_corners=False
                )

            outputs = [conv(lat) for conv, lat in zip(self.output_convs, laterals)]
            out = outputs[0]
            out = F.interpolate(out, size=(IMAGE_SIZE, IMAGE_SIZE), mode='bilinear', align_corners=False)
            out = self.head(out)
            return out

        def get_encoder_state_dict(self):
            return self.encoder.state_dict()

    # =========================================
    # Training
    # =========================================
    print("\n=== Initializing Model ===")
    model = SegmentationModel().to(DEVICE)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, NUM_EPOCHS)

    best_iou = 0.0

    def compute_iou(pred, target, threshold=0.5):
        pred_binary = (torch.sigmoid(pred) > threshold).float()
        intersection = (pred_binary * target).sum()
        union = pred_binary.sum() + target.sum() - intersection
        return (intersection / (union + 1e-8)).item()

    print("\n=== Starting Training ===")
    for epoch in range(NUM_EPOCHS):
        model.train()
        train_loss = 0.0
        train_iou = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}")
        for images, masks in pbar:
            images = images.to(DEVICE)
            masks = masks.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            train_iou += compute_iou(outputs, masks)
            pbar.set_postfix({'loss': loss.item(), 'lr': scheduler.get_last_lr()[0]})

        train_loss /= len(train_loader)
        train_iou /= len(train_loader)

        # Validation
        model.eval()
        val_loss = 0.0
        val_iou = 0.0

        with torch.no_grad():
            for images, masks in val_loader:
                images = images.to(DEVICE)
                masks = masks.to(DEVICE)
                outputs = model(images)
                loss = criterion(outputs, masks)
                val_loss += loss.item()
                val_iou += compute_iou(outputs, masks)

        val_loss /= len(val_loader)
        val_iou /= len(val_loader)
        scheduler.step()

        print(f"Epoch {epoch+1}: Train Loss={train_loss:.4f}, IoU={train_iou:.4f} | Val Loss={val_loss:.4f}, IoU={val_iou:.4f}")

        if val_iou > best_iou:
            best_iou = val_iou
            print(f"  New best IoU: {best_iou:.4f}")

            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_iou': val_iou,
            }, OUTPUT_DIR / "combined_segmentation_best.pth")

            torch.save(
                model.get_encoder_state_dict(),
                OUTPUT_DIR / "convnext_combined_encoder.pth"
            )

        if (epoch + 1) % 10 == 0:
            vol.commit()

    vol.commit()

    print(f"\n{'='*60}")
    print(f"Training Complete!")
    print(f"Best IoU: {best_iou:.4f}")
    print(f"Encoder saved to: {OUTPUT_DIR / 'convnext_combined_encoder.pth'}")
    print(f"{'='*60}")

    return {'best_iou': best_iou, 'total_images': len(train_dataset) + len(val_dataset)}


if __name__ == "__main__":
    with app.run():
        result = pretrain_combined.remote()
        print(f"\nResult: {result}")
