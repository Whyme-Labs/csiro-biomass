"""
Pretrain ConvNeXt on Vegetation Segmentation (VegAnn)
=====================================================
Phase 1: Learn vegetation vs background segmentation
Then transfer encoder to biomass prediction.
"""
import modal

app = modal.App("pretrain-vegetation")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1-mesa-glx", "libglib2.0-0")
    .pip_install(
        "torch==2.6.0", "torchvision",
        extra_options="--index-url https://download.pytorch.org/whl/cu124"
    )
    .pip_install(
        "timm", "opencv-python-headless", "pandas", "numpy<2",
        "tqdm", "pillow", "albumentations", "datasets"
    )
)

vol = modal.Volume.from_name("biomass-data", create_if_missing=True)


@app.function(
    image=image,
    gpu="A100",
    timeout=14400,  # 4 hours
    volumes={"/data": vol}
)
def pretrain_segmentation():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    import timm
    import cv2
    import numpy as np
    from pathlib import Path
    from PIL import Image
    from tqdm import tqdm
    from datasets import load_dataset
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    DATA_DIR = Path("/data")
    OUTPUT_DIR = DATA_DIR / "pretrained_vegetation"
    OUTPUT_DIR.mkdir(exist_ok=True)

    DEVICE = "cuda"
    IMAGE_SIZE = 512
    BATCH_SIZE = 16
    NUM_EPOCHS = 30
    LR = 1e-4

    print("=" * 60)
    print("VEGETATION SEGMENTATION PRETRAINING")
    print("=" * 60)

    # =========================================
    # Load VegAnn Dataset
    # =========================================
    print("\nLoading VegAnn from HuggingFace...")
    vegann = load_dataset("simonMadec/VegAnn")
    print(f"VegAnn: {len(vegann['train'])} images")

    # =========================================
    # Augmentations
    # =========================================
    train_transform = A.Compose([
        A.RandomResizedCrop(IMAGE_SIZE, IMAGE_SIZE, scale=(0.5, 1.0)),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1, p=0.5),
        A.GaussianBlur(blur_limit=(3, 7), p=0.3),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])

    val_transform = A.Compose([
        A.Resize(IMAGE_SIZE, IMAGE_SIZE),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ])

    # =========================================
    # Dataset Class
    # =========================================
    class VegAnnDataset(Dataset):
        def __init__(self, hf_dataset, transform=None):
            self.dataset = hf_dataset
            self.transform = transform

        def __len__(self):
            return len(self.dataset)

        def __getitem__(self, idx):
            sample = self.dataset[idx]

            # Get image and mask
            image = np.array(sample['image'].convert('RGB'))
            mask = np.array(sample['mask'].convert('L'))

            # VegAnn mask: 0=background, 255=vegetation
            # Convert to binary: 0 or 1
            mask = (mask > 127).astype(np.float32)

            if self.transform:
                transformed = self.transform(image=image, mask=mask)
                image = transformed['image']
                mask = transformed['mask']

            return image, mask.unsqueeze(0)  # Add channel dim to mask

    # Split into train/val (90/10)
    n_train = int(0.9 * len(vegann['train']))
    train_indices = list(range(n_train))
    val_indices = list(range(n_train, len(vegann['train'])))

    train_dataset = VegAnnDataset(
        vegann['train'].select(train_indices),
        transform=train_transform
    )
    val_dataset = VegAnnDataset(
        vegann['train'].select(val_indices),
        transform=val_transform
    )

    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    # =========================================
    # Model: ConvNeXt Encoder + Segmentation Decoder
    # =========================================
    class SegmentationModel(nn.Module):
        def __init__(self, encoder_name="convnext_base.fb_in22k_ft_in1k"):
            super().__init__()

            # Encoder (ConvNeXt)
            self.encoder = timm.create_model(
                encoder_name,
                pretrained=True,
                features_only=True,
                out_indices=[1, 2, 3, 4]  # Multi-scale features
            )

            # Get feature dimensions
            with torch.no_grad():
                dummy = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)
                features = self.encoder(dummy)
                self.feat_dims = [f.shape[1] for f in features]
                print(f"Encoder feature dims: {self.feat_dims}")

            # Simple decoder (FPN-style)
            self.lateral_convs = nn.ModuleList([
                nn.Conv2d(dim, 256, 1) for dim in self.feat_dims
            ])

            self.output_convs = nn.ModuleList([
                nn.Conv2d(256, 256, 3, padding=1) for _ in self.feat_dims
            ])

            # Final prediction head
            self.head = nn.Sequential(
                nn.Conv2d(256, 64, 3, padding=1),
                nn.BatchNorm2d(64),
                nn.ReLU(inplace=True),
                nn.Conv2d(64, 1, 1)  # Binary segmentation
            )

        def forward(self, x):
            # Get multi-scale features
            features = self.encoder(x)

            # FPN-style decoder (top-down)
            laterals = [conv(f) for conv, f in zip(self.lateral_convs, features)]

            # Top-down pathway
            for i in range(len(laterals) - 1, 0, -1):
                laterals[i-1] = laterals[i-1] + F.interpolate(
                    laterals[i], size=laterals[i-1].shape[2:], mode='bilinear', align_corners=False
                )

            # Apply output convs
            outputs = [conv(lat) for conv, lat in zip(self.output_convs, laterals)]

            # Use highest resolution feature
            out = outputs[0]

            # Upsample to original size
            out = F.interpolate(out, size=(IMAGE_SIZE, IMAGE_SIZE), mode='bilinear', align_corners=False)

            # Final prediction
            out = self.head(out)

            return out

        def get_encoder_state_dict(self):
            """Return encoder weights for transfer."""
            return self.encoder.state_dict()

    # =========================================
    # Training
    # =========================================
    print("\nInitializing model...")
    model = SegmentationModel().to(DEVICE)

    # Loss and optimizer
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, NUM_EPOCHS)

    best_iou = 0.0

    def compute_iou(pred, target, threshold=0.5):
        pred_binary = (torch.sigmoid(pred) > threshold).float()
        intersection = (pred_binary * target).sum()
        union = pred_binary.sum() + target.sum() - intersection
        return (intersection / (union + 1e-8)).item()

    print("\nStarting training...")
    for epoch in range(NUM_EPOCHS):
        # Training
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

        # Save best model
        if val_iou > best_iou:
            best_iou = val_iou
            print(f"  New best IoU: {best_iou:.4f}")

            # Save full model
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_iou': val_iou,
            }, OUTPUT_DIR / "segmentation_model_best.pth")

            # Save encoder only (for transfer)
            torch.save(
                model.get_encoder_state_dict(),
                OUTPUT_DIR / "convnext_vegetation_encoder.pth"
            )

        # Periodic save
        if (epoch + 1) % 10 == 0:
            vol.commit()

    # Final save
    vol.commit()

    print(f"\nTraining complete! Best IoU: {best_iou:.4f}")
    print(f"Encoder saved to: {OUTPUT_DIR / 'convnext_vegetation_encoder.pth'}")

    return {'best_iou': best_iou}


if __name__ == "__main__":
    with app.run():
        result = pretrain_segmentation.remote()
        print(f"\nResult: {result}")
