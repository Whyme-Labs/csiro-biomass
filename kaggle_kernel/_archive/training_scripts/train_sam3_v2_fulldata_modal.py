"""
SAM3 v2 - Full Data Training (No CV)
====================================
Train on ALL data - trust LB for validation.
Train 5 models with different seeds for ensemble diversity.
"""

import modal

vol = modal.Volume.from_name("biomass-data", create_if_missing=True)
DATA_DIR = "/data"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "torch", "torchvision", "timm", "opencv-python-headless",
        "pandas", "numpy", "scikit-learn", "tqdm", "albumentations",
        "safetensors", "accelerate", "Pillow", "huggingface_hub"
    )
    .run_commands(
        "pip install git+https://github.com/huggingface/transformers.git@main"
    )
)

app = modal.App("train-biomass-sam3-v2-fulldata")


@app.function(
    image=image,
    gpu="A100",
    timeout=3600 * 4,
    volumes={DATA_DIR: vol},
)
def train_sam3_v2_fulldata():
    import os
    import gc
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import timm
    import cv2
    import pandas as pd
    import numpy as np
    from pathlib import Path
    from PIL import Image
    from tqdm import tqdm
    import albumentations as A
    from torch.utils.data import Dataset, DataLoader

    from transformers import Sam3Processor, Sam3Model

    DEVICE = "cuda"
    IMAGE_SIZE = 384
    BATCH_SIZE = 8
    NUM_EPOCHS = 30  # Fixed epochs, no early stopping
    LR = 1e-4
    N_MODELS = 5  # Train 5 models with different seeds

    DATA_DIR_PATH = Path(DATA_DIR)
    SAM3_WEIGHTS = DATA_DIR_PATH / "sam3_weights"

    print("="*60)
    print("SAM3 v2 - FULL DATA TRAINING")
    print("="*60)
    print("Training on ALL data - no validation split")
    print(f"Will train {N_MODELS} models with different seeds")

    # === Load SAM3 for mask generation ===
    print("\n=== Loading SAM3 Model ===")
    sam3_model = Sam3Model.from_pretrained(str(SAM3_WEIGHTS)).to(DEVICE)
    sam3_processor = Sam3Processor.from_pretrained(str(SAM3_WEIGHTS))
    sam3_model.eval()
    print("SAM3 loaded!")

    CONCEPT_PROMPTS = {
        "grass": "green grass",
        "clover": "clover plant",
        "dead": "dead brown vegetation",
        "plant": "plant vegetation"
    }

    def get_sam3_masks_soft(image_np):
        """Get SAM3 masks using SOFT aggregation."""
        pil_image = Image.fromarray(image_np)
        masks_dict = {}

        for category, prompt in CONCEPT_PROMPTS.items():
            try:
                inputs = sam3_processor(images=pil_image, text=prompt, return_tensors="pt").to(DEVICE)
                with torch.no_grad():
                    outputs = sam3_model(**inputs)

                results = sam3_processor.post_process_instance_segmentation(
                    outputs, threshold=0.3, mask_threshold=0.5,
                    target_sizes=[(IMAGE_SIZE, IMAGE_SIZE)]
                )[0]

                if len(results["masks"]) > 0:
                    soft_mask = results["masks"].float().mean(dim=0).cpu().numpy()
                else:
                    soft_mask = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)

                masks_dict[category] = soft_mask

            except Exception as e:
                print(f"Error with prompt '{prompt}': {e}")
                masks_dict[category] = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)

        return masks_dict

    # === Load data ===
    print("\n=== Loading Data ===")
    train_df = pd.read_csv(DATA_DIR_PATH / "train.csv")
    pivot_df = train_df.pivot_table(
        index=["image_path"], columns="target_name", values="target"
    ).reset_index()

    images_df = train_df.drop_duplicates('image_path')[
        ['image_path', 'State', 'Species']
    ].reset_index(drop=True)
    merged_df = pd.merge(images_df, pivot_df, on='image_path')

    unique_images = merged_df["image_path"].tolist()
    print(f"Total training images: {len(unique_images)}")

    # === Pre-compute SAM3 masks ===
    print("\n=== Pre-computing SAM3 Masks ===")
    masks_cache = {}
    for i, img_path in enumerate(tqdm(unique_images)):
        full_path = DATA_DIR_PATH / img_path
        img = cv2.imread(str(full_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

        masks = get_sam3_masks_soft(img)
        stacked = np.stack([
            masks['grass'], masks['clover'], masks['dead'], masks['plant']
        ], axis=0).astype(np.float32)
        masks_cache[img_path] = stacked

        if (i + 1) % 50 == 0:
            torch.cuda.empty_cache()

    print(f"Cached masks for {len(masks_cache)} images")

    # Free SAM3 model
    del sam3_model, sam3_processor
    gc.collect()
    torch.cuda.empty_cache()

    # === Model Definition ===
    class MaskConditionedPooling(nn.Module):
        def __init__(self, num_masks=4):
            super().__init__()
            self.num_masks = num_masks

        def forward(self, features, masks):
            B, C, H, W = features.shape
            masks_resized = F.interpolate(masks, size=(H, W), mode='bilinear', align_corners=False)
            feat_global = features.mean(dim=[2, 3])

            mask_feats = []
            mask_areas = []
            for k in range(self.num_masks):
                mask_k = masks_resized[:, k:k+1, :, :]
                masked = features * mask_k
                mask_sum = mask_k.sum(dim=[2, 3]) + 1e-8
                feat_k = masked.sum(dim=[2, 3]) / mask_sum
                mask_feats.append(feat_k)
                area_k = mask_k.mean(dim=[2, 3])
                mask_areas.append(area_k)

            all_feats = [feat_global] + mask_feats + mask_areas
            return torch.cat(all_feats, dim=1)


    class HierarchicalSigmoidHead(nn.Module):
        def __init__(self, in_features):
            super().__init__()
            self.fc = nn.Sequential(
                nn.Linear(in_features, 512),
                nn.GELU(),
                nn.Dropout(0.3),
                nn.Linear(512, 128),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(128, 3)
            )

        def forward(self, x):
            raw = self.fc(x)
            t_raw, r_raw, c_raw = raw[:, 0], raw[:, 1], raw[:, 2]

            total = F.softplus(t_raw)
            gdm = total * torch.sigmoid(r_raw)
            clover = gdm * torch.sigmoid(c_raw)
            green = gdm - clover
            dead = total - gdm

            return torch.stack([green, dead, clover, gdm, total], dim=1)


    class SAM3v2Model(nn.Module):
        def __init__(self):
            super().__init__()

            self.backbone = timm.create_model(
                "convnext_base.fb_in22k_ft_in1k",
                pretrained=True,
                num_classes=0,
                features_only=True,
                out_indices=[3]
            )

            self.mask_pool = MaskConditionedPooling(num_masks=4)
            feat_dim = 1024 * 5 + 4
            self.head = HierarchicalSigmoidHead(feat_dim)

        def forward(self, images, masks):
            features = self.backbone(images)[0]
            pooled = self.mask_pool(features, masks)
            output = self.head(pooled)
            return output


    # === Loss function ===
    class WeightedLogLoss(nn.Module):
        def __init__(self):
            super().__init__()
            self.weights = torch.tensor([0.1, 0.1, 0.1, 0.2, 0.5])

        def forward(self, pred, target):
            pred_log = torch.log1p(pred)
            target_log = torch.log1p(target)
            weights = self.weights.to(pred.device)
            mse = (pred_log - target_log) ** 2
            weighted_mse = (mse * weights).sum(dim=1).mean()
            return weighted_mse


    # === Dataset ===
    MEAN = np.array([0.485, 0.456, 0.406])
    STD = np.array([0.229, 0.224, 0.225])

    train_transform = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05, p=0.5),
    ])

    def load_image_and_masks(img_path, masks_cache, transform=None):
        full_path = DATA_DIR_PATH / img_path
        img = cv2.imread(str(full_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

        masks = masks_cache[img_path]

        if transform:
            masks_list = [masks[i] for i in range(masks.shape[0])]
            transformed = transform(image=img, masks=masks_list)
            img = transformed['image']
            masks = np.stack(transformed['masks'], axis=0)

        img = img.astype(np.float32) / 255.0
        img = (img - MEAN) / STD
        img = np.transpose(img, (2, 0, 1)).astype(np.float32)

        return torch.tensor(img), torch.tensor(masks)


    class BiomassDataset(Dataset):
        def __init__(self, df, masks_cache, transform=None):
            self.df = df
            self.masks_cache = masks_cache
            self.transform = transform

        def __len__(self):
            return len(self.df)

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            img_path = row['image_path']

            img, masks = load_image_and_masks(img_path, self.masks_cache, self.transform)

            targets = torch.tensor([
                row['Dry_Green_g'],
                row['Dry_Dead_g'],
                row['Dry_Clover_g'],
                row['GDM_g'],
                row['Dry_Total_g']
            ], dtype=torch.float32)

            return img, masks, targets


    # === Training - Full Data with Multiple Seeds ===
    print("\n=== Starting Full Data Training ===")

    for seed in range(N_MODELS):
        print(f"\n{'='*60}")
        print(f"Training Model {seed+1}/{N_MODELS} (seed={seed*42})")
        print(f"{'='*60}")

        # Set seed for reproducibility but different initialization
        torch.manual_seed(seed * 42)
        np.random.seed(seed * 42)

        train_dataset = BiomassDataset(merged_df, masks_cache, train_transform)
        train_loader = DataLoader(
            train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4
        )

        model = SAM3v2Model().to(DEVICE)
        criterion = WeightedLogLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)

        best_loss = float('inf')
        best_model_state = None

        for epoch in range(NUM_EPOCHS):
            model.train()
            train_loss = 0
            for imgs, masks, targets in train_loader:
                imgs = imgs.to(DEVICE)
                masks = masks.to(DEVICE)
                targets = targets.to(DEVICE)

                optimizer.zero_grad()
                preds = model(imgs, masks)
                loss = criterion(preds, targets)
                loss.backward()
                optimizer.step()

                train_loss += loss.item()

            train_loss /= len(train_loader)
            print(f"Epoch {epoch+1}/{NUM_EPOCHS}: Train Loss={train_loss:.4f}")

            # Save best model by training loss
            if train_loss < best_loss:
                best_loss = train_loss
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

            scheduler.step()

        print(f"\nModel {seed+1} Best Train Loss: {best_loss:.4f}")

        # Save model (use same naming for compatibility with inference)
        save_path = DATA_DIR_PATH / f"sam3_v2_fold{seed}.pth"
        torch.save(best_model_state, save_path)
        vol.commit()
        print(f"Saved model to {save_path}")

        # Cleanup
        del model, optimizer, scheduler
        gc.collect()
        torch.cuda.empty_cache()

    # === Final Results ===
    print("\n" + "="*60)
    print("FULL DATA TRAINING COMPLETE")
    print("="*60)
    print(f"Trained {N_MODELS} models on ALL {len(merged_df)} images")
    print("Models saved as sam3_v2_fold0.pth through sam3_v2_fold4.pth")
    print("Submit to Kaggle to get LB score!")


@app.local_entrypoint()
def main():
    train_sam3_v2_fulldata.remote()
