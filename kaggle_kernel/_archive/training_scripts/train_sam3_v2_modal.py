"""
SAM3 v2 - Improved Architecture
===============================
Key changes from feedback:
1. Hierarchical sigmoid parameterization (total -> gdm -> clover)
2. Mask-conditioned pooling (not single blended attention)
3. Soft mask aggregation (mean, not binary OR)
4. Weighted log-R² loss (matches competition metric)
"""

import modal

vol = modal.Volume.from_name("biomass-data", create_if_missing=True)
DATA_DIR = "/data"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")  # Need git to install from github
    .pip_install(
        "torch", "torchvision", "timm", "opencv-python-headless",
        "pandas", "numpy", "scikit-learn", "tqdm", "albumentations",
        "safetensors", "accelerate", "Pillow", "huggingface_hub"
    )
    .run_commands(
        # Install custom transformers with SAM3 support
        "pip install git+https://github.com/huggingface/transformers.git@main"
    )
)

app = modal.App("train-biomass-sam3-v2")


@app.function(
    image=image,
    gpu="A100",
    timeout=3600 * 3,
    volumes={DATA_DIR: vol},
)
def train_sam3_v2():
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
    from sklearn.model_selection import KFold
    from sklearn.metrics import r2_score
    import albumentations as A
    from torch.utils.data import Dataset, DataLoader

    from transformers import Sam3Processor, Sam3Model

    DEVICE = "cuda"
    IMAGE_SIZE = 384
    BATCH_SIZE = 8
    NUM_EPOCHS = 50
    LR = 1e-4
    N_FOLDS = 5

    DATA_DIR_PATH = Path(DATA_DIR)
    SAM3_WEIGHTS = DATA_DIR_PATH / "sam3_weights"

    print("="*60)
    print("SAM3 v2 - Improved Architecture")
    print("="*60)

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
        """Get SAM3 masks using SOFT aggregation (not binary OR)."""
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
                    # SOFT aggregation: mean instead of binary OR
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
    print(f"Unique images: {len(unique_images)}")

    # === Pre-compute SAM3 masks ===
    print("\n=== Pre-computing SAM3 Masks (SOFT aggregation) ===")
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

    # === Competition metric ===
    def weighted_log_r2_score(y_true, y_pred, verbose=False):
        """Competition weighted R² in log space."""
        y_true_log = np.log1p(y_true)
        y_pred_log = np.log1p(np.clip(y_pred, 0, None))

        target_names = ["Green", "Dead", "Clover", "GDM", "Total"]
        weights = [0.1, 0.1, 0.1, 0.2, 0.5]

        weighted_r2 = 0
        individual_r2 = []
        for i, (name, w) in enumerate(zip(target_names, weights)):
            r2 = r2_score(y_true_log[:, i], y_pred_log[:, i])
            individual_r2.append(r2)
            weighted_r2 += w * r2

        if verbose:
            for name, r2, w in zip(target_names, individual_r2, weights):
                print(f"    {name}: {r2:.4f} (weight={w})")
            print(f"    Weighted R²: {weighted_r2:.4f}")

        return weighted_r2, individual_r2

    # === Model Definition ===
    class MaskConditionedPooling(nn.Module):
        """
        Mask-conditioned pooling: extract features for each mask region.
        Much better than collapsing all masks into one attention map.
        """
        def __init__(self, num_masks=4):
            super().__init__()
            self.num_masks = num_masks

        def forward(self, features, masks):
            """
            Args:
                features: (B, C, H, W) backbone features
                masks: (B, num_masks, H_mask, W_mask) soft masks
            Returns:
                (B, C * (num_masks + 1) + num_masks) pooled features + mask areas
            """
            B, C, H, W = features.shape

            # Resize masks to feature map size
            masks_resized = F.interpolate(masks, size=(H, W), mode='bilinear', align_corners=False)

            # Global average pooling
            feat_global = features.mean(dim=[2, 3])  # (B, C)

            # Mask-conditioned pooling for each mask
            mask_feats = []
            mask_areas = []
            for k in range(self.num_masks):
                mask_k = masks_resized[:, k:k+1, :, :]  # (B, 1, H, W)

                # Masked average pooling
                masked = features * mask_k  # (B, C, H, W)
                mask_sum = mask_k.sum(dim=[2, 3]) + 1e-8  # (B, 1)
                feat_k = masked.sum(dim=[2, 3]) / mask_sum  # (B, C)
                mask_feats.append(feat_k)

                # Mask area (coverage)
                area_k = mask_k.mean(dim=[2, 3])  # (B, 1)
                mask_areas.append(area_k)

            # Concatenate: global + mask-specific + areas
            all_feats = [feat_global] + mask_feats + mask_areas
            return torch.cat(all_feats, dim=1)  # (B, C * 5 + 4)


    class HierarchicalSigmoidHead(nn.Module):
        """
        Hierarchical sigmoid parameterization:
        - total = softplus(t_raw)
        - gdm = total * sigmoid(r_raw)  # 0 <= gdm <= total
        - clover = gdm * sigmoid(c_raw)  # 0 <= clover <= gdm
        - green = gdm - clover
        - dead = total - gdm

        This GUARANTEES: GDM = Green + Clover, Total = Green + Dead + Clover
        """
        def __init__(self, in_features):
            super().__init__()
            self.fc = nn.Sequential(
                nn.Linear(in_features, 512),
                nn.GELU(),
                nn.Dropout(0.3),
                nn.Linear(512, 128),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(128, 3)  # t_raw, r_raw, c_raw
            )

        def forward(self, x):
            """
            Returns: (B, 5) tensor with [Green, Dead, Clover, GDM, Total]
            """
            raw = self.fc(x)  # (B, 3)
            t_raw, r_raw, c_raw = raw[:, 0], raw[:, 1], raw[:, 2]

            # Hierarchical constraints
            total = F.softplus(t_raw)  # > 0
            gdm = total * torch.sigmoid(r_raw)  # 0 <= gdm <= total
            clover = gdm * torch.sigmoid(c_raw)  # 0 <= clover <= gdm
            green = gdm - clover  # >= 0 by construction
            dead = total - gdm  # >= 0 by construction

            # Stack in target order: Green, Dead, Clover, GDM, Total
            return torch.stack([green, dead, clover, gdm, total], dim=1)


    class SAM3v2Model(nn.Module):
        """
        SAM3 v2 with:
        - Mask-conditioned pooling (not single attention)
        - Hierarchical sigmoid output (guarantees constraints)
        """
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

            # Feature dim: 1024 * 5 (global + 4 masks) + 4 (areas) = 5124
            feat_dim = 1024 * 5 + 4
            self.head = HierarchicalSigmoidHead(feat_dim)

        def forward(self, images, masks):
            features = self.backbone(images)[0]  # (B, 1024, H, W)
            pooled = self.mask_pool(features, masks)  # (B, 5124)
            output = self.head(pooled)  # (B, 5)
            return output


    # === Loss function (matches competition metric) ===
    class WeightedLogLoss(nn.Module):
        """
        Weighted MSE loss in log1p space.
        Weights: Green=0.1, Dead=0.1, Clover=0.1, GDM=0.2, Total=0.5
        """
        def __init__(self):
            super().__init__()
            self.weights = torch.tensor([0.1, 0.1, 0.1, 0.2, 0.5])

        def forward(self, pred, target):
            # Log transform
            pred_log = torch.log1p(pred)
            target_log = torch.log1p(target)

            # Weighted MSE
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

    def load_image_and_masks(img_path, masks_cache, transform=None, is_train=True):
        full_path = DATA_DIR_PATH / img_path
        img = cv2.imread(str(full_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

        masks = masks_cache[img_path]

        if is_train and transform:
            masks_list = [masks[i] for i in range(masks.shape[0])]
            transformed = transform(image=img, masks=masks_list)
            img = transformed['image']
            masks = np.stack(transformed['masks'], axis=0)

        img = img.astype(np.float32) / 255.0
        img = (img - MEAN) / STD
        img = np.transpose(img, (2, 0, 1)).astype(np.float32)

        return torch.tensor(img), torch.tensor(masks)


    class BiomassDataset(Dataset):
        def __init__(self, df, masks_cache, transform=None, is_train=True):
            self.df = df
            self.masks_cache = masks_cache
            self.transform = transform
            self.is_train = is_train

        def __len__(self):
            return len(self.df)

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            img_path = row['image_path']

            img, masks = load_image_and_masks(
                img_path, self.masks_cache, self.transform, self.is_train
            )

            # Targets: Green, Dead, Clover, GDM, Total
            targets = torch.tensor([
                row['Dry_Green_g'],
                row['Dry_Dead_g'],
                row['Dry_Clover_g'],
                row['GDM_g'],
                row['Dry_Total_g']
            ], dtype=torch.float32)

            return img, masks, targets


    # === Training ===
    print("\n=== Starting Training ===")

    kfold = KFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    fold_scores = []

    for fold, (train_idx, val_idx) in enumerate(kfold.split(merged_df)):
        print(f"\n{'='*60}")
        print(f"Fold {fold+1}/{N_FOLDS}: Train={len(train_idx)}, Val={len(val_idx)}")
        print(f"{'='*60}")

        train_df_fold = merged_df.iloc[train_idx].reset_index(drop=True)
        val_df_fold = merged_df.iloc[val_idx].reset_index(drop=True)

        train_dataset = BiomassDataset(train_df_fold, masks_cache, train_transform, is_train=True)
        val_dataset = BiomassDataset(val_df_fold, masks_cache, None, is_train=False)

        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

        model = SAM3v2Model().to(DEVICE)
        criterion = WeightedLogLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)

        best_val_score = -float('inf')
        best_model_state = None
        patience = 12
        patience_counter = 0

        for epoch in range(NUM_EPOCHS):
            # Training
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

            # Validation
            model.eval()
            all_preds = []
            all_targets = []

            with torch.no_grad():
                for imgs, masks, targets in val_loader:
                    imgs = imgs.to(DEVICE)
                    masks = masks.to(DEVICE)

                    preds = model(imgs, masks)
                    all_preds.append(preds.cpu().numpy())
                    all_targets.append(targets.numpy())

            all_preds = np.concatenate(all_preds)
            all_targets = np.concatenate(all_targets)

            val_score, _ = weighted_log_r2_score(all_targets, all_preds)

            print(f"Epoch {epoch+1}/{NUM_EPOCHS}: Train Loss={train_loss:.4f}, Val R²={val_score:.4f}")

            if val_score > best_val_score:
                best_val_score = val_score
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1

            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

            scheduler.step()

        print(f"\nFold {fold+1} Best Val R²: {best_val_score:.4f}")
        fold_scores.append(best_val_score)

        # Save model
        save_path = DATA_DIR_PATH / f"sam3_v2_fold{fold}.pth"
        torch.save(best_model_state, save_path)
        vol.commit()
        print(f"Saved model to {save_path}")

        # Cleanup
        del model, optimizer, scheduler
        gc.collect()
        torch.cuda.empty_cache()

    # === Final Results ===
    print("\n" + "="*60)
    print("FINAL RESULTS - SAM3 v2")
    print("="*60)
    print(f"5-Fold CV Scores: {fold_scores}")
    print(f"Mean CV: {np.mean(fold_scores):.4f} ± {np.std(fold_scores):.4f}")


@app.local_entrypoint()
def main():
    train_sam3_v2.remote()
