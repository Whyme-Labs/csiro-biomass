"""
SAM3 + ConvNeXt-Large with Vegetation Indices
==============================================
Combines:
1. SAM3 spatial attention (0.61 LB)
2. ConvNeXt-Large backbone (0.57 standalone)
3. 6-channel input (RGB + ExG + VARI + GLI) - proven effective
4. Target normalization for stable training
5. Stronger regularization
"""
import modal

app = modal.App("sam3-convnext-large-biomass")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1-mesa-glx", "libglib2.0-0", "git")
    .pip_install(
        "torch==2.5.0", "torchvision",
        extra_options="--index-url https://download.pytorch.org/whl/cu121"
    )
    .pip_install(
        "accelerate", "timm", "opencv-python-headless", "pandas", "numpy<2",
        "tqdm", "scikit-learn", "albumentations", "safetensors"
    )
    .run_commands(
        "pip install git+https://github.com/huggingface/transformers.git"
    )
)

vol = modal.Volume.from_name("biomass-data", create_if_missing=True)


@app.function(
    image=image,
    gpu="A100",
    timeout=21600,
    volumes={"/data": vol}
)
def train_sam3_convnext_large():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import timm
    import cv2
    import pandas as pd
    import numpy as np
    from pathlib import Path
    from tqdm import tqdm
    from sklearn.model_selection import KFold
    from sklearn.metrics import r2_score
    import albumentations as A
    import gc
    from PIL import Image

    DATA_DIR = Path("/data")
    SAM3_WEIGHTS = DATA_DIR / "sam3_weights"
    DEVICE = "cuda"
    IMAGE_SIZE = 384

    TARGET_COLS = ['Dry_Green_g', 'Dry_Dead_g', 'Dry_Clover_g', 'GDM_g', 'Dry_Total_g']

    # Load SAM3
    print("Loading SAM 3 model...")
    from transformers import Sam3Processor, Sam3Model

    sam3_model = Sam3Model.from_pretrained(str(SAM3_WEIGHTS)).to(DEVICE)
    sam3_processor = Sam3Processor.from_pretrained(str(SAM3_WEIGHTS))
    sam3_model.eval()
    print("SAM 3 loaded!")

    CONCEPT_PROMPTS = {
        "grass": "green grass",
        "clover": "clover plant",
        "dead": "dead brown vegetation",
        "plant": "plant vegetation"
    }

    def get_sam3_masks(image_np):
        """Get SAM3 segmentation masks for vegetation concepts."""
        pil_image = Image.fromarray(image_np)
        masks_dict = {}

        for category, prompt in CONCEPT_PROMPTS.items():
            try:
                inputs = sam3_processor(images=pil_image, text=prompt, return_tensors="pt").to(DEVICE)
                with torch.no_grad():
                    outputs = sam3_model(**inputs)

                results = sam3_processor.post_process_instance_segmentation(
                    outputs,
                    threshold=0.3,
                    mask_threshold=0.5,
                    target_sizes=[(IMAGE_SIZE, IMAGE_SIZE)]
                )[0]

                if len(results["masks"]) > 0:
                    combined_mask = results["masks"].any(dim=0).float().cpu().numpy()
                else:
                    combined_mask = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)

                masks_dict[category] = combined_mask
            except Exception as e:
                masks_dict[category] = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)

        return masks_dict

    def compute_vegetation_indices(img_rgb):
        """Compute vegetation indices from RGB image."""
        r = img_rgb[:, :, 0].astype(np.float32)
        g = img_rgb[:, :, 1].astype(np.float32)
        b = img_rgb[:, :, 2].astype(np.float32)

        # Avoid division by zero
        eps = 1e-6

        # Excess Green Index (ExG)
        exg = 2 * g - r - b
        exg = np.clip(exg / 510.0 + 0.5, 0, 1)  # Normalize to [0, 1]

        # VARI (Visible Atmospherically Resistant Index)
        vari = (g - r) / (g + r - b + eps)
        vari = np.clip(vari / 2.0 + 0.5, 0, 1)  # Normalize to [0, 1]

        # GLI (Green Leaf Index)
        gli = (2 * g - r - b) / (2 * g + r + b + eps)
        gli = np.clip(gli / 2.0 + 0.5, 0, 1)  # Normalize to [0, 1]

        return exg, vari, gli

    # Load data
    print("\n=== Loading Data ===")
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    pivot_df = train_df.pivot_table(
        index=["image_path"], columns="target_name", values="target"
    ).reset_index()

    images_df = train_df.drop_duplicates('image_path')[['image_path', 'State', 'Species']].reset_index(drop=True)
    merged_df = pd.merge(images_df, pivot_df, on='image_path')

    unique_images = merged_df["image_path"].tolist()
    print(f"Unique images: {len(unique_images)}")

    # Target statistics for normalization
    target_mean = torch.tensor([merged_df[col].mean() for col in TARGET_COLS], dtype=torch.float32)
    target_std = torch.tensor([merged_df[col].std() for col in TARGET_COLS], dtype=torch.float32)
    print(f"Target means: {target_mean.numpy()}")
    print(f"Target stds: {target_std.numpy()}")

    # Pre-compute SAM3 masks
    print("\n=== Pre-computing SAM3 Masks ===")
    masks_cache = {}

    for i, img_path in enumerate(tqdm(unique_images)):
        full_path = DATA_DIR / img_path
        img = cv2.imread(str(full_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

        masks = get_sam3_masks(img)

        stacked = np.stack([
            masks['grass'],
            masks['clover'],
            masks['dead'],
            masks['plant']
        ], axis=0).astype(np.float32)

        masks_cache[img_path] = stacked

        if (i + 1) % 100 == 0:
            print(f"  Processed {i+1}/{len(unique_images)}")
            torch.cuda.empty_cache()

    print(f"Cached masks for {len(masks_cache)} images")

    # Free SAM3 model
    del sam3_model, sam3_processor
    gc.collect()
    torch.cuda.empty_cache()

    def weighted_r2_score(y_true, y_pred, verbose=False):
        """Competition weighted R² in log space"""
        y_true_log = np.log1p(y_true)
        y_pred_log = np.log1p(np.clip(y_pred, 0, None))

        target_names = ["Green", "Dead", "Clover", "GDM", "Total"]
        weights = [0.1, 0.1, 0.1, 0.2, 0.5]

        individual_r2 = []
        weighted_r2 = 0
        for i, (name, w) in enumerate(zip(target_names, weights)):
            r2 = r2_score(y_true_log[:, i], y_pred_log[:, i])
            individual_r2.append(r2)
            weighted_r2 += w * r2

        if verbose:
            print(f"    Per-target R² (log-space):")
            for name, r2, w in zip(target_names, individual_r2, weights):
                print(f"      {name}: {r2:.4f} (weight={w})")
            print(f"    Weighted R²: {weighted_r2:.4f}")

        return weighted_r2, individual_r2

    class SpatialAttentionModule(nn.Module):
        """Use SAM3 masks to create spatial attention for feature maps."""
        def __init__(self, num_masks=4, feature_size=12):
            super().__init__()
            self.feature_size = feature_size
            self.mask_weights = nn.Parameter(torch.ones(num_masks) / num_masks)

            self.refine = nn.Sequential(
                nn.Conv2d(1, 16, 3, padding=1),
                nn.GELU(),
                nn.Conv2d(16, 1, 1),
                nn.Sigmoid()
            )

        def forward(self, masks):
            weights = F.softmax(self.mask_weights, dim=0)
            combined = (masks * weights.view(1, -1, 1, 1)).sum(dim=1, keepdim=True)
            combined = F.interpolate(combined, size=(self.feature_size, self.feature_size), mode='bilinear', align_corners=False)
            attention = self.refine(combined)
            attention = 0.5 + 0.5 * attention
            return attention

    class SAM3ConvNeXtLarge(nn.Module):
        """
        ConvNeXt-Large with:
        - 6-channel input (RGB + vegetation indices)
        - SAM3 spatial attention
        - Target normalization
        """
        def __init__(self, num_targets=5, dropout=0.4):
            super().__init__()

            # ConvNeXt-Large backbone with modified first conv for 6 channels
            self.backbone = timm.create_model(
                "convnext_large.fb_in22k_ft_in1k",
                pretrained=True,
                num_classes=0,
                features_only=True,
                out_indices=[3]
            )

            # Modify first conv to accept 6 channels
            old_conv = self.backbone.stem[0]
            self.backbone.stem[0] = nn.Conv2d(
                6, old_conv.out_channels,
                kernel_size=old_conv.kernel_size,
                stride=old_conv.stride,
                padding=old_conv.padding
            )

            # Copy RGB weights, initialize extra channels
            with torch.no_grad():
                self.backbone.stem[0].weight[:, :3] = old_conv.weight
                self.backbone.stem[0].weight[:, 3:] = old_conv.weight.mean(dim=1, keepdim=True).expand(-1, 3, -1, -1)

            # Feature map size for ConvNeXt-Large at 384x384 input
            self.spatial_attention = SpatialAttentionModule(num_masks=4, feature_size=12)

            self.pool = nn.AdaptiveAvgPool2d(1)

            feat_dim = 1536  # ConvNeXt-Large stage 3 features
            self.head = nn.Sequential(
                nn.Flatten(),
                nn.Dropout(dropout),
                nn.Linear(feat_dim, 512),
                nn.LayerNorm(512),
                nn.GELU(),
                nn.Dropout(dropout * 0.5),
                nn.Linear(512, 128),
                nn.LayerNorm(128),
                nn.GELU(),
                nn.Linear(128, num_targets)
            )

        def forward(self, images, masks):
            features = self.backbone(images)[0]
            attention = self.spatial_attention(masks)
            features = features * attention
            pooled = self.pool(features)
            output = self.head(pooled)
            return output

    # Augmentations
    MEAN = np.array([0.485, 0.456, 0.406, 0.5, 0.5, 0.5])
    STD = np.array([0.229, 0.224, 0.225, 0.25, 0.25, 0.25])

    train_transform = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05, p=0.7),
    ])

    def load_image_and_masks(img_path, masks_cache, transform=None, is_train=True):
        """Load 6-channel image and corresponding masks."""
        full_path = DATA_DIR / img_path
        img = cv2.imread(str(full_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

        # Compute vegetation indices
        exg, vari, gli = compute_vegetation_indices(img)

        # Stack RGB + indices -> 6 channels
        img_6ch = np.dstack([img, (exg * 255).astype(np.uint8),
                             (vari * 255).astype(np.uint8),
                             (gli * 255).astype(np.uint8)])

        masks = masks_cache[img_path]

        if is_train and transform:
            masks_list = [masks[i] for i in range(masks.shape[0])]
            # Apply to RGB only, recompute indices after
            transformed = transform(image=img, masks=masks_list)
            img_aug = transformed['image']
            masks = np.stack(transformed['masks'], axis=0)

            # Recompute indices on augmented image
            exg_aug, vari_aug, gli_aug = compute_vegetation_indices(img_aug)
            img_6ch = np.dstack([img_aug, (exg_aug * 255).astype(np.uint8),
                                 (vari_aug * 255).astype(np.uint8),
                                 (gli_aug * 255).astype(np.uint8)])

        # Normalize
        img_6ch = img_6ch.astype(np.float32) / 255.0
        img_6ch = (img_6ch - MEAN) / STD
        img_6ch = np.transpose(img_6ch, (2, 0, 1)).astype(np.float32)

        return torch.tensor(img_6ch), torch.tensor(masks)

    # Prepare targets
    y_full = np.column_stack([merged_df[col].values for col in TARGET_COLS])

    # Random 5-Fold CV
    print("\n=== Training SAM3 + ConvNeXt-Large (6ch) ===")
    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = []
    all_indices = list(range(len(unique_images)))

    for fold, (train_idx, val_idx) in enumerate(kfold.split(all_indices)):
        print(f"\n{'='*60}")
        print(f"Fold {fold+1}/5: Train={len(train_idx)}, Val={len(val_idx)}")
        print("="*60)

        model = SAM3ConvNeXtLarge(num_targets=5, dropout=0.4).to(DEVICE)

        # Parameter count
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Trainable params: {trainable:,}")

        optimizer = torch.optim.AdamW([
            {"params": model.backbone.parameters(), "lr": 5e-6},
            {"params": model.spatial_attention.parameters(), "lr": 1e-4},
            {"params": model.head.parameters(), "lr": 5e-4}
        ], weight_decay=0.05)

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)
        criterion = nn.HuberLoss()
        scaler = torch.amp.GradScaler()

        best_val_r2 = -float("inf")
        best_model_state = None
        patience = 12
        patience_counter = 0

        train_idx_arr = np.array(train_idx)
        target_mean_gpu = target_mean.to(DEVICE)
        target_std_gpu = target_std.to(DEVICE)

        for epoch in range(60):
            model.train()
            train_loss = 0
            np.random.shuffle(train_idx_arr)

            for i in range(0, len(train_idx_arr), 8):
                batch_idx = train_idx_arr[i:i+8]

                images_list = []
                masks_list = []
                for j in batch_idx:
                    img, mask = load_image_and_masks(unique_images[j], masks_cache, train_transform, is_train=True)
                    images_list.append(img)
                    masks_list.append(mask)

                images = torch.stack(images_list).to(DEVICE)
                masks = torch.stack(masks_list).to(DEVICE)
                targets = torch.tensor(y_full[batch_idx], dtype=torch.float32).to(DEVICE)

                # Normalize targets
                targets_norm = (targets - target_mean_gpu) / (target_std_gpu + 1e-8)

                optimizer.zero_grad()

                with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                    outputs = model(images, masks)
                    loss = criterion(outputs, targets_norm)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()

                train_loss += loss.item()

            scheduler.step()

            # Validation
            model.eval()
            val_preds = []

            with torch.no_grad():
                for i in range(0, len(val_idx), 8):
                    batch_idx = val_idx[i:i+8]

                    images_list = []
                    masks_list = []
                    for j in batch_idx:
                        img, mask = load_image_and_masks(unique_images[j], masks_cache, None, is_train=False)
                        images_list.append(img)
                        masks_list.append(mask)

                    images = torch.stack(images_list).to(DEVICE)
                    masks = torch.stack(masks_list).to(DEVICE)

                    with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                        outputs = model(images, masks)

                    # Denormalize
                    outputs = outputs * target_std_gpu + target_mean_gpu
                    val_preds.append(outputs.cpu().numpy())

            val_preds = np.vstack(val_preds)
            val_preds = np.clip(val_preds, 0, None)
            y_val = y_full[val_idx]

            val_r2, _ = weighted_r2_score(y_val, val_preds, verbose=(epoch % 10 == 0))

            if epoch % 10 == 0:
                avg_loss = train_loss / (len(train_idx) / 8)
                print(f"  Epoch {epoch+1}: loss={avg_loss:.4f}, R²={val_r2:.4f}")

            if val_r2 > best_val_r2:
                best_val_r2 = val_r2
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"  Early stopping at epoch {epoch+1}")
                    break

        cv_scores.append(best_val_r2)
        print(f"\n  Fold {fold+1} Best R²: {best_val_r2:.4f}")

        # Save model
        save_path = DATA_DIR / f"sam3_convnext_large_fold{fold}.pth"
        torch.save({
            'model_state': best_model_state,
            'target_mean': target_mean,
            'target_std': target_std,
            'fold_r2': best_val_r2,
        }, save_path)

        del model, best_model_state
        gc.collect()
        torch.cuda.empty_cache()

    # Summary
    print("\n" + "="*60)
    print("SAM3 + ConvNeXt-Large (6ch) RESULTS")
    print("="*60)
    for i, score in enumerate(cv_scores):
        print(f"  Fold {i+1}: {score:.4f}")

    cv_mean = np.mean(cv_scores)
    cv_std = np.std(cv_scores)
    print(f"\n  Mean CV: {cv_mean:.4f} ± {cv_std:.4f}")

    print("\n  Comparison:")
    print("  SAM3 Attention (Base, RGB):    CV=0.74, LB=0.61")
    print("  ConvNeXt-Large (6ch):          LB=0.57")
    print(f"  SAM3 + ConvNeXt-Large (6ch):   CV={cv_mean:.4f}")

    vol.commit()

    return {'cv_scores': cv_scores, 'cv_mean': float(cv_mean), 'cv_std': float(cv_std)}


if __name__ == "__main__":
    with modal.enable_output():
        with app.run():
            result = train_sam3_convnext_large.remote()
            print(f"\nFinal: {result}")
