"""
SAM3 + Simple Robust Hybrid
============================
Combines the best of both approaches:
- SAM3 spatial attention (from 0.61 LB model)
- 6ch input with vegetation indices (from Simple Robust)
- Strong regularization: dropout 0.5+0.3, weight_decay 0.05
- Huber loss (robust to outliers)
- Predict 3 targets only, derive GDM and Total
- Final training on ALL data
"""
import modal

app = modal.App("sam3-simple-robust-biomass")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1-mesa-glx", "libglib2.0-0", "git")
    .pip_install(
        "torch==2.5.0", "torchvision",
        extra_options="--index-url https://download.pytorch.org/whl/cu121"
    )
    .pip_install(
        "timm", "opencv-python-headless", "pandas", "numpy<2",
        "tqdm", "scikit-learn", "albumentations"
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
def train_sam3_simple_robust():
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
    BATCH_SIZE = 16
    NUM_EPOCHS = 100
    LR = 5e-4
    WEIGHT_DECAY = 0.05  # Strong regularization
    PATIENCE = 15

    # Only predict 3 targets (derive GDM and Total)
    TARGET_COLS = ['Dry_Green_g', 'Dry_Dead_g', 'Dry_Clover_g']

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

    def compute_veg_indices(img):
        """Compute vegetation indices from RGB image."""
        img_float = img.astype(np.float32) / 255.0
        R, G, B = img_float[:,:,0], img_float[:,:,1], img_float[:,:,2]
        eps = 1e-6

        exg = np.clip((2*G - R - B + 1) / 2, 0, 1)
        vari = np.clip(((G - R) / (G + R - B + eps) + 1) / 2, 0, 1)
        gli = np.clip(((2*G - R - B) / (2*G + R + B + eps) + 1) / 2, 0, 1)

        return np.stack([img_float[:,:,0], img_float[:,:,1], img_float[:,:,2],
                        exg, vari, gli], axis=-1)

    # Load data
    print("\n=== Loading Data ===")
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    pivot_df = train_df.pivot_table(
        index=["image_path"], columns="target_name", values="target"
    ).reset_index()

    images_df = train_df.drop_duplicates('image_path')[['image_path', 'State']].reset_index(drop=True)
    merged_df = pd.merge(images_df, pivot_df, on='image_path')

    unique_images = merged_df["image_path"].tolist()
    print(f"Unique images: {len(unique_images)}")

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
            masks['grass'], masks['clover'], masks['dead'], masks['plant']
        ], axis=0).astype(np.float32)

        masks_cache[img_path] = stacked

        if (i + 1) % 100 == 0:
            torch.cuda.empty_cache()

    print(f"Cached masks for {len(masks_cache)} images")

    # Free SAM3 model
    del sam3_model, sam3_processor
    gc.collect()
    torch.cuda.empty_cache()

    def weighted_r2_score(y_true, y_pred):
        """Competition weighted R² in log space (for 3 targets)"""
        # Derive GDM and Total
        green_t, dead_t, clover_t = y_true[:, 0], y_true[:, 1], y_true[:, 2]
        green_p, dead_p, clover_p = y_pred[:, 0], y_pred[:, 1], y_pred[:, 2]

        gdm_t, total_t = green_t + clover_t, green_t + dead_t + clover_t
        gdm_p, total_p = green_p + clover_p, green_p + dead_p + clover_p

        y_true_full = np.column_stack([green_t, dead_t, clover_t, gdm_t, total_t])
        y_pred_full = np.column_stack([green_p, dead_p, clover_p, gdm_p, total_p])

        y_true_log = np.log1p(y_true_full)
        y_pred_log = np.log1p(np.clip(y_pred_full, 0, None))

        weights = [0.1, 0.1, 0.1, 0.2, 0.5]
        weighted_r2 = 0
        for i, w in enumerate(weights):
            r2 = r2_score(y_true_log[:, i], y_pred_log[:, i])
            weighted_r2 += w * r2

        return weighted_r2

    class SpatialAttentionModule(nn.Module):
        """Use SAM3 masks to create spatial attention."""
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
            combined = F.interpolate(combined, size=(self.feature_size, self.feature_size),
                                    mode='bilinear', align_corners=False)
            attention = self.refine(combined)
            attention = 0.5 + 0.5 * attention  # Don't completely mask out
            return attention

    class SAM3SimpleRobust(nn.Module):
        """
        Hybrid model combining:
        - SAM3 spatial attention
        - 6ch input (RGB + vegetation indices)
        - Strong regularization
        """
        def __init__(self, num_outputs=3, in_channels=6):
            super().__init__()

            # ConvNeXt-Base backbone with 6ch input - use features_only to get spatial maps
            self.backbone = timm.create_model(
                "convnext_base.fb_in22k_ft_in1k",
                pretrained=True,
                num_classes=0,
                features_only=True,
                out_indices=[3]
            )

            # Modify first conv for 6 channels
            # In features_only mode, the stem is accessed differently
            # Find the actual conv layer
            first_conv = None
            for name, module in self.backbone.named_modules():
                if isinstance(module, nn.Conv2d) and module.in_channels == 3:
                    first_conv = (name, module)
                    break

            if first_conv:
                name, old_conv = first_conv
                new_conv = nn.Conv2d(in_channels, old_conv.out_channels,
                                    old_conv.kernel_size, old_conv.stride, old_conv.padding)
                with torch.no_grad():
                    new_conv.weight[:, :3] = old_conv.weight
                    new_conv.weight[:, 3:] = old_conv.weight.mean(dim=1, keepdim=True).expand(-1, 3, -1, -1)

                # Set the new conv using the path
                parts = name.split('.')
                parent = self.backbone
                for part in parts[:-1]:
                    parent = getattr(parent, part)
                setattr(parent, parts[-1], new_conv)

            # SAM3 spatial attention
            self.spatial_attention = SpatialAttentionModule(num_masks=4, feature_size=12)

            self.pool = nn.AdaptiveAvgPool2d(1)

            feat_dim = 1024  # ConvNeXt-Base stage 3
            # Strong dropout like Simple Robust
            self.head = nn.Sequential(
                nn.Flatten(),
                nn.Dropout(0.5),  # Strong dropout
                nn.Linear(feat_dim, 256),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(256, num_outputs)
            )

        def forward(self, images, masks):
            features = self.backbone(images)[0]  # (B, 1024, 12, 12)
            attention = self.spatial_attention(masks)  # (B, 1, 12, 12)
            features = features * attention
            pooled = self.pool(features)
            output = self.head(pooled)
            return F.softplus(output)  # Ensure positive outputs

    def huber_loss(pred, target, delta=10.0):
        """Huber loss - robust to outliers"""
        diff = torch.abs(pred - target)
        loss = torch.where(diff < delta, 0.5 * diff ** 2, delta * (diff - 0.5 * delta))
        return loss.mean()

    MEAN = np.array([0.485, 0.456, 0.406, 0.5, 0.5, 0.5])
    STD = np.array([0.229, 0.224, 0.225, 0.25, 0.25, 0.25])

    train_transform = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.3),
    ])

    def load_image_and_masks(img_path, masks_cache, transform=None, is_train=True):
        """Load 6ch image and masks."""
        full_path = DATA_DIR / img_path
        img = cv2.imread(str(full_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

        masks = masks_cache[img_path]

        if is_train and transform:
            masks_list = [masks[i] for i in range(masks.shape[0])]
            transformed = transform(image=img, masks=masks_list)
            img = transformed['image']
            masks = np.stack(transformed['masks'], axis=0)

        # Compute vegetation indices
        img_6ch = compute_veg_indices(img)
        img_6ch = (img_6ch - MEAN) / STD
        img_6ch = np.transpose(img_6ch, (2, 0, 1)).astype(np.float32)

        return torch.tensor(img_6ch), torch.tensor(masks)

    # Prepare targets (only 3)
    y_full = np.column_stack([merged_df[col].values for col in TARGET_COLS])

    # 5-Fold CV first
    print("\n=== 5-Fold Cross Validation ===")
    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = []
    all_indices = list(range(len(unique_images)))

    for fold, (train_idx, val_idx) in enumerate(kfold.split(all_indices)):
        print(f"\n{'='*60}")
        print(f"Fold {fold+1}/5: Train={len(train_idx)}, Val={len(val_idx)}")
        print("="*60)

        model = SAM3SimpleRobust(num_outputs=3, in_channels=6).to(DEVICE)

        optimizer = torch.optim.AdamW([
            {"params": model.backbone.parameters(), "lr": LR * 0.1},
            {"params": model.spatial_attention.parameters(), "lr": LR},
            {"params": model.head.parameters(), "lr": LR}
        ], weight_decay=WEIGHT_DECAY)

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)
        scaler = torch.amp.GradScaler()

        best_val_r2 = -float("inf")
        best_model_state = None
        patience_counter = 0

        train_idx_arr = np.array(train_idx)

        for epoch in range(NUM_EPOCHS):
            model.train()
            train_loss = 0
            np.random.shuffle(train_idx_arr)

            for i in range(0, len(train_idx_arr), BATCH_SIZE):
                batch_idx = train_idx_arr[i:i+BATCH_SIZE]

                images_list, masks_list = [], []
                for j in batch_idx:
                    img, mask = load_image_and_masks(unique_images[j], masks_cache, train_transform, True)
                    images_list.append(img)
                    masks_list.append(mask)

                images = torch.stack(images_list).to(DEVICE)
                masks = torch.stack(masks_list).to(DEVICE)
                targets = torch.tensor(y_full[batch_idx], dtype=torch.float32).to(DEVICE)

                optimizer.zero_grad()
                with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                    outputs = model(images, masks)
                    loss = huber_loss(outputs, targets)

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
                for i in range(0, len(val_idx), BATCH_SIZE):
                    batch_idx = val_idx[i:i+BATCH_SIZE]
                    images_list, masks_list = [], []
                    for j in batch_idx:
                        img, mask = load_image_and_masks(unique_images[j], masks_cache, None, False)
                        images_list.append(img)
                        masks_list.append(mask)

                    images = torch.stack(images_list).to(DEVICE)
                    masks = torch.stack(masks_list).to(DEVICE)

                    with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                        outputs = model(images, masks)
                    val_preds.append(outputs.cpu().numpy())

            val_preds = np.vstack(val_preds)
            val_r2 = weighted_r2_score(y_full[val_idx], val_preds)

            if (epoch + 1) % 10 == 0:
                print(f"  Epoch {epoch+1}: loss={train_loss/(len(train_idx)/BATCH_SIZE):.4f}, R²={val_r2:.4f}")

            if val_r2 > best_val_r2:
                best_val_r2 = val_r2
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= PATIENCE:
                    print(f"  Early stopping at epoch {epoch+1}")
                    break

        cv_scores.append(best_val_r2)
        print(f"\n  Fold {fold+1} Best R²: {best_val_r2:.4f}")

        # Save fold model
        torch.save(best_model_state, DATA_DIR / f"sam3_simple_robust_fold{fold}.pth")

        del model, best_model_state
        gc.collect()
        torch.cuda.empty_cache()

    cv_mean = np.mean(cv_scores)
    cv_std = np.std(cv_scores)
    print(f"\n{'='*60}")
    print(f"CV Results: {cv_mean:.4f} ± {cv_std:.4f}")
    print(f"Fold scores: {[f'{s:.4f}' for s in cv_scores]}")
    print("="*60)

    # Final training on ALL data
    print("\n=== Final Training on ALL Data ===")
    model = SAM3SimpleRobust(num_outputs=3, in_channels=6).to(DEVICE)

    optimizer = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": LR * 0.1},
        {"params": model.spatial_attention.parameters(), "lr": LR},
        {"params": model.head.parameters(), "lr": LR}
    ], weight_decay=WEIGHT_DECAY)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=60)
    scaler = torch.amp.GradScaler()

    for epoch in range(60):  # Conservative epochs
        model.train()
        train_loss = 0
        indices = np.random.permutation(len(unique_images))

        for i in range(0, len(indices), BATCH_SIZE):
            batch_idx = indices[i:i+BATCH_SIZE]

            images_list, masks_list = [], []
            for j in batch_idx:
                img, mask = load_image_and_masks(unique_images[j], masks_cache, train_transform, True)
                images_list.append(img)
                masks_list.append(mask)

            images = torch.stack(images_list).to(DEVICE)
            masks = torch.stack(masks_list).to(DEVICE)
            targets = torch.tensor(y_full[batch_idx], dtype=torch.float32).to(DEVICE)

            optimizer.zero_grad()
            with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                outputs = model(images, masks)
                loss = huber_loss(outputs, targets)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()

        scheduler.step()

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}: loss={train_loss/(len(unique_images)/BATCH_SIZE):.4f}")

    # Save final model
    torch.save({
        "model_state_dict": model.state_dict(),
        "cv_mean": cv_mean,
        "cv_std": cv_std,
        "cv_scores": cv_scores,
    }, DATA_DIR / "sam3_simple_robust_final.pth")

    vol.commit()

    print(f"\n{'='*60}")
    print("RESULTS COMPARISON")
    print("="*60)
    print(f"SAM3 Attention (RGB only):     0.74 CV → 0.61 LB")
    print(f"Simple Robust (6ch, no SAM3):  ?    CV → 0.58 LB")
    print(f"SAM3 + Simple Robust (hybrid): {cv_mean:.4f} CV")
    print("="*60)

    return {"cv_mean": cv_mean, "cv_std": cv_std, "cv_scores": cv_scores}


if __name__ == "__main__":
    with modal.enable_output():
        with app.run():
            result = train_sam3_simple_robust.remote()
            print(f"\nFinal: {result}")
