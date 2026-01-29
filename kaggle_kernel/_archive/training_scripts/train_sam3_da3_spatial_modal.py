"""
SAM3 Spatial Attention + DA3 Depth Fusion
==========================================
Combines the best approaches:
- SAM3 spatial attention masks (from 0.71 CV model)
- DA3 depth as additional input channel (optional - controlled by USE_DEPTH)
- 6 or 7ch input: RGB + ExG + VARI + GLI (+ Depth)
- Spatial feature multiplication (not cross-attention)
- 5-fold KFold validation + full data training
- Strong regularization: dropout 0.5+0.3, weight_decay 0.05
"""
import modal

app = modal.App("sam3-da3-spatial-biomass")

# Set to True to include depth channel
USE_DEPTH = True

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1-mesa-glx", "libglib2.0-0", "git")
    .pip_install(
        "torch==2.5.0", "torchvision",
        extra_options="--index-url https://download.pytorch.org/whl/cu121"
    )
    .pip_install(
        "timm", "opencv-python-headless", "pandas", "numpy<2",
        "tqdm", "scikit-learn", "albumentations", "huggingface_hub"
    )
    .run_commands(
        "pip install git+https://github.com/huggingface/transformers.git",
        "git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git /opt/depth-anything-3",
        "cd /opt/depth-anything-3 && pip install -e .",
    )
)

vol = modal.Volume.from_name("biomass-data", create_if_missing=True)


@app.function(
    image=image,
    gpu="A100",
    timeout=28800,  # 8 hours
    volumes={"/data": vol}
)
def train_sam3_da3_spatial():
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
    WEIGHT_DECAY = 0.05
    PATIENCE = 15

    TARGET_COLS = ['Dry_Green_g', 'Dry_Dead_g', 'Dry_Clover_g']

    print("\n" + "=" * 60)
    print("SAM3 SPATIAL ATTENTION + DA3 DEPTH TRAINING")
    print("=" * 60)

    # ==================== LOAD SAM3 ====================
    print("\n=== Loading SAM 3 ===")
    from transformers import Sam3Processor, Sam3Model

    sam3_model = Sam3Model.from_pretrained(str(SAM3_WEIGHTS)).to(DEVICE)
    sam3_processor = Sam3Processor.from_pretrained(str(SAM3_WEIGHTS))
    sam3_model.eval()
    for param in sam3_model.parameters():
        param.requires_grad = False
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

    # ==================== LOAD DEPTH MODEL (DA3) ====================
    print("\n=== Loading Depth Anything 3 ===")
    import os
    import time

    DA3_CACHE = DATA_DIR / "da3_cache"
    DA3_CACHE.mkdir(exist_ok=True)
    os.environ["HF_HOME"] = str(DA3_CACHE)
    os.environ["TRANSFORMERS_CACHE"] = str(DA3_CACHE)

    from depth_anything_3.api import DepthAnything3

    da3_model = None
    for attempt in range(5):
        try:
            print(f"DA3 load attempt {attempt + 1}/5...")
            da3_model = DepthAnything3.from_pretrained("depth-anything/da3mono-large")
            da3_model = da3_model.to(device=DEVICE)
            da3_model.eval()
            for param in da3_model.parameters():
                param.requires_grad = False
            print("DA3 loaded and frozen!")
            vol.commit()
            break
        except Exception as e:
            print(f"DA3 load attempt {attempt + 1} failed: {e}")
            if attempt < 4:
                wait_time = 10 * (attempt + 1)
                print(f"Waiting {wait_time}s before retry...")
                time.sleep(wait_time)
            else:
                raise RuntimeError(f"Failed to load DA3 after 5 attempts: {e}")

    def get_depth_map(image_np):
        """Get depth map from Depth Anything 3."""
        pil_image = Image.fromarray(image_np)
        with torch.no_grad():
            prediction = da3_model.inference([pil_image])
            depth = prediction.depth[0]
            if isinstance(depth, torch.Tensor):
                depth = depth.cpu().numpy()
            depth = cv2.resize(depth, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
            depth = depth.astype(np.float32)
            depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
        return depth

    def compute_veg_indices(img):
        """Compute vegetation indices from RGB image."""
        img_float = img.astype(np.float32) / 255.0
        R, G, B = img_float[:,:,0], img_float[:,:,1], img_float[:,:,2]
        eps = 1e-6

        exg = np.clip((2*G - R - B + 1) / 2, 0, 1)
        vari = np.clip(((G - R) / (G + R - B + eps) + 1) / 2, 0, 1)
        gli = np.clip(((2*G - R - B) / (2*G + R + B + eps) + 1) / 2, 0, 1)

        return exg, vari, gli

    # ==================== LOAD DATA ====================
    print("\n=== Loading Data ===")
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    pivot_df = train_df.pivot_table(
        index=["image_path"], columns="target_name", values="target"
    ).reset_index()

    images_df = train_df.drop_duplicates('image_path')[['image_path', 'State']].reset_index(drop=True)
    merged_df = pd.merge(images_df, pivot_df, on='image_path')

    unique_images = merged_df["image_path"].tolist()
    print(f"Unique images: {len(unique_images)}")

    # ==================== PRE-COMPUTE FEATURES ====================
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

    print("\n=== Pre-computing DA3 Depth Maps ===")
    depth_cache = {}
    for i, img_path in enumerate(tqdm(unique_images)):
        full_path = DATA_DIR / img_path
        img = cv2.imread(str(full_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
        depth_cache[img_path] = get_depth_map(img)

        if (i + 1) % 100 == 0:
            torch.cuda.empty_cache()

    print(f"Cached depth maps for {len(depth_cache)} images")

    # Free foundation models
    del sam3_model, sam3_processor, da3_model
    gc.collect()
    torch.cuda.empty_cache()
    print("Foundation models freed!")

    # ==================== MODEL DEFINITION ====================
    def weighted_r2_score(y_true, y_pred):
        """Competition weighted R2 in log space."""
        green_t, dead_t, clover_t = y_true[:, 0], y_true[:, 1], y_true[:, 2]
        green_p, dead_p, clover_p = y_pred[:, 0], y_pred[:, 1], y_pred[:, 2]

        gdm_t, total_t = green_t + clover_t, green_t + dead_t + clover_t
        gdm_p, total_p = green_p + clover_p, green_p + dead_p + clover_p

        y_true_full = np.column_stack([green_t, dead_t, clover_t, gdm_t, total_t])
        y_pred_full = np.column_stack([green_p, dead_p, clover_p, gdm_p, total_p])

        y_true_log = np.log1p(y_true_full)
        y_pred_log = np.log1p(np.clip(y_pred_full, 0, None))

        weights = [0.1, 0.1, 0.1, 0.2, 0.5]
        weighted_r2 = sum(w * r2_score(y_true_log[:, i], y_pred_log[:, i]) for i, w in enumerate(weights))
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

    class SAM3DA3SpatialModel(nn.Module):
        """
        Combines:
        - SAM3 spatial attention (feature multiplication)
        - DA3 depth as 7th input channel
        - 7ch input: RGB + ExG + VARI + GLI + Depth
        - ConvNeXt-Base with spatial features
        """
        def __init__(self, num_outputs=3, in_channels=7):
            super().__init__()

            # ConvNeXt-Base with spatial features (not global pooling!)
            self.backbone = timm.create_model(
                "convnext_base.fb_in22k_ft_in1k",
                pretrained=True,
                num_classes=0,
                features_only=True,
                out_indices=[3]  # Get spatial features from stage 3
            )

            # Modify first conv for 7 channels (RGB + ExG + VARI + GLI + Depth)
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
                    # Initialize extra channels with mean of RGB weights
                    new_conv.weight[:, 3:6] = old_conv.weight.mean(dim=1, keepdim=True).expand(-1, 3, -1, -1)
                    new_conv.weight[:, 6:7] = old_conv.weight.mean(dim=1, keepdim=True)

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
                nn.Dropout(0.5),
                nn.Linear(feat_dim, 256),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(256, num_outputs)
            )

        def forward(self, images, masks):
            features = self.backbone(images)[0]  # (B, 1024, 12, 12)
            attention = self.spatial_attention(masks)  # (B, 1, 12, 12)
            features = features * attention  # Feature multiplication fusion
            pooled = self.pool(features)
            output = self.head(pooled)
            return F.softplus(output)

    # ==================== TRAINING ====================
    MEAN = np.array([0.485, 0.456, 0.406, 0.5, 0.5, 0.5, 0.5])  # 7 channels
    STD = np.array([0.229, 0.224, 0.225, 0.25, 0.25, 0.25, 0.25])

    train_transform = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.3),
    ])

    def load_image_7ch(img_path, depth_cache, masks_cache, transform=None, is_train=True):
        """Load 7-channel image and masks."""
        full_path = DATA_DIR / img_path
        img = cv2.imread(str(full_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

        depth = depth_cache[img_path]
        masks = masks_cache[img_path]

        if is_train and transform:
            # Transform image and depth together
            masks_list = [masks[i] for i in range(masks.shape[0])]
            masks_list.append(depth)  # Add depth as a mask for consistent transform
            transformed = transform(image=img, masks=masks_list)
            img = transformed['image']
            masks = np.stack(transformed['masks'][:-1], axis=0)
            depth = transformed['masks'][-1]

        # Compute vegetation indices
        img_float = img.astype(np.float32) / 255.0
        R, G, B = img_float[:,:,0], img_float[:,:,1], img_float[:,:,2]
        eps = 1e-6

        exg = np.clip((2*G - R - B + 1) / 2, 0, 1)
        vari = np.clip(((G - R) / (G + R - B + eps) + 1) / 2, 0, 1)
        gli = np.clip(((2*G - R - B) / (2*G + R + B + eps) + 1) / 2, 0, 1)

        # Stack 7 channels: RGB + ExG + VARI + GLI + Depth
        img_7ch = np.stack([
            img_float[:,:,0], img_float[:,:,1], img_float[:,:,2],
            exg, vari, gli, depth
        ], axis=-1)

        img_7ch = (img_7ch - MEAN) / STD
        img_7ch = np.transpose(img_7ch, (2, 0, 1)).astype(np.float32)

        return torch.tensor(img_7ch), torch.tensor(masks)

    y_full = np.column_stack([merged_df[col].values for col in TARGET_COLS])

    # ==================== 5-FOLD CV ====================
    print("\n" + "=" * 60)
    print("5-FOLD CROSS VALIDATION")
    print("=" * 60)

    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = []
    all_indices = list(range(len(unique_images)))

    for fold, (train_idx, val_idx) in enumerate(kfold.split(all_indices)):
        print(f"\n{'='*60}")
        print(f"Fold {fold+1}/5: Train={len(train_idx)}, Val={len(val_idx)}")
        print("="*60)

        model = SAM3DA3SpatialModel(num_outputs=3, in_channels=7).to(DEVICE)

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
                    img, mask = load_image_7ch(unique_images[j], depth_cache, masks_cache, train_transform, True)
                    images_list.append(img)
                    masks_list.append(mask)

                images = torch.stack(images_list).to(DEVICE)
                masks = torch.stack(masks_list).to(DEVICE)
                targets = torch.tensor(y_full[batch_idx], dtype=torch.float32).to(DEVICE)

                optimizer.zero_grad()
                with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                    outputs = model(images, masks)
                    loss = F.huber_loss(outputs, targets, delta=10.0)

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
                        img, mask = load_image_7ch(unique_images[j], depth_cache, masks_cache, None, False)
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
                print(f"  Epoch {epoch+1}: loss={train_loss/(len(train_idx)/BATCH_SIZE):.4f}, R2={val_r2:.4f}")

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
        print(f"\n  Fold {fold+1} Best R2: {best_val_r2:.4f}")

        # Save fold model
        torch.save(best_model_state, DATA_DIR / f"sam3_da3_spatial_fold{fold}.pth")

        del model, best_model_state
        gc.collect()
        torch.cuda.empty_cache()

    cv_mean = np.mean(cv_scores)
    cv_std = np.std(cv_scores)
    print(f"\n{'='*60}")
    print(f"CV Results: {cv_mean:.4f} +/- {cv_std:.4f}")
    print(f"Fold scores: {[f'{s:.4f}' for s in cv_scores]}")
    print("="*60)

    # ==================== FULL DATA TRAINING ====================
    print("\n" + "=" * 60)
    print("FINAL TRAINING ON ALL DATA")
    print("=" * 60)

    model = SAM3DA3SpatialModel(num_outputs=3, in_channels=7).to(DEVICE)

    optimizer = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": LR * 0.1},
        {"params": model.spatial_attention.parameters(), "lr": LR},
        {"params": model.head.parameters(), "lr": LR}
    ], weight_decay=WEIGHT_DECAY)

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=60)
    scaler = torch.amp.GradScaler()

    for epoch in range(60):
        model.train()
        train_loss = 0
        indices = np.random.permutation(len(unique_images))

        for i in range(0, len(indices), BATCH_SIZE):
            batch_idx = indices[i:i+BATCH_SIZE]

            images_list, masks_list = [], []
            for j in batch_idx:
                img, mask = load_image_7ch(unique_images[j], depth_cache, masks_cache, train_transform, True)
                images_list.append(img)
                masks_list.append(mask)

            images = torch.stack(images_list).to(DEVICE)
            masks = torch.stack(masks_list).to(DEVICE)
            targets = torch.tensor(y_full[batch_idx], dtype=torch.float32).to(DEVICE)

            optimizer.zero_grad()
            with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                outputs = model(images, masks)
                loss = F.huber_loss(outputs, targets, delta=10.0)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item()

        scheduler.step()

        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1}: loss={train_loss/(len(unique_images)/BATCH_SIZE):.4f}")

    # Save final model
    final_loss = train_loss / (len(unique_images) / BATCH_SIZE)
    torch.save({
        "model_state_dict": model.state_dict(),
        "final_loss": final_loss,
        "cv_mean": cv_mean,
        "cv_std": cv_std,
        "cv_scores": cv_scores,
        "num_images": len(unique_images),
        "epochs": 60,
    }, DATA_DIR / "sam3_da3_spatial_final.pth")

    vol.commit()

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE!")
    print("=" * 60)
    print(f"CV Score: {cv_mean:.4f} +/- {cv_std:.4f}")
    print(f"Final training loss: {final_loss:.4f}")
    print(f"Trained on {len(unique_images)} images")
    print("Model saved to: sam3_da3_spatial_final.pth")
    print("=" * 60)

    return {
        "cv_mean": cv_mean,
        "cv_std": cv_std,
        "cv_scores": cv_scores,
        "final_loss": final_loss,
        "num_images": len(unique_images)
    }


if __name__ == "__main__":
    with app.run():
        result = train_sam3_da3_spatial.remote()
        print(f"\nResults: {result}")
