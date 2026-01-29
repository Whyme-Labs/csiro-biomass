"""
Depth-Enhanced Biomass Prediction
==================================
Uses Depth Anything 3 (DA3, Nov 2025) to estimate relative plant height/density.
Hypothesis: 3D structure (height × area) correlates with biomass.

Channels: RGB (3) + Vegetation Indices (3) + Depth (1) = 7 channels
"""

import modal

app = modal.App("depth-biomass")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1-mesa-glx", "libglib2.0-0", "git")
    .pip_install(
        "torch==2.5.0", "torchvision",
        extra_options="--index-url https://download.pytorch.org/whl/cu121"
    )
    .pip_install(
        "timm", "opencv-python-headless", "pandas", "numpy<2",
        "tqdm", "scikit-learn", "albumentations", "huggingface_hub",
    )
    # Install Depth Anything 3 from source
    .run_commands(
        "git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git /opt/depth-anything-3",
        "cd /opt/depth-anything-3 && pip install -e .",
    )
)

vol = modal.Volume.from_name("biomass-data", create_if_missing=True)


@app.function(
    image=image,
    gpu="A100",
    timeout=21600,
    volumes={"/data": vol}
)
def train_depth_biomass():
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
    from depth_anything_3.api import DepthAnything3

    DATA_DIR = Path("/data")
    DEVICE = "cuda"
    IMAGE_SIZE = 384
    BATCH_SIZE = 16
    NUM_EPOCHS = 100
    LR = 5e-4
    WEIGHT_DECAY = 0.05
    PATIENCE = 15

    # Only predict 3 targets (derive GDM and Total)
    TARGET_COLS = ['Dry_Green_g', 'Dry_Dead_g', 'Dry_Clover_g']

    # Load Depth Anything 3 (Monocular for single-image depth)
    print("Loading Depth Anything 3 (DA3MONO-LARGE)...")
    da3_model = DepthAnything3.from_pretrained("depth-anything/da3mono-large")
    da3_model = da3_model.to(device=DEVICE)
    da3_model.eval()
    print("DA3 model loaded!")

    def get_depth_map(image_np):
        """Get depth estimation from Depth Anything 3."""
        pil_image = Image.fromarray(image_np)

        with torch.no_grad():
            # DA3 inference - pass PIL image directly
            prediction = da3_model.inference([pil_image])

            # Get depth map [N, H, W] -> [H, W]
            depth = prediction.depth[0]  # First image

            if isinstance(depth, torch.Tensor):
                depth = depth.cpu().numpy()

            # Resize to IMAGE_SIZE
            depth = cv2.resize(depth, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)

            # Normalize to [0, 1]
            depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)

        return depth.astype(np.float32)

    def compute_veg_indices(img):
        """Compute vegetation indices from RGB image."""
        img_float = img.astype(np.float32) / 255.0
        R, G, B = img_float[:,:,0], img_float[:,:,1], img_float[:,:,2]
        eps = 1e-6

        exg = np.clip((2*G - R - B + 1) / 2, 0, 1)
        vari = np.clip(((G - R) / (G + R - B + eps) + 1) / 2, 0, 1)
        gli = np.clip(((2*G - R - B) / (2*G + R + B + eps) + 1) / 2, 0, 1)

        return exg, vari, gli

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

    # Pre-compute depth maps
    print("\n=== Pre-computing Depth Maps ===")
    depth_cache = {}

    for i, img_path in enumerate(tqdm(unique_images)):
        full_path = DATA_DIR / img_path
        img = cv2.imread(str(full_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

        depth = get_depth_map(img)
        depth_cache[img_path] = depth

        if (i + 1) % 100 == 0:
            torch.cuda.empty_cache()

    print(f"Cached depth for {len(depth_cache)} images")

    # Free depth model
    del da3_model
    gc.collect()
    torch.cuda.empty_cache()

    def weighted_r2_score(y_true, y_pred):
        """Competition weighted R² in log space (for 3 targets)"""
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

    class DepthBiomassModel(nn.Module):
        """
        ConvNeXt with 7-channel input:
        - RGB (3)
        - Vegetation indices: ExG, VARI, GLI (3)
        - Depth (1)
        """
        def __init__(self, num_outputs=3, in_channels=7):
            super().__init__()

            self.backbone = timm.create_model(
                "convnext_base.fb_in22k_ft_in1k",
                pretrained=True,
                num_classes=0,
                global_pool="avg"
            )

            # Dynamically find and modify first Conv2d for 7 channels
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
                    # Copy RGB weights
                    new_conv.weight[:, :3] = old_conv.weight
                    # Initialize veg index channels with mean of RGB weights
                    new_conv.weight[:, 3:6] = old_conv.weight.mean(dim=1, keepdim=True).expand(-1, 3, -1, -1)
                    # Initialize depth channel with mean
                    new_conv.weight[:, 6:7] = old_conv.weight.mean(dim=1, keepdim=True)
                    if old_conv.bias is not None:
                        new_conv.bias = old_conv.bias

                # Replace the conv layer
                parts = name.split('.')
                parent = self.backbone
                for part in parts[:-1]:
                    parent = getattr(parent, part)
                setattr(parent, parts[-1], new_conv)

            feat_dim = 1024
            self.head = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(feat_dim, 256),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(256, num_outputs)
            )

        def forward(self, x):
            features = self.backbone(x)
            output = self.head(features)
            return F.softplus(output)

    def huber_loss(pred, target, delta=10.0):
        """Huber loss - robust to outliers"""
        diff = torch.abs(pred - target)
        loss = torch.where(diff < delta, 0.5 * diff ** 2, delta * (diff - 0.5 * delta))
        return loss.mean()

    # Normalization for 7 channels
    MEAN = np.array([0.485, 0.456, 0.406, 0.5, 0.5, 0.5, 0.5])
    STD = np.array([0.229, 0.224, 0.225, 0.25, 0.25, 0.25, 0.25])

    train_transform = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.3),
    ])

    def load_image_7ch(img_path, depth_cache, transform=None, is_train=True):
        """Load 7-channel image: RGB + VegIndices + Depth."""
        full_path = DATA_DIR / img_path
        img = cv2.imread(str(full_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

        depth = depth_cache[img_path]

        if is_train and transform:
            # Apply same transform to image and depth
            transformed = transform(image=img, mask=depth)
            img = transformed['image']
            depth = transformed['mask']

        # Compute vegetation indices
        img_float = img.astype(np.float32) / 255.0
        R, G, B = img_float[:,:,0], img_float[:,:,1], img_float[:,:,2]
        eps = 1e-6

        exg = np.clip((2*G - R - B + 1) / 2, 0, 1)
        vari = np.clip(((G - R) / (G + R - B + eps) + 1) / 2, 0, 1)
        gli = np.clip(((2*G - R - B) / (2*G + R + B + eps) + 1) / 2, 0, 1)

        # Stack all 7 channels
        img_7ch = np.stack([
            img_float[:,:,0], img_float[:,:,1], img_float[:,:,2],  # RGB
            exg, vari, gli,  # Vegetation indices
            depth  # Depth
        ], axis=-1)

        img_7ch = (img_7ch - MEAN) / STD
        img_7ch = np.transpose(img_7ch, (2, 0, 1)).astype(np.float32)

        return torch.tensor(img_7ch)

    # Prepare targets
    y_full = np.column_stack([merged_df[col].values for col in TARGET_COLS])

    # 5-Fold CV
    print("\n=== 5-Fold Cross Validation ===")
    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = []
    all_indices = list(range(len(unique_images)))

    for fold, (train_idx, val_idx) in enumerate(kfold.split(all_indices)):
        print(f"\n{'='*60}")
        print(f"Fold {fold+1}/5: Train={len(train_idx)}, Val={len(val_idx)}")
        print("="*60)

        model = DepthBiomassModel(num_outputs=3, in_channels=7).to(DEVICE)

        optimizer = torch.optim.AdamW([
            {"params": model.backbone.parameters(), "lr": LR * 0.1},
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

                images_list = []
                for j in batch_idx:
                    img = load_image_7ch(unique_images[j], depth_cache, train_transform, True)
                    images_list.append(img)

                images = torch.stack(images_list).to(DEVICE)
                targets = torch.tensor(y_full[batch_idx], dtype=torch.float32).to(DEVICE)

                optimizer.zero_grad()
                with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                    outputs = model(images)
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
                    images_list = []
                    for j in batch_idx:
                        img = load_image_7ch(unique_images[j], depth_cache, None, False)
                        images_list.append(img)

                    images = torch.stack(images_list).to(DEVICE)

                    with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                        outputs = model(images)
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
        torch.save(best_model_state, DATA_DIR / f"depth_biomass_fold{fold}.pth")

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
    model = DepthBiomassModel(num_outputs=3, in_channels=7).to(DEVICE)

    optimizer = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": LR * 0.1},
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

            images_list = []
            for j in batch_idx:
                img = load_image_7ch(unique_images[j], depth_cache, train_transform, True)
                images_list.append(img)

            images = torch.stack(images_list).to(DEVICE)
            targets = torch.tensor(y_full[batch_idx], dtype=torch.float32).to(DEVICE)

            optimizer.zero_grad()
            with torch.amp.autocast(device_type='cuda', dtype=torch.float16):
                outputs = model(images)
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
    }, DATA_DIR / "depth_biomass_final.pth")

    vol.commit()

    print(f"\n{'='*60}")
    print("RESULTS - Depth Anything 3 Enhanced")
    print("="*60)
    print(f"DA3 Depth + VegIdx + RGB (7ch): {cv_mean:.4f} ± {cv_std:.4f} CV")
    print(f"Previous: SAM3 0.61 LB, SAM3+SimpleRobust 0.59 LB")
    print("="*60)

    return {"cv_mean": cv_mean, "cv_std": cv_std, "cv_scores": cv_scores}


if __name__ == "__main__":
    with modal.enable_output():
        with app.run():
            result = train_depth_biomass.remote()
            print(f"\nFinal: {result}")
