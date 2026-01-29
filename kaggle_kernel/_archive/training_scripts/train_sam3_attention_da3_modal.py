"""
SAM3 Spatial Attention + DA3 Depth (4-channel)
===============================================
EXACT same architecture as v12 (0.61 LB), but with DA3 depth as 4th channel.
- RGB (3ch) + Depth (1ch) = 4 channels
- Same head: 512→128→5, GELU, no softplus
- Same training settings
- Only difference: 4ch input instead of 3ch
"""
import modal

app = modal.App("train-biomass-sam3-attention-da3")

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
        "pip install git+https://github.com/huggingface/transformers.git",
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
def train_sam3_attention_da3():
    """
    Train model using SAM3 masks as spatial attention + DA3 depth as 4th channel.
    EXACTLY same as v12 architecture, just adding depth channel.
    """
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
    import os
    import time
    from PIL import Image

    DATA_DIR = Path("/data")
    SAM3_WEIGHTS = DATA_DIR / "sam3_weights"
    DEVICE = "cuda"
    IMAGE_SIZE = 384

    # ==================== LOAD SAM3 ====================
    print("Loading SAM 3 model...")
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

    # ==================== LOAD DA3 ====================
    print("\n=== Loading Depth Anything 3 ===")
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
                time.sleep(10 * (attempt + 1))
            else:
                raise RuntimeError(f"Failed to load DA3: {e}")

    def get_depth_map(image_np):
        """Get depth map from DA3."""
        pil_image = Image.fromarray(image_np)
        with torch.no_grad():
            prediction = da3_model.inference([pil_image])
            depth = prediction.depth[0]
            if isinstance(depth, torch.Tensor):
                depth = depth.cpu().numpy()
            depth = cv2.resize(depth, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
            depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
        return depth.astype(np.float32)

    # ==================== LOAD DATA ====================
    print("\n=== Loading Data ===")
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    pivot_df = train_df.pivot_table(
        index=["image_path"], columns="target_name", values="target"
    ).reset_index()

    images_df = train_df.drop_duplicates('image_path')[['image_path', 'State', 'Species']].reset_index(drop=True)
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

    # ==================== MODEL DEFINITION (SAME AS V12 except 4ch input) ====================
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
        """EXACTLY same as v12"""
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
            attention = 0.5 + 0.5 * attention
            return attention

    class SAM3AttentionDA3Model(nn.Module):
        """
        EXACTLY same as v12 but with 4-channel input (RGB + Depth).
        - Same head: 512→128→5, GELU
        - NO softplus (raw output)
        - Same spatial attention
        """
        def __init__(self):
            super().__init__()

            # ConvNeXt backbone - create with 3ch, then modify to 4ch
            self.backbone = timm.create_model(
                "convnext_base.fb_in22k_ft_in1k",
                pretrained=True,
                num_classes=0,
                features_only=True,
                out_indices=[3]
            )

            # Modify first conv for 4 channels (RGB + Depth)
            first_conv = None
            for name, module in self.backbone.named_modules():
                if isinstance(module, nn.Conv2d) and module.in_channels == 3:
                    first_conv = (name, module)
                    break

            if first_conv:
                name, old_conv = first_conv
                new_conv = nn.Conv2d(4, old_conv.out_channels,
                                    old_conv.kernel_size, old_conv.stride, old_conv.padding)
                with torch.no_grad():
                    # Copy RGB weights
                    new_conv.weight[:, :3] = old_conv.weight
                    # Initialize depth channel with mean of RGB weights
                    new_conv.weight[:, 3:4] = old_conv.weight.mean(dim=1, keepdim=True)
                    if old_conv.bias is not None:
                        new_conv.bias = nn.Parameter(old_conv.bias.clone())

                parts = name.split('.')
                parent = self.backbone
                for part in parts[:-1]:
                    parent = getattr(parent, part)
                setattr(parent, parts[-1], new_conv)

            # EXACTLY same as v12
            self.spatial_attention = SpatialAttentionModule(num_masks=4, feature_size=12)
            self.pool = nn.AdaptiveAvgPool2d(1)

            # EXACTLY same head as v12: 512→128→5, GELU, NO softplus
            feat_dim = 1024
            self.head = nn.Sequential(
                nn.Flatten(),
                nn.Dropout(0.3),
                nn.Linear(feat_dim, 512),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(512, 128),
                nn.GELU(),
                nn.Linear(128, 5)
            )

        def forward(self, images, masks):
            features = self.backbone(images)[0]  # (B, 1024, 12, 12)
            attention = self.spatial_attention(masks)  # (B, 1, 12, 12)
            features = features * attention
            pooled = self.pool(features)
            output = self.head(pooled)
            return output  # NO softplus!

    # ==================== TRAINING ====================
    # SAME normalization as v12 for RGB, add depth normalization
    MEAN_RGB = np.array([0.485, 0.456, 0.406])
    STD_RGB = np.array([0.229, 0.224, 0.225])

    train_transform = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05, p=0.5),
    ])

    def load_image_and_masks(img_path, masks_cache, depth_cache, transform=None, is_train=True):
        """Load 4ch image (RGB + Depth) and masks."""
        full_path = DATA_DIR / img_path
        img = cv2.imread(str(full_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

        masks = masks_cache[img_path]  # (4, H, W)
        depth = depth_cache[img_path]  # (H, W)

        if is_train and transform:
            # Apply same transform to image, masks, and depth
            masks_list = [masks[i] for i in range(masks.shape[0])]
            masks_list.append(depth)  # Add depth as last mask for consistent transform
            transformed = transform(image=img, masks=masks_list)
            img = transformed['image']
            masks = np.stack(transformed['masks'][:-1], axis=0)
            depth = transformed['masks'][-1]

        # Normalize RGB (same as v12)
        img = img.astype(np.float32) / 255.0
        img = (img - MEAN_RGB) / STD_RGB

        # Depth already normalized to [0, 1], just add channel dim
        depth = depth[np.newaxis, :, :]  # (1, H, W)

        # Stack RGB + Depth = 4 channels
        img_4ch = np.concatenate([np.transpose(img, (2, 0, 1)), depth], axis=0).astype(np.float32)

        return torch.tensor(img_4ch), torch.tensor(masks)

    # Prepare targets (same as v12)
    y_full = np.column_stack([
        merged_df["Dry_Green_g"].values,
        merged_df["Dry_Dead_g"].values,
        merged_df["Dry_Clover_g"].values,
        merged_df["GDM_g"].values,
        merged_df["Dry_Total_g"].values
    ])

    # ==================== 5-FOLD CV ====================
    print("\n=== Training SAM3 Attention + DA3 Model (5-Fold CV) ===")
    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = []
    all_indices = list(range(len(unique_images)))

    for fold, (train_idx, val_idx) in enumerate(kfold.split(all_indices)):
        print(f"\n{'='*60}")
        print(f"Fold {fold+1}/5: Train={len(train_idx)}, Val={len(val_idx)}")
        print("="*60)

        model = SAM3AttentionDA3Model().to(DEVICE)

        # SAME optimizer settings as v12
        optimizer = torch.optim.AdamW([
            {"params": model.backbone.parameters(), "lr": 1e-5},
            {"params": model.spatial_attention.parameters(), "lr": 1e-4},
            {"params": model.head.parameters(), "lr": 5e-4}
        ], weight_decay=0.05)

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=40)
        criterion = nn.HuberLoss()

        best_val_r2 = -float("inf")
        best_model_state = None
        patience = 10
        patience_counter = 0

        train_idx_arr = np.array(train_idx)

        for epoch in range(50):
            model.train()
            train_loss = 0
            np.random.shuffle(train_idx_arr)

            for i in range(0, len(train_idx_arr), 8):
                batch_idx = train_idx_arr[i:i+8]

                images_list, masks_list = [], []
                for j in batch_idx:
                    img, mask = load_image_and_masks(unique_images[j], masks_cache, depth_cache, train_transform, True)
                    images_list.append(img)
                    masks_list.append(mask)

                images = torch.stack(images_list).to(DEVICE)
                masks = torch.stack(masks_list).to(DEVICE)
                targets = torch.tensor(y_full[batch_idx], dtype=torch.float32).to(DEVICE)

                optimizer.zero_grad()
                outputs = model(images, masks)
                loss = criterion(outputs, targets)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                train_loss += loss.item()

            scheduler.step()

            # Validation
            model.eval()
            val_preds = []

            with torch.no_grad():
                for i in range(0, len(val_idx), 8):
                    batch_idx = val_idx[i:i+8]

                    images_list, masks_list = [], []
                    for j in batch_idx:
                        img, mask = load_image_and_masks(unique_images[j], masks_cache, depth_cache, None, False)
                        images_list.append(img)
                        masks_list.append(mask)

                    images = torch.stack(images_list).to(DEVICE)
                    masks = torch.stack(masks_list).to(DEVICE)

                    outputs = model(images, masks).cpu().numpy()
                    val_preds.append(outputs)

            val_preds = np.vstack(val_preds)
            val_preds = np.clip(val_preds, 0, None)
            y_val = y_full[val_idx]

            val_r2, _ = weighted_r2_score(y_val, val_preds, verbose=(epoch % 10 == 0))

            if epoch % 10 == 0:
                print(f"  Epoch {epoch+1}: loss={train_loss/len(train_idx)*8:.4f}, R²={val_r2:.4f}")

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

        # Check learned mask weights
        with torch.no_grad():
            weights = F.softmax(model.spatial_attention.mask_weights, dim=0)
            print(f"  Learned mask weights: grass={weights[0]:.3f}, clover={weights[1]:.3f}, dead={weights[2]:.3f}, plant={weights[3]:.3f}")

        # Save fold model
        save_path = DATA_DIR / f"sam3_attention_da3_fold{fold}.pth"
        torch.save(best_model_state, save_path)

        del model, best_model_state
        gc.collect()
        torch.cuda.empty_cache()

    # ==================== SUMMARY ====================
    print("\n" + "="*60)
    print("SAM3 ATTENTION + DA3 DEPTH MODEL RESULTS")
    print("="*60)
    for i, score in enumerate(cv_scores):
        print(f"  Fold {i+1}: {score:.4f}")

    cv_mean = np.mean(cv_scores)
    cv_std = np.std(cv_scores)
    print(f"\n  Mean: {cv_mean:.4f} ± {cv_std:.4f}")

    print("\n" + "="*60)
    print("COMPARISON")
    print("="*60)
    print("SAM3 Spatial Attention v12 (RGB only): 0.61 LB")
    print(f"SAM3 Attention + DA3 (RGB+Depth):      {cv_mean:.4f} CV")

    vol.commit()

    return {
        'cv_scores': cv_scores,
        'cv_mean': float(cv_mean),
        'cv_std': float(cv_std)
    }


if __name__ == "__main__":
    with app.run():
        result = train_sam3_attention_da3.remote()
        print(f"\nFinal: {result}")
