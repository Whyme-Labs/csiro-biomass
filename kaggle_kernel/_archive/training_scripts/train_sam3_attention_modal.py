"""
SAM3 Spatial Attention Model
============================
Use SAM3 segmentation masks as spatial attention for ConvNeXt.
Instead of pooling away spatial info, we use masks to guide the model
to focus on relevant regions (grass, clover, dead vegetation).

Key insight: SAM3 knows WHERE things are. Use this to weight ConvNeXt features.
"""
import modal

app = modal.App("train-biomass-sam3-attention")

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
def train_sam3_attention():
    """
    Train model using SAM3 masks as spatial attention.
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
    from PIL import Image

    DATA_DIR = Path("/data")
    SAM3_WEIGHTS = DATA_DIR / "sam3_weights"
    DEVICE = "cuda"
    IMAGE_SIZE = 384

    # Load SAM3
    print("Loading SAM 3 model...")
    from transformers import Sam3Processor, Sam3Model

    sam3_model = Sam3Model.from_pretrained(str(SAM3_WEIGHTS)).to(DEVICE)
    sam3_processor = Sam3Processor.from_pretrained(str(SAM3_WEIGHTS))
    sam3_model.eval()
    print("SAM 3 loaded!")

    # Concept prompts
    CONCEPT_PROMPTS = {
        "grass": "green grass",
        "clover": "clover plant",
        "dead": "dead brown vegetation",
        "plant": "plant vegetation"  # General plant mask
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
                print(f"Error with prompt '{prompt}': {e}")
                masks_dict[category] = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)

        return masks_dict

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

    # Pre-compute SAM3 masks
    print("\n=== Pre-computing SAM3 Masks ===")
    masks_cache = {}

    for i, img_path in enumerate(tqdm(unique_images)):
        full_path = DATA_DIR / img_path
        img = cv2.imread(str(full_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

        masks = get_sam3_masks(img)

        # Stack masks: (4, H, W) for grass, clover, dead, plant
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
        """
        Use SAM3 masks to create spatial attention for feature maps.
        """
        def __init__(self, num_masks=4, feature_size=12):
            super().__init__()
            self.feature_size = feature_size

            # Learnable weights for each mask type
            self.mask_weights = nn.Parameter(torch.ones(num_masks) / num_masks)

            # Small conv to refine attention
            self.refine = nn.Sequential(
                nn.Conv2d(1, 16, 3, padding=1),
                nn.GELU(),
                nn.Conv2d(16, 1, 1),
                nn.Sigmoid()
            )

        def forward(self, masks):
            """
            masks: (B, 4, H, W) - SAM3 masks at original resolution
            Returns: (B, 1, feat_h, feat_w) - attention weights for feature maps
            """
            # Weighted combination of masks
            weights = F.softmax(self.mask_weights, dim=0)
            combined = (masks * weights.view(1, -1, 1, 1)).sum(dim=1, keepdim=True)  # (B, 1, H, W)

            # Downsample to feature map size
            combined = F.interpolate(combined, size=(self.feature_size, self.feature_size), mode='bilinear', align_corners=False)

            # Refine attention
            attention = self.refine(combined)

            # Add base attention (don't completely mask out anything)
            attention = 0.5 + 0.5 * attention

            return attention

    class SAM3AttentionModel(nn.Module):
        """
        ConvNeXt with SAM3 spatial attention.
        SAM3 masks guide which regions to focus on.
        """
        def __init__(self):
            super().__init__()

            # ConvNeXt backbone
            self.backbone = timm.create_model(
                "convnext_base.fb_in22k_ft_in1k",
                pretrained=True,
                num_classes=0,
                features_only=True,
                out_indices=[3]  # Get feature map before final pooling
            )

            # Feature map size for ConvNeXt-Base at 384x384 input is 12x12
            self.spatial_attention = SpatialAttentionModule(num_masks=4, feature_size=12)

            # Global pooling + head
            self.pool = nn.AdaptiveAvgPool2d(1)

            feat_dim = 1024  # ConvNeXt-Base stage 3 features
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
            # Extract features
            features = self.backbone(images)[0]  # (B, 1024, 12, 12)

            # Get spatial attention from SAM3 masks
            attention = self.spatial_attention(masks)  # (B, 1, 12, 12)

            # Apply attention
            features = features * attention  # (B, 1024, 12, 12)

            # Pool and predict
            pooled = self.pool(features)  # (B, 1024, 1, 1)
            output = self.head(pooled)

            return output

    # Augmentations
    MEAN = np.array([0.485, 0.456, 0.406])
    STD = np.array([0.229, 0.224, 0.225])

    train_transform = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05, p=0.5),
    ])

    def load_image_and_masks(img_path, masks_cache, transform=None, is_train=True):
        """Load image and corresponding masks."""
        full_path = DATA_DIR / img_path
        img = cv2.imread(str(full_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

        masks = masks_cache[img_path]  # (4, H, W)

        if is_train and transform:
            # Apply same transform to image and masks
            masks_list = [masks[i] for i in range(masks.shape[0])]
            transformed = transform(image=img, masks=masks_list)
            img = transformed['image']
            masks = np.stack(transformed['masks'], axis=0)

        # Normalize image
        img = img.astype(np.float32) / 255.0
        img = (img - MEAN) / STD
        img = np.transpose(img, (2, 0, 1)).astype(np.float32)

        return torch.tensor(img), torch.tensor(masks)

    # Prepare targets
    y_full = np.column_stack([
        merged_df["Dry_Green_g"].values,
        merged_df["Dry_Dead_g"].values,
        merged_df["Dry_Clover_g"].values,
        merged_df["GDM_g"].values,
        merged_df["Dry_Total_g"].values
    ])

    # Random 5-Fold CV
    print("\n=== Training SAM3 Attention Model (Random 5-Fold CV) ===")
    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = []
    all_indices = list(range(len(unique_images)))

    for fold, (train_idx, val_idx) in enumerate(kfold.split(all_indices)):
        print(f"\n{'='*60}")
        print(f"Fold {fold+1}/5: Train={len(train_idx)}, Val={len(val_idx)}")
        print("="*60)

        model = SAM3AttentionModel().to(DEVICE)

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

                images_list = []
                masks_list = []
                for j in batch_idx:
                    img, mask = load_image_and_masks(unique_images[j], masks_cache, train_transform, is_train=True)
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

                    images_list = []
                    masks_list = []
                    for j in batch_idx:
                        img, mask = load_image_and_masks(unique_images[j], masks_cache, None, is_train=False)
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

        # Save model
        save_path = DATA_DIR / f"sam3_attention_fold{fold}.pth"
        torch.save(best_model_state, save_path)

        del model, best_model_state
        gc.collect()
        torch.cuda.empty_cache()

    # Summary
    print("\n" + "="*60)
    print("SAM3 SPATIAL ATTENTION MODEL RESULTS")
    print("="*60)
    for i, score in enumerate(cv_scores):
        print(f"  Fold {i+1}: {score:.4f}")

    cv_mean = np.mean(cv_scores)
    cv_std = np.std(cv_scores)
    print(f"\n  Mean: {cv_mean:.4f} ± {cv_std:.4f}")

    print("\n" + "="*60)
    print("COMPARISON")
    print("="*60)
    print("Previous approaches (Random 5-Fold):")
    print("  ConvNeXt-Base (RGB only):     ~0.76")
    print("  Hybrid (ConvNeXt + SAM3):     ~0.60")
    print("  SAM3 Masks + RGB (6-ch):      ~0.60")
    print("  SAM3 Features only:           ~0.33")
    print(f"\n  SAM3 Spatial Attention:       {cv_mean:.4f}")

    vol.commit()

    return {
        'cv_scores': cv_scores,
        'cv_mean': float(cv_mean),
        'cv_std': float(cv_std)
    }


if __name__ == "__main__":
    with app.run():
        result = train_sam3_attention.remote()
        print(f"\nFinal: {result}")
