"""
SAM3 Spatial Attention + Proper Height Modulation
==================================================
Key insight: Height correlates DIFFERENTLY with different targets:
- Green: +0.65 (height helps)
- Dead: -0.05 (height neutral)
- Clover: -0.16 (height hurts!)
- GDM: +0.58 (height helps)
- Total: +0.50 (height helps)

Architecture:
1. Use v12 SAM3 spatial attention (known to work: 0.74 CV → 0.61 LB)
2. Add HEIGHT prediction as SEPARATE branch (detached from backbone)
3. Use predicted height for TARGET-SPECIFIC output modulation
4. Height doesn't affect backbone features - only post-hoc scaling

This avoids gradient conflict: backbone learns biomass features only,
height is used only for per-target scaling at the end.
"""
import modal

app = modal.App("train-biomass-sam3-height-proper")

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
def train_sam3_height_proper():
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
    EPOCHS = 30

    # Load SAM3
    print("=== Loading SAM3 Model ===")
    from transformers import Sam3Processor, Sam3Model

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

    def get_sam3_masks(image_np):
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

    images_df = train_df.drop_duplicates('image_path')[
        ['image_path', 'State', 'Species', 'Height_Ave_cm']
    ].reset_index(drop=True)
    merged_df = pd.merge(images_df, pivot_df, on='image_path')

    unique_images = merged_df["image_path"].tolist()
    print(f"Unique images: {len(unique_images)}")

    # Normalize height to [0, 1]
    heights = merged_df["Height_Ave_cm"].values
    height_min, height_max = heights.min(), heights.max()
    heights_norm = (heights - height_min) / (height_max - height_min + 1e-8)
    print(f"Height range: {height_min:.2f} - {height_max:.2f} cm")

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

        if (i + 1) % 50 == 0:
            torch.cuda.empty_cache()

    print(f"Cached masks for {len(masks_cache)} images")

    # Free SAM3 model
    del sam3_model, sam3_processor
    gc.collect()
    torch.cuda.empty_cache()

    def weighted_r2_score(y_true, y_pred, verbose=False):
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
            for name, r2, w in zip(target_names, individual_r2, weights):
                print(f"    {name}: {r2:.4f} (weight={w})")
            print(f"    Weighted R²: {weighted_r2:.4f}")

        return weighted_r2, individual_r2

    class SpatialAttentionModule(nn.Module):
        """Same as v12 - proven to work"""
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

    class SAM3HeightModulatedModel(nn.Module):
        """
        Key design decisions:
        1. Backbone + spatial attention = IDENTICAL to v12 (proven to work)
        2. Height predictor uses DETACHED features (no gradient to backbone)
        3. Height affects output via TARGET-SPECIFIC modulation
        4. Initialized based on actual correlation signs from data analysis
        """
        def __init__(self):
            super().__init__()

            # Same backbone as v12
            self.backbone = timm.create_model(
                "convnext_base.fb_in22k_ft_in1k",
                pretrained=True,
                num_classes=0,
                features_only=True,
                out_indices=[3]
            )

            self.spatial_attention = SpatialAttentionModule(num_masks=4, feature_size=12)
            self.pool = nn.AdaptiveAvgPool2d(1)

            feat_dim = 1024

            # Height predictor - trained from DETACHED features
            # This prevents height loss from affecting backbone
            self.height_predictor = nn.Sequential(
                nn.Linear(feat_dim, 256),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(256, 1),
                nn.Sigmoid()
            )

            # Base prediction head - SAME as v12
            self.base_head = nn.Sequential(
                nn.Flatten(),
                nn.Dropout(0.3),
                nn.Linear(feat_dim, 512),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(512, 128),
                nn.GELU(),
                nn.Linear(128, 5)
            )

            # Target-specific height modulation
            # Initialized based on correlation analysis:
            # Green: +0.65, Dead: -0.05, Clover: -0.16, GDM: +0.58, Total: +0.50
            # We'll learn the actual values, but initialize with signs
            self.height_scale = nn.Linear(1, 5, bias=False)
            # Initialize weights to reflect correlation pattern
            with torch.no_grad():
                self.height_scale.weight.data = torch.tensor([[0.5], [0.0], [-0.3], [0.5], [0.3]])  # (5, 1)

        def forward(self, images, masks, height_gt=None):
            # Backbone features with spatial attention (SAME as v12)
            features = self.backbone(images)[0]  # (B, 1024, 12, 12)
            attention = self.spatial_attention(masks)  # (B, 1, 12, 12)
            features = features * attention
            pooled = self.pool(features).flatten(1)  # (B, 1024)

            # Height prediction from DETACHED features
            # This is crucial: backbone only learns from biomass loss!
            height_pred = self.height_predictor(pooled.detach())  # (B, 1)

            # Base output (same as v12)
            base_output = self.base_head(pooled)  # (B, 5)

            # Height modulation
            # During training: use ground truth if available (teacher forcing)
            # During inference: use predicted height
            if height_gt is not None and self.training:
                height_to_use = height_gt.unsqueeze(1) if height_gt.dim() == 1 else height_gt
            else:
                height_to_use = height_pred

            # Target-specific scaling based on height
            height_contrib = self.height_scale(height_to_use)  # (B, 5)

            # Final output: base + height-based adjustment
            output = base_output + height_contrib

            return output, height_pred

    # Augmentations (same as v12)
    MEAN = np.array([0.485, 0.456, 0.406])
    STD = np.array([0.229, 0.224, 0.225])

    train_transform = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05, p=0.5),
    ])

    def load_image_and_masks(img_path, masks_cache, transform=None, is_train=True):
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

    # Training
    print("\n=== Training SAM3 + Height Modulation (Proper Design) ===")
    print("Key: Height predictor uses DETACHED features - no gradient interference!")
    print("Key: Height modulation is target-specific based on correlation analysis!")

    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = []
    all_indices = list(range(len(unique_images)))

    for fold, (train_idx, val_idx) in enumerate(kfold.split(all_indices)):
        print(f"\n{'='*60}")
        print(f"Fold {fold+1}/5: Train={len(train_idx)}, Val={len(val_idx)}")
        print("="*60)

        model = SAM3HeightModulatedModel().to(DEVICE)

        # Optimizer with differential learning rates
        optimizer = torch.optim.AdamW([
            {"params": model.backbone.parameters(), "lr": 1e-5},
            {"params": model.spatial_attention.parameters(), "lr": 1e-4},
            {"params": model.base_head.parameters(), "lr": 1e-4},
            {"params": model.height_predictor.parameters(), "lr": 1e-4},
            {"params": model.height_scale.parameters(), "lr": 1e-3},  # Higher LR for height scale
        ], weight_decay=0.01)

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS)

        # Losses
        criterion = nn.HuberLoss(delta=1.0)
        height_criterion = nn.MSELoss()

        best_val_r2 = -float('inf')
        best_model_state = None

        for epoch in range(EPOCHS):
            # Training
            model.train()
            train_loss = 0
            np.random.shuffle(train_idx)

            for i in range(0, len(train_idx), BATCH_SIZE):
                batch_idx = train_idx[i:i+BATCH_SIZE]

                imgs, masks_batch, heights_batch, targets = [], [], [], []
                for idx in batch_idx:
                    img, masks = load_image_and_masks(
                        unique_images[idx], masks_cache, train_transform, is_train=True
                    )
                    imgs.append(img)
                    masks_batch.append(masks)
                    heights_batch.append(heights_norm[idx])
                    targets.append(y_full[idx])

                imgs = torch.stack(imgs).to(DEVICE)
                masks_batch = torch.stack(masks_batch).to(DEVICE)
                heights_batch = torch.tensor(heights_batch, dtype=torch.float32).to(DEVICE)
                targets = torch.tensor(np.array(targets), dtype=torch.float32).to(DEVICE)
                targets_log = torch.log1p(targets)

                optimizer.zero_grad()

                output, height_pred = model(imgs, masks_batch, height_gt=heights_batch)
                output_log = torch.log1p(F.relu(output) + 1e-6)

                # Biomass loss (main objective)
                biomass_loss = criterion(output_log, targets_log)

                # Height loss (auxiliary - trains height predictor only)
                # Since we use detached features, this doesn't affect backbone
                height_loss = height_criterion(height_pred.squeeze(), heights_batch)

                # Total loss - height loss has lower weight since it's auxiliary
                loss = biomass_loss + 0.05 * height_loss

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                train_loss += loss.item()

            train_loss /= (len(train_idx) // BATCH_SIZE + 1)

            # Validation
            model.eval()
            val_preds, val_targets = [], []

            with torch.no_grad():
                for i in range(0, len(val_idx), BATCH_SIZE):
                    batch_idx = val_idx[i:i+BATCH_SIZE]

                    imgs, masks_batch = [], []
                    for idx in batch_idx:
                        img, masks = load_image_and_masks(
                            unique_images[idx], masks_cache, None, is_train=False
                        )
                        imgs.append(img)
                        masks_batch.append(masks)

                    imgs = torch.stack(imgs).to(DEVICE)
                    masks_batch = torch.stack(masks_batch).to(DEVICE)

                    # Inference: no height_gt, use predicted height
                    output, _ = model(imgs, masks_batch, height_gt=None)
                    output = F.relu(output).cpu().numpy()

                    val_preds.extend(output)
                    val_targets.extend([y_full[idx] for idx in batch_idx])

            val_preds = np.array(val_preds)
            val_targets = np.array(val_targets)
            val_r2, _ = weighted_r2_score(val_targets, val_preds)

            scheduler.step()

            print(f"Epoch {epoch+1}/{EPOCHS}: Train Loss={train_loss:.4f}, Val R²={val_r2:.4f}")

            if val_r2 > best_val_r2:
                best_val_r2 = val_r2
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        cv_scores.append(best_val_r2)

        # Print learned height scale
        with torch.no_grad():
            height_weights = model.height_scale.weight.squeeze().cpu().numpy()
        print(f"\nFold {fold+1} Best Val R²: {best_val_r2:.4f}")
        print(f"Learned height scales: Green={height_weights[0]:.3f}, Dead={height_weights[1]:.3f}, "
              f"Clover={height_weights[2]:.3f}, GDM={height_weights[3]:.3f}, Total={height_weights[4]:.3f}")

        # Save best model
        if best_model_state:
            torch.save(best_model_state, DATA_DIR / f"sam3_height_proper_fold{fold}.pth")

        del model
        gc.collect()
        torch.cuda.empty_cache()

    # Results
    cv_mean = np.mean(cv_scores)
    cv_std = np.std(cv_scores)

    print("\n" + "="*60)
    print("RESULTS - SAM3 + Proper Height Modulation")
    print("="*60)
    print(f"Fold scores: {[f'{s:.4f}' for s in cv_scores]}")
    print(f"Mean CV: {cv_mean:.4f} ± {cv_std:.4f}")
    print("\nComparison:")
    print("  SAM3 v12 (baseline): 0.74 CV → 0.61 LB")
    print("  SAM3 + Height + GLCM (wrong): ~0.57 CV")
    print(f"  SAM3 + Proper Height: {cv_mean:.4f} CV")
    print("="*60)

    vol.commit()
    return {"cv_mean": cv_mean, "cv_std": cv_std, "cv_scores": cv_scores}


@app.local_entrypoint()
def main():
    result = train_sam3_height_proper.remote()
    print(f"Training completed: {result}")
