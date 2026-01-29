"""
SAM3 Spatial Attention + Composition Prediction
=================================================
Key improvement: Predict Total + composition fractions instead of 5 independent values.

Output parameterization:
- log_total: log1p(Total) - scalar, directly optimizes the 50% weighted target
- fractions: softmax([f_green, f_dead, f_clover]) - sums to 1, bakes in additivity

Derivation:
- Total = expm1(log_total)
- Green = Total * fractions[0]
- Dead = Total * fractions[1]
- Clover = Total * fractions[2]
- GDM = Green + Clover

Benefits:
1. Bakes in non-negativity (Total via exp, fractions via softmax)
2. Bakes in additivity constraint (fractions sum to 1)
3. Reduces degrees of freedom (4 outputs instead of 5)
4. Directly optimizes Total which has 50% weight in metric
"""
import modal

app = modal.App("train-biomass-sam3-composition")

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
def train_sam3_composition():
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
    BATCH_SIZE = 8
    EPOCHS = 50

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
        ['image_path', 'State', 'Species']
    ].reset_index(drop=True)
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

        if (i + 1) % 50 == 0:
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

    class SAM3CompositionModel(nn.Module):
        """
        Predict Total + composition fractions instead of 5 independent values.

        Outputs:
        - log_total: log1p(Total) prediction
        - fractions: softmax over [green, dead, clover]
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

            self.spatial_attention = SpatialAttentionModule(num_masks=4, feature_size=12)
            self.pool = nn.AdaptiveAvgPool2d(1)

            feat_dim = 1024

            # Shared feature extraction
            self.shared = nn.Sequential(
                nn.Flatten(),
                nn.Dropout(0.3),
                nn.Linear(feat_dim, 512),
                nn.GELU(),
                nn.Dropout(0.2),
            )

            # Total prediction head (predicts log1p(Total))
            self.total_head = nn.Sequential(
                nn.Linear(512, 128),
                nn.GELU(),
                nn.Linear(128, 1)  # Single scalar: log1p(Total)
            )

            # Composition head (predicts fractions that sum to 1)
            self.composition_head = nn.Sequential(
                nn.Linear(512, 128),
                nn.GELU(),
                nn.Linear(128, 3)  # 3 logits for softmax: [green, dead, clover]
            )

        def forward(self, images, masks):
            # Backbone features with spatial attention
            features = self.backbone(images)[0]
            attention = self.spatial_attention(masks)
            features = features * attention
            pooled = self.pool(features)

            # Shared features
            shared = self.shared(pooled)

            # Predict log_total and composition
            log_total = self.total_head(shared)  # (B, 1)
            composition_logits = self.composition_head(shared)  # (B, 3)
            fractions = F.softmax(composition_logits, dim=1)  # (B, 3)

            return log_total, fractions

        def derive_targets(self, log_total, fractions):
            """
            Derive all 5 targets from log_total and fractions.

            Returns: (B, 5) tensor with [Green, Dead, Clover, GDM, Total]
            """
            total = torch.expm1(log_total)  # (B, 1)

            green = total * fractions[:, 0:1]   # (B, 1)
            dead = total * fractions[:, 1:2]    # (B, 1)
            clover = total * fractions[:, 2:3]  # (B, 1)
            gdm = green + clover                 # (B, 1)

            # Stack in order: Green, Dead, Clover, GDM, Total
            return torch.cat([green, dead, clover, gdm, total], dim=1)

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
    # Full targets for validation
    y_full = np.column_stack([
        merged_df["Dry_Green_g"].values,
        merged_df["Dry_Dead_g"].values,
        merged_df["Dry_Clover_g"].values,
        merged_df["GDM_g"].values,
        merged_df["Dry_Total_g"].values
    ])

    # Composition targets for training
    totals = merged_df["Dry_Total_g"].values
    greens = merged_df["Dry_Green_g"].values
    deads = merged_df["Dry_Dead_g"].values
    clovers = merged_df["Dry_Clover_g"].values

    # Compute fractions (handle zero totals)
    eps = 1e-8
    frac_green = greens / (totals + eps)
    frac_dead = deads / (totals + eps)
    frac_clover = clovers / (totals + eps)

    # Normalize to ensure they sum to 1
    frac_sum = frac_green + frac_dead + frac_clover + eps
    frac_green = frac_green / frac_sum
    frac_dead = frac_dead / frac_sum
    frac_clover = frac_clover / frac_sum

    y_log_total = np.log1p(totals)
    y_fractions = np.column_stack([frac_green, frac_dead, frac_clover])

    print(f"\nTarget statistics:")
    print(f"  log1p(Total): mean={y_log_total.mean():.2f}, std={y_log_total.std():.2f}")
    print(f"  Fractions: Green={frac_green.mean():.3f}, Dead={frac_dead.mean():.3f}, Clover={frac_clover.mean():.3f}")

    # Training
    print("\n=== Training SAM3 Composition Model ===")
    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = []
    all_indices = list(range(len(unique_images)))

    for fold, (train_idx, val_idx) in enumerate(kfold.split(all_indices)):
        print(f"\n{'='*60}")
        print(f"Fold {fold+1}/5: Train={len(train_idx)}, Val={len(val_idx)}")
        print("="*60)

        model = SAM3CompositionModel().to(DEVICE)

        optimizer = torch.optim.AdamW([
            {"params": model.backbone.parameters(), "lr": 1e-5},
            {"params": model.spatial_attention.parameters(), "lr": 1e-4},
            {"params": model.shared.parameters(), "lr": 5e-4},
            {"params": model.total_head.parameters(), "lr": 5e-4},
            {"params": model.composition_head.parameters(), "lr": 5e-4},
        ], weight_decay=0.05)

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS)

        # Loss functions
        total_criterion = nn.HuberLoss(delta=1.0)  # For log_total
        # KL divergence for composition (treats fractions as distributions)

        best_val_r2 = -float('inf')
        best_model_state = None
        patience = 12
        patience_counter = 0

        for epoch in range(EPOCHS):
            model.train()
            train_loss = 0
            np.random.shuffle(train_idx)

            for i in range(0, len(train_idx), BATCH_SIZE):
                batch_idx = train_idx[i:i+BATCH_SIZE]

                imgs, masks_batch = [], []
                for j in batch_idx:
                    img, mask = load_image_and_masks(unique_images[j], masks_cache, train_transform)
                    imgs.append(img)
                    masks_batch.append(mask)

                imgs = torch.stack(imgs).to(DEVICE)
                masks_batch = torch.stack(masks_batch).to(DEVICE)

                target_log_total = torch.tensor(y_log_total[batch_idx], dtype=torch.float32).unsqueeze(1).to(DEVICE)
                target_fractions = torch.tensor(y_fractions[batch_idx], dtype=torch.float32).to(DEVICE)

                optimizer.zero_grad()

                log_total_pred, fractions_pred = model(imgs, masks_batch)

                # Loss 1: log_total prediction (directly optimizes Total which is 50% of score)
                loss_total = total_criterion(log_total_pred, target_log_total)

                # Loss 2: Composition prediction
                # Use cross-entropy style loss (soft targets)
                loss_composition = F.kl_div(
                    torch.log(fractions_pred + 1e-8),
                    target_fractions,
                    reduction='batchmean'
                )

                # Combined loss - weight Total heavily since it's 50% of metric
                loss = 2.0 * loss_total + 1.0 * loss_composition

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                train_loss += loss.item()

            train_loss /= (len(train_idx) // BATCH_SIZE + 1)

            # Validation
            model.eval()
            val_preds = []
            val_targets_list = []

            with torch.no_grad():
                for i in range(0, len(val_idx), BATCH_SIZE):
                    batch_idx = val_idx[i:i+BATCH_SIZE]

                    imgs, masks_batch = [], []
                    for j in batch_idx:
                        img, mask = load_image_and_masks(unique_images[j], masks_cache, is_train=False)
                        imgs.append(img)
                        masks_batch.append(mask)

                    imgs = torch.stack(imgs).to(DEVICE)
                    masks_batch = torch.stack(masks_batch).to(DEVICE)

                    log_total_pred, fractions_pred = model(imgs, masks_batch)

                    # Derive all 5 targets
                    preds = model.derive_targets(log_total_pred, fractions_pred)
                    val_preds.extend(preds.cpu().numpy())
                    val_targets_list.extend(y_full[batch_idx])

            val_preds = np.array(val_preds)
            val_targets = np.array(val_targets_list)
            val_r2, _ = weighted_r2_score(val_targets, val_preds)

            scheduler.step()

            print(f"Epoch {epoch+1}/{EPOCHS}: Train Loss={train_loss:.4f}, Val R²={val_r2:.4f}")

            if val_r2 > best_val_r2:
                best_val_r2 = val_r2
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping at epoch {epoch+1}")
                    break

        cv_scores.append(best_val_r2)
        print(f"\nFold {fold+1} Best Val R²: {best_val_r2:.4f}")

        # Save best model
        save_path = DATA_DIR / f"sam3_composition_fold{fold}.pth"
        torch.save(best_model_state, save_path)
        print(f"Saved model to {save_path}")

        del model
        gc.collect()
        torch.cuda.empty_cache()

    vol.commit()

    print("\n" + "="*60)
    print("FINAL RESULTS - SAM3 Composition Model")
    print("="*60)
    print(f"5-Fold CV Scores: {cv_scores}")
    print(f"Mean CV: {np.mean(cv_scores):.4f} ± {np.std(cv_scores):.4f}")

    return cv_scores


@app.local_entrypoint()
def main():
    scores = train_sam3_composition.remote()
    print(f"\nFinal scores: {scores}")
