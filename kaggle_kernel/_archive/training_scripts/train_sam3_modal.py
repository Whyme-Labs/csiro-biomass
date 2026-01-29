"""
Biomass Prediction with SAM 3 (Segment Anything Model 3)
========================================================
Uses Meta's SAM 3 for text-prompted segmentation of grass, clover, and dead vegetation.
SAM 3 provides open-vocabulary concept segmentation with text prompts.

Approach: Use SAM3 to generate concept masks for grass/clover/dead,
then combine with RGB as 6-channel input for regression.
"""
import modal

app = modal.App("train-biomass-sam3")

# SAM 3 requires transformers dev version with SAM3 support
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1-mesa-glx", "libglib2.0-0", "git")
    .pip_install(
        "torch==2.5.0", "torchvision",
        extra_options="--index-url https://download.pytorch.org/whl/cu121"
    )
    .pip_install(
        "accelerate",
        "timm", "opencv-python-headless", "pandas", "numpy<2", "tqdm",
        "scikit-learn", "albumentations", "safetensors"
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
def train_sam3_features():
    """
    Use SAM 3 text-prompted segmentation for biomass prediction.
    """
    import torch
    import torch.nn as nn
    import timm
    import cv2
    import pandas as pd
    import numpy as np
    from pathlib import Path
    from tqdm import tqdm
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import r2_score
    import albumentations as A
    import gc
    from PIL import Image

    DATA_DIR = Path("/data")
    SAM3_WEIGHTS = DATA_DIR / "sam3_weights"
    DEVICE = "cuda"
    IMAGE_SIZE = 384

    # Load SAM 3 from local weights
    print("Loading SAM 3 model from local weights...")
    from transformers import Sam3Processor, Sam3Model

    model_sam3 = Sam3Model.from_pretrained(str(SAM3_WEIGHTS)).to(DEVICE)
    processor = Sam3Processor.from_pretrained(str(SAM3_WEIGHTS))
    model_sam3.eval()
    print("SAM 3 loaded successfully!")

    # Text prompts for vegetation types
    CONCEPT_PROMPTS = {
        "grass": "green grass",
        "clover": "clover plant",
        "dead": "dead brown vegetation"
    }

    def get_sam3_masks(image_np, model, processor, device):
        """Get SAM 3 concept masks for an image using text prompts."""
        pil_image = Image.fromarray(image_np)
        masks_dict = {}

        for category, prompt in CONCEPT_PROMPTS.items():
            try:
                inputs = processor(images=pil_image, text=prompt, return_tensors="pt").to(device)

                with torch.no_grad():
                    outputs = model(**inputs)

                # Post-process to get masks
                results = processor.post_process_instance_segmentation(
                    outputs,
                    threshold=0.3,
                    mask_threshold=0.5,
                    target_sizes=inputs.get("original_sizes").tolist()
                )[0]

                if len(results["masks"]) > 0:
                    # Combine all instance masks into one
                    combined_mask = results["masks"].any(dim=0).float().cpu().numpy()
                else:
                    combined_mask = np.zeros((image_np.shape[0], image_np.shape[1]), dtype=np.float32)

                masks_dict[category] = combined_mask

            except Exception as e:
                print(f"Error with prompt '{prompt}': {e}")
                masks_dict[category] = np.zeros((image_np.shape[0], image_np.shape[1]), dtype=np.float32)

        return masks_dict

    # Load training data
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    print(f"Loaded {len(train_df)} training samples")

    pivot_df = train_df.pivot_table(
        index=["image_path"], columns="target_name", values="target"
    ).reset_index()

    images_df = train_df.drop_duplicates('image_path')[['image_path', 'State', 'Species']].reset_index(drop=True)
    merged_df = pd.merge(images_df, pivot_df, on='image_path')

    unique_images = merged_df["image_path"].tolist()
    groups = merged_df["State"].values
    print(f"Unique images: {len(unique_images)}")
    print(f"States: {np.unique(groups)}")

    # Pre-compute SAM 3 masks for all images
    print("\nGenerating SAM 3 concept masks for all images...")
    sam3_masks_cache = {}

    for i, img_path in enumerate(tqdm(unique_images)):
        full_path = DATA_DIR / img_path
        img = cv2.imread(str(full_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

        masks = get_sam3_masks(img_resized, model_sam3, processor, DEVICE)

        sam3_masks_cache[img_path] = {
            'grass': masks.get('grass', np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)),
            'clover': masks.get('clover', np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)),
            'dead': masks.get('dead', np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32))
        }

        if (i + 1) % 50 == 0:
            print(f"  Processed {i+1}/{len(unique_images)} images")

    print(f"Cached masks for {len(sam3_masks_cache)} images")

    # Free SAM 3 model memory
    del model_sam3, processor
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

    class SAM3BiomassModel(nn.Module):
        """
        Model that uses SAM 3 concept masks + RGB for biomass prediction.
        Input: 6 channels (RGB + grass_mask + clover_mask + dead_mask)
        """
        def __init__(self):
            super().__init__()

            # ConvNeXt backbone with 6 input channels
            self.backbone = timm.create_model(
                "convnext_base.fb_in22k_ft_in1k",
                pretrained=True,
                in_chans=6,  # RGB + 3 mask channels
                num_classes=0,
                drop_path_rate=0.2
            )
            feat_dim = self.backbone.num_features

            # Regression head
            self.head = nn.Sequential(
                nn.Dropout(0.3),
                nn.Linear(feat_dim, 512),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(512, 5)  # Green, Dead, Clover, GDM, Total
            )

        def forward(self, x):
            features = self.backbone(x)
            return self.head(features)

    # Augmentations
    MEAN = np.array([0.485, 0.456, 0.406])
    STD = np.array([0.229, 0.224, 0.225])

    train_transform = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05, p=0.5),
    ])

    def load_image_with_masks(img_path, masks_cache, transform=None, is_train=True):
        """Load image and concatenate with SAM 3 masks."""
        full_path = DATA_DIR / img_path
        img = cv2.imread(str(full_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

        masks = masks_cache[img_path]
        grass_mask = masks['grass']
        clover_mask = masks['clover']
        dead_mask = masks['dead']

        if is_train and transform:
            # Apply same augmentation to image and masks
            transformed = transform(
                image=img,
                masks=[grass_mask, clover_mask, dead_mask]
            )
            img = transformed['image']
            grass_mask, clover_mask, dead_mask = transformed['masks']

        # Normalize RGB
        img = img.astype(np.float32) / 255.0
        img = (img - MEAN) / STD

        # Stack: RGB (3) + masks (3) = 6 channels
        combined = np.concatenate([
            img,
            grass_mask[:, :, np.newaxis],
            clover_mask[:, :, np.newaxis],
            dead_mask[:, :, np.newaxis]
        ], axis=2)

        combined = np.transpose(combined, (2, 0, 1)).astype(np.float32)
        return torch.tensor(combined)

    # Prepare targets
    y_full = np.column_stack([
        merged_df["Dry_Green_g"].values,
        merged_df["Dry_Dead_g"].values,
        merged_df["Dry_Clover_g"].values,
        merged_df["GDM_g"].values,
        merged_df["Dry_Total_g"].values
    ])

    # GroupKFold by State
    gkfold = GroupKFold(n_splits=4)
    cv_scores = []
    all_train_indices = list(range(len(unique_images)))

    for fold, (train_idx, val_idx) in enumerate(gkfold.split(all_train_indices, groups=groups)):
        val_state = groups[val_idx[0]]
        train_states = set(groups[train_idx])
        print(f"\n{'='*60}")
        print(f"Fold {fold+1}/4: Validate on {val_state} ({len(val_idx)} images)")
        print(f"Train on: {train_states} ({len(train_idx)} images)")
        print("="*60)

        model = SAM3BiomassModel().to(DEVICE)

        optimizer = torch.optim.AdamW([
            {"params": model.backbone.parameters(), "lr": 1e-5},
            {"params": model.head.parameters(), "lr": 5e-4}
        ], weight_decay=0.05)

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=40)
        criterion = nn.HuberLoss()

        best_val_r2 = -float("inf")
        best_model_state = None
        patience = 12
        patience_counter = 0

        train_idx_arr = np.array(train_idx)

        for epoch in range(50):
            model.train()
            train_loss = 0
            np.random.shuffle(train_idx_arr)

            for i in range(0, len(train_idx_arr), 8):
                batch_idx = train_idx_arr[i:i+8]

                images = torch.stack([
                    load_image_with_masks(unique_images[j], sam3_masks_cache, train_transform, is_train=True)
                    for j in batch_idx
                ]).to(DEVICE)

                targets = torch.tensor(y_full[batch_idx], dtype=torch.float32).to(DEVICE)

                optimizer.zero_grad()
                outputs = model(images)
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

                    images = torch.stack([
                        load_image_with_masks(unique_images[j], sam3_masks_cache, None, is_train=False)
                        for j in batch_idx
                    ]).to(DEVICE)

                    outputs = model(images).cpu().numpy()
                    val_preds.append(outputs)

            val_preds = np.vstack(val_preds)
            val_preds = np.clip(val_preds, 0, None)
            y_val = y_full[val_idx]

            val_r2, _ = weighted_r2_score(y_val, val_preds, verbose=(epoch % 5 == 0))

            if epoch % 5 == 0:
                print(f"  Epoch {epoch+1}: train_loss={train_loss/len(train_idx)*8:.4f}, val_R²={val_r2:.4f}")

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
        print(f"\n  Fold {fold+1} ({val_state}) Best Weighted R²: {best_val_r2:.4f}")

        save_path = DATA_DIR / f"sam3_fold{fold}_{val_state}.pth"
        torch.save(best_model_state, save_path)
        print(f"  Saved model to {save_path}")

        del model, best_model_state
        gc.collect()
        torch.cuda.empty_cache()

    print("\n" + "="*60)
    print("SAM 3 CONCEPT MASKS MODEL CV RESULTS")
    print("="*60)
    state_names = ['Tas', 'Vic', 'NSW', 'WA']
    for fold, (score, state) in enumerate(zip(cv_scores, state_names)):
        print(f"  Fold {fold+1} ({state}): {score:.4f}")

    cv_mean = np.mean(cv_scores)
    cv_std = np.std(cv_scores)
    print(f"\nGrouped CV: {cv_mean:.4f} ± {cv_std:.4f}")

    print("\n" + "="*60)
    print("COMPARISON TO BASELINE")
    print("="*60)
    print("ConvNeXt-Base (no SAM 3):")
    print("  Tas: 0.36, Vic: 0.51, NSW: -5.97, WA: 0.30")
    print("  Mean: -1.20")
    print(f"\nSAM 3 Concept Masks:")
    for fold, (score, state) in enumerate(zip(cv_scores, state_names)):
        print(f"  {state}: {score:.4f}")
    print(f"  Mean: {cv_mean:.4f}")

    vol.commit()

    return {"cv_mean": cv_mean, "cv_std": cv_std, "fold_scores": cv_scores}


if __name__ == "__main__":
    with app.run():
        result = train_sam3_features.remote()
        print(f"\nFinal: {result}")
