"""
Hybrid Model: ConvNeXt + SAM3 Features
======================================
Combines ConvNeXt's texture/color features with SAM3's semantic features.
- ConvNeXt: learns patterns that correlate with biomass
- SAM3: provides rich semantic understanding of plant structures
"""
import modal

app = modal.App("train-biomass-hybrid")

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
def train_hybrid():
    """
    Train hybrid ConvNeXt + SAM3 model.
    """
    import torch
    import torch.nn as nn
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
    IMAGE_SIZE = 384  # For ConvNeXt
    SAM3_SIZE = 1024  # For SAM3

    # Load SAM3
    print("Loading SAM 3 model...")
    from transformers import Sam3Processor, Sam3Model

    sam3_model = Sam3Model.from_pretrained(str(SAM3_WEIGHTS)).to(DEVICE)
    sam3_processor = Sam3Processor.from_pretrained(str(SAM3_WEIGHTS))
    sam3_model.eval()
    print("SAM 3 loaded!")

    def extract_sam3_features(image_np):
        """Extract SAM3 vision encoder features."""
        # Resize for SAM3
        img_sam3 = cv2.resize(image_np, (SAM3_SIZE, SAM3_SIZE))
        pil_image = Image.fromarray(img_sam3)

        inputs = sam3_processor(images=pil_image, text="plant", return_tensors="pt").to(DEVICE)

        with torch.no_grad():
            if hasattr(sam3_model, 'vision_encoder'):
                result = sam3_model.vision_encoder(inputs['pixel_values'])
                # Get the right tensor from the output
                for attr in ['last_hidden_state', 'image_embeds', 'hidden_states']:
                    if hasattr(result, attr):
                        val = getattr(result, attr)
                        if val is not None:
                            if attr == 'hidden_states':
                                return val[-1]
                            return val
                # Fallback: search for tensor attribute
                for attr in dir(result):
                    if not attr.startswith('_'):
                        val = getattr(result, attr)
                        if hasattr(val, 'shape') and len(val.shape) >= 3:
                            return val

        raise ValueError("Could not extract SAM3 features")

    # Test SAM3 feature extraction
    print("\n=== Testing SAM3 Feature Extraction ===")
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_img_path = train_df["image_path"].iloc[0]
    test_img = cv2.imread(str(DATA_DIR / test_img_path))
    test_img = cv2.cvtColor(test_img, cv2.COLOR_BGR2RGB)

    test_sam3_feat = extract_sam3_features(test_img)
    print(f"SAM3 feature shape: {test_sam3_feat.shape}")
    sam3_feat_shape = test_sam3_feat.shape  # (1, seq_len, hidden_dim)

    # Load data
    print("\n=== Loading Data ===")
    pivot_df = train_df.pivot_table(
        index=["image_path"], columns="target_name", values="target"
    ).reset_index()

    images_df = train_df.drop_duplicates('image_path')[['image_path', 'State', 'Species']].reset_index(drop=True)
    merged_df = pd.merge(images_df, pivot_df, on='image_path')

    unique_images = merged_df["image_path"].tolist()
    print(f"Unique images: {len(unique_images)}")

    # Pre-extract SAM3 features (pooled to reduce memory)
    print("\n=== Pre-extracting SAM3 Features ===")
    sam3_cache = {}

    for i, img_path in enumerate(tqdm(unique_images)):
        full_path = DATA_DIR / img_path
        img = cv2.imread(str(full_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        feat = extract_sam3_features(img)  # (1, seq_len, hidden_dim)

        # Pool over sequence dimension to get (1, hidden_dim)
        # Use both mean and max pooling
        feat_mean = feat.mean(dim=1)  # (1, hidden_dim)
        feat_max = feat.max(dim=1).values  # (1, hidden_dim)
        pooled = torch.cat([feat_mean, feat_max], dim=-1)  # (1, 2*hidden_dim)

        sam3_cache[img_path] = pooled.cpu()

        if (i + 1) % 100 == 0:
            print(f"  Processed {i+1}/{len(unique_images)}")
            torch.cuda.empty_cache()

    print(f"Cached SAM3 features for {len(sam3_cache)} images")
    sample_pooled = next(iter(sam3_cache.values()))
    sam3_pooled_dim = sample_pooled.shape[-1]
    print(f"Pooled SAM3 feature dim: {sam3_pooled_dim}")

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

    class HybridModel(nn.Module):
        """
        Hybrid model combining ConvNeXt and SAM3 features.
        """
        def __init__(self, sam3_dim):
            super().__init__()

            # ConvNeXt backbone
            self.convnext = timm.create_model(
                "convnext_base.fb_in22k_ft_in1k",
                pretrained=True,
                num_classes=0,
                drop_path_rate=0.2
            )
            convnext_dim = self.convnext.num_features  # 1024 for base

            # SAM3 feature projection
            self.sam3_proj = nn.Sequential(
                nn.Linear(sam3_dim, 512),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(512, 256)
            )

            # ConvNeXt feature projection
            self.convnext_proj = nn.Sequential(
                nn.Linear(convnext_dim, 512),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(512, 256)
            )

            # Fusion and regression head
            # Combined: 256 (convnext) + 256 (sam3) = 512
            self.fusion = nn.Sequential(
                nn.Linear(512, 256),
                nn.GELU(),
                nn.Dropout(0.3),
                nn.Linear(256, 128),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(128, 5)  # Green, Dead, Clover, GDM, Total
            )

        def forward(self, rgb_images, sam3_features):
            # Extract ConvNeXt features
            convnext_feat = self.convnext(rgb_images)  # (B, 1024)
            convnext_proj = self.convnext_proj(convnext_feat)  # (B, 256)

            # Project SAM3 features
            sam3_proj = self.sam3_proj(sam3_features)  # (B, 256)

            # Concatenate and fuse
            combined = torch.cat([convnext_proj, sam3_proj], dim=-1)  # (B, 512)

            return self.fusion(combined)

    # Augmentations
    MEAN = np.array([0.485, 0.456, 0.406])
    STD = np.array([0.229, 0.224, 0.225])

    train_transform = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05, p=0.5),
    ])

    def load_rgb_image(img_path, transform=None, is_train=True):
        """Load and preprocess RGB image for ConvNeXt."""
        full_path = DATA_DIR / img_path
        img = cv2.imread(str(full_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

        if is_train and transform:
            img = transform(image=img)['image']

        img = img.astype(np.float32) / 255.0
        img = (img - MEAN) / STD
        img = np.transpose(img, (2, 0, 1)).astype(np.float32)
        return torch.tensor(img)

    # Prepare targets
    y_full = np.column_stack([
        merged_df["Dry_Green_g"].values,
        merged_df["Dry_Dead_g"].values,
        merged_df["Dry_Clover_g"].values,
        merged_df["GDM_g"].values,
        merged_df["Dry_Total_g"].values
    ])

    # Random 5-Fold CV
    print("\n=== Training Hybrid Model (Random 5-Fold CV) ===")
    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = []
    all_indices = list(range(len(unique_images)))

    for fold, (train_idx, val_idx) in enumerate(kfold.split(all_indices)):
        print(f"\n{'='*60}")
        print(f"Fold {fold+1}/5: Train={len(train_idx)}, Val={len(val_idx)}")
        print("="*60)

        model = HybridModel(sam3_pooled_dim).to(DEVICE)

        optimizer = torch.optim.AdamW([
            {"params": model.convnext.parameters(), "lr": 1e-5},
            {"params": model.sam3_proj.parameters(), "lr": 1e-4},
            {"params": model.convnext_proj.parameters(), "lr": 1e-4},
            {"params": model.fusion.parameters(), "lr": 5e-4}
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

                # Load RGB images
                rgb_images = torch.stack([
                    load_rgb_image(unique_images[j], train_transform, is_train=True)
                    for j in batch_idx
                ]).to(DEVICE)

                # Load SAM3 features
                sam3_features = torch.cat([
                    sam3_cache[unique_images[j]]
                    for j in batch_idx
                ], dim=0).to(DEVICE)

                targets = torch.tensor(y_full[batch_idx], dtype=torch.float32).to(DEVICE)

                optimizer.zero_grad()
                outputs = model(rgb_images, sam3_features)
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

                    rgb_images = torch.stack([
                        load_rgb_image(unique_images[j], None, is_train=False)
                        for j in batch_idx
                    ]).to(DEVICE)

                    sam3_features = torch.cat([
                        sam3_cache[unique_images[j]]
                        for j in batch_idx
                    ], dim=0).to(DEVICE)

                    outputs = model(rgb_images, sam3_features).cpu().numpy()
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

        # Save model
        save_path = DATA_DIR / f"hybrid_fold{fold}.pth"
        torch.save(best_model_state, save_path)
        print(f"  Saved to {save_path}")

        del model, best_model_state
        gc.collect()
        torch.cuda.empty_cache()

    # Summary
    print("\n" + "="*60)
    print("HYBRID MODEL (ConvNeXt + SAM3) RESULTS")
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
    print("  SAM3 Features only:           ~0.33")
    print("  SAM3 Masks + RGB:             ~0.60")
    print(f"\n  Hybrid (ConvNeXt + SAM3):     {cv_mean:.4f}")

    vol.commit()

    return {
        'cv_scores': cv_scores,
        'cv_mean': float(cv_mean),
        'cv_std': float(cv_std)
    }


if __name__ == "__main__":
    with app.run():
        result = train_hybrid.remote()
        print(f"\nFinal: {result}")
