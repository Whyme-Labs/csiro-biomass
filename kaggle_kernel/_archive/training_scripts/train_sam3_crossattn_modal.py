"""
SAM3 Cross-Attention + Multi-Scale Model
=========================================
1. Cross-attention: ConvNeXt features attend to SAM3 features bidirectionally
2. Multi-scale: Apply attention at multiple ConvNeXt stages (not just final)

This should better leverage SAM3's spatial understanding.
"""
import modal

app = modal.App("train-biomass-sam3-crossattn")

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
def train_sam3_crossattn():
    """
    Train model with cross-attention and multi-scale SAM3 integration.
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
    import math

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

    CONCEPT_PROMPTS = {
        "grass": "green grass",
        "clover": "clover plant",
        "dead": "dead brown vegetation",
        "plant": "plant vegetation"
    }

    def get_sam3_masks(image_np):
        """Get SAM3 segmentation masks."""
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

    class CrossAttentionBlock(nn.Module):
        """
        Cross-attention between image features and mask features.
        Image features attend to mask features to understand "where to look".
        """
        def __init__(self, img_dim, mask_dim, num_heads=8):
            super().__init__()
            self.num_heads = num_heads
            self.head_dim = img_dim // num_heads
            self.scale = self.head_dim ** -0.5

            # Query from image features
            self.q_proj = nn.Linear(img_dim, img_dim)
            # Key and Value from mask features
            self.k_proj = nn.Linear(mask_dim, img_dim)
            self.v_proj = nn.Linear(mask_dim, img_dim)

            self.out_proj = nn.Linear(img_dim, img_dim)
            self.norm1 = nn.LayerNorm(img_dim)
            self.norm2 = nn.LayerNorm(img_dim)

            # FFN
            self.ffn = nn.Sequential(
                nn.Linear(img_dim, img_dim * 4),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(img_dim * 4, img_dim),
                nn.Dropout(0.1)
            )

        def forward(self, img_feat, mask_feat):
            """
            img_feat: (B, N, C) - image features as sequence
            mask_feat: (B, M, D) - mask features as sequence
            Returns: (B, N, C) - attended image features
            """
            B, N, C = img_feat.shape

            # Cross-attention
            residual = img_feat
            img_feat = self.norm1(img_feat)

            q = self.q_proj(img_feat).reshape(B, N, self.num_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(mask_feat).reshape(B, -1, self.num_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(mask_feat).reshape(B, -1, self.num_heads, self.head_dim).transpose(1, 2)

            attn = (q @ k.transpose(-2, -1)) * self.scale
            attn = attn.softmax(dim=-1)

            out = (attn @ v).transpose(1, 2).reshape(B, N, C)
            out = self.out_proj(out)
            img_feat = residual + out

            # FFN
            img_feat = img_feat + self.ffn(self.norm2(img_feat))

            return img_feat

    class MultiScaleCrossAttention(nn.Module):
        """
        Apply cross-attention at multiple scales.
        Processes SAM3 masks at different resolutions to match ConvNeXt feature maps.
        """
        def __init__(self, num_masks=4):
            super().__init__()
            self.num_masks = num_masks

            # ConvNeXt-Base feature dimensions at different stages
            # Stage 1: 128 channels, 96x96
            # Stage 2: 256 channels, 48x48
            # Stage 3: 512 channels, 24x24
            # Stage 4: 1024 channels, 12x12

            # Mask encoders for each scale
            self.mask_encoder_s2 = nn.Sequential(
                nn.Conv2d(num_masks, 64, 3, padding=1),
                nn.GELU(),
                nn.Conv2d(64, 256, 3, padding=1),
                nn.GELU()
            )

            self.mask_encoder_s3 = nn.Sequential(
                nn.Conv2d(num_masks, 128, 3, padding=1),
                nn.GELU(),
                nn.Conv2d(128, 512, 3, padding=1),
                nn.GELU()
            )

            self.mask_encoder_s4 = nn.Sequential(
                nn.Conv2d(num_masks, 256, 3, padding=1),
                nn.GELU(),
                nn.Conv2d(256, 1024, 3, padding=1),
                nn.GELU()
            )

            # Cross-attention blocks for each scale
            self.cross_attn_s2 = CrossAttentionBlock(256, 256, num_heads=4)
            self.cross_attn_s3 = CrossAttentionBlock(512, 512, num_heads=8)
            self.cross_attn_s4 = CrossAttentionBlock(1024, 1024, num_heads=8)

    class SAM3CrossAttentionModel(nn.Module):
        """
        ConvNeXt with multi-scale cross-attention to SAM3 masks.
        """
        def __init__(self, num_masks=4):
            super().__init__()

            # ConvNeXt backbone with multi-scale features
            self.backbone = timm.create_model(
                "convnext_base.fb_in22k_ft_in1k",
                pretrained=True,
                num_classes=0,
                features_only=True,
                out_indices=[1, 2, 3]  # Get stages 2, 3, 4
            )

            self.num_masks = num_masks

            # Mask encoders for each scale
            self.mask_encoder_s2 = nn.Sequential(
                nn.Conv2d(num_masks, 64, 3, padding=1),
                nn.BatchNorm2d(64),
                nn.GELU(),
                nn.Conv2d(64, 256, 3, padding=1),
                nn.BatchNorm2d(256),
                nn.GELU()
            )

            self.mask_encoder_s3 = nn.Sequential(
                nn.Conv2d(num_masks, 128, 3, padding=1),
                nn.BatchNorm2d(128),
                nn.GELU(),
                nn.Conv2d(128, 512, 3, padding=1),
                nn.BatchNorm2d(512),
                nn.GELU()
            )

            self.mask_encoder_s4 = nn.Sequential(
                nn.Conv2d(num_masks, 256, 3, padding=1),
                nn.BatchNorm2d(256),
                nn.GELU(),
                nn.Conv2d(256, 1024, 3, padding=1),
                nn.BatchNorm2d(1024),
                nn.GELU()
            )

            # Cross-attention blocks
            self.cross_attn_s2 = CrossAttentionBlock(256, 256, num_heads=4)
            self.cross_attn_s3 = CrossAttentionBlock(512, 512, num_heads=8)
            self.cross_attn_s4 = CrossAttentionBlock(1024, 1024, num_heads=8)

            # Feature fusion
            self.fusion = nn.Sequential(
                nn.Conv2d(256 + 512 + 1024, 512, 1),
                nn.BatchNorm2d(512),
                nn.GELU(),
                nn.AdaptiveAvgPool2d(1)
            )

            # Regression head
            self.head = nn.Sequential(
                nn.Flatten(),
                nn.Dropout(0.3),
                nn.Linear(512, 256),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(256, 5)
            )

        def forward(self, images, masks):
            B = images.shape[0]

            # Extract multi-scale features
            features = self.backbone(images)
            feat_s2 = features[0]  # (B, 256, 48, 48)
            feat_s3 = features[1]  # (B, 512, 24, 24)
            feat_s4 = features[2]  # (B, 1024, 12, 12)

            # Encode masks at each scale
            masks_s2 = F.interpolate(masks, size=(48, 48), mode='bilinear', align_corners=False)
            masks_s3 = F.interpolate(masks, size=(24, 24), mode='bilinear', align_corners=False)
            masks_s4 = F.interpolate(masks, size=(12, 12), mode='bilinear', align_corners=False)

            mask_feat_s2 = self.mask_encoder_s2(masks_s2)  # (B, 256, 48, 48)
            mask_feat_s3 = self.mask_encoder_s3(masks_s3)  # (B, 512, 24, 24)
            mask_feat_s4 = self.mask_encoder_s4(masks_s4)  # (B, 1024, 12, 12)

            # Reshape for cross-attention: (B, C, H, W) -> (B, H*W, C)
            def to_seq(x):
                B, C, H, W = x.shape
                return x.flatten(2).transpose(1, 2)  # (B, H*W, C)

            def to_spatial(x, H, W):
                B, N, C = x.shape
                return x.transpose(1, 2).reshape(B, C, H, W)

            # Cross-attention at each scale
            feat_s2_seq = to_seq(feat_s2)
            mask_s2_seq = to_seq(mask_feat_s2)
            attended_s2 = self.cross_attn_s2(feat_s2_seq, mask_s2_seq)
            attended_s2 = to_spatial(attended_s2, 48, 48)

            feat_s3_seq = to_seq(feat_s3)
            mask_s3_seq = to_seq(mask_feat_s3)
            attended_s3 = self.cross_attn_s3(feat_s3_seq, mask_s3_seq)
            attended_s3 = to_spatial(attended_s3, 24, 24)

            feat_s4_seq = to_seq(feat_s4)
            mask_s4_seq = to_seq(mask_feat_s4)
            attended_s4 = self.cross_attn_s4(feat_s4_seq, mask_s4_seq)
            attended_s4 = to_spatial(attended_s4, 12, 12)

            # Upsample all to same size and concatenate
            attended_s2_up = F.interpolate(attended_s2, size=(12, 12), mode='bilinear', align_corners=False)
            attended_s3_up = F.interpolate(attended_s3, size=(12, 12), mode='bilinear', align_corners=False)

            fused = torch.cat([attended_s2_up, attended_s3_up, attended_s4], dim=1)  # (B, 1792, 12, 12)

            # Final fusion and prediction
            fused = self.fusion(fused)  # (B, 512, 1, 1)
            output = self.head(fused)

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

    # Random 5-Fold CV
    print("\n=== Training SAM3 Cross-Attention + Multi-Scale Model ===")
    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = []
    all_indices = list(range(len(unique_images)))

    for fold, (train_idx, val_idx) in enumerate(kfold.split(all_indices)):
        print(f"\n{'='*60}")
        print(f"Fold {fold+1}/5: Train={len(train_idx)}, Val={len(val_idx)}")
        print("="*60)

        model = SAM3CrossAttentionModel(num_masks=4).to(DEVICE)

        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"  Total params: {total_params:,}, Trainable: {trainable_params:,}")

        optimizer = torch.optim.AdamW([
            {"params": model.backbone.parameters(), "lr": 5e-6},
            {"params": model.mask_encoder_s2.parameters(), "lr": 1e-4},
            {"params": model.mask_encoder_s3.parameters(), "lr": 1e-4},
            {"params": model.mask_encoder_s4.parameters(), "lr": 1e-4},
            {"params": model.cross_attn_s2.parameters(), "lr": 1e-4},
            {"params": model.cross_attn_s3.parameters(), "lr": 1e-4},
            {"params": model.cross_attn_s4.parameters(), "lr": 1e-4},
            {"params": model.fusion.parameters(), "lr": 5e-4},
            {"params": model.head.parameters(), "lr": 5e-4}
        ], weight_decay=0.05)

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=40)
        criterion = nn.HuberLoss()

        best_val_r2 = -float("inf")
        best_model_state = None
        patience = 12
        patience_counter = 0

        train_idx_arr = np.array(train_idx)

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

        # Save model
        save_path = DATA_DIR / f"sam3_crossattn_fold{fold}.pth"
        torch.save(best_model_state, save_path)

        del model, best_model_state
        gc.collect()
        torch.cuda.empty_cache()

    # Summary
    print("\n" + "="*60)
    print("SAM3 CROSS-ATTENTION + MULTI-SCALE RESULTS")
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
    print("  SAM3 Spatial Attention:       ~0.74")
    print("  Hybrid (pooled features):     ~0.60")
    print(f"\n  SAM3 Cross-Attn + Multi-Scale: {cv_mean:.4f}")

    vol.commit()

    return {
        'cv_scores': cv_scores,
        'cv_mean': float(cv_mean),
        'cv_std': float(cv_std)
    }


if __name__ == "__main__":
    with app.run():
        result = train_sam3_crossattn.remote()
        print(f"\nFinal: {result}")
