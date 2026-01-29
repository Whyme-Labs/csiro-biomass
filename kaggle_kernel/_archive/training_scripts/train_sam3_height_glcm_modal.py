"""
SAM3 Spatial Attention + Height Prediction + GLCM Texture Features
===================================================================
Combines:
1. SAM3 semantic segmentation masks for spatial attention
2. Height prediction auxiliary task (Height correlates 0.65 with biomass!)
3. GLCM texture features (captures canopy structure)

Architecture:
- ConvNeXt-Base backbone (pretrained, RGB only - no modification!)
- SAM3 masks for spatial attention (grass/clover/dead/plant)
- Auxiliary height prediction head (trained on Height_Ave_cm)
- GLCM texture features with gated fusion
"""
import modal

app = modal.App("train-biomass-sam3-height-glcm-v2")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1-mesa-glx", "libglib2.0-0", "git")
    .pip_install(
        "torch==2.5.0", "torchvision",
        extra_options="--index-url https://download.pytorch.org/whl/cu121"
    )
    .pip_install(
        "accelerate", "timm", "opencv-python-headless", "pandas", "numpy<2",
        "tqdm", "scikit-learn", "scikit-image", "safetensors", "scipy"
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
def train_sam3_height_glcm():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import timm
    import cv2
    import pandas as pd
    import numpy as np
    from pathlib import Path
    from PIL import Image
    from tqdm import tqdm
    from sklearn.model_selection import KFold
    from skimage.feature import graycomatrix, graycoprops
    import gc
    import time

    DATA_DIR = Path("/data")
    SAM3_WEIGHTS = DATA_DIR / "sam3_weights"
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    IMAGE_SIZE = 384
    BATCH_SIZE = 16
    EPOCHS = 30

    print(f"Device: {DEVICE}")
    print(f"Data dir contents: {list(DATA_DIR.iterdir())[:10]}")

    # ==================== SAM3 SEMANTIC SEGMENTATION ====================
    print("\n=== Loading SAM3 Model ===")
    from transformers import Sam3Processor, Sam3Model

    sam3_model = Sam3Model.from_pretrained(str(SAM3_WEIGHTS)).to(DEVICE)
    sam3_processor = Sam3Processor.from_pretrained(str(SAM3_WEIGHTS))
    sam3_model.eval()
    print("SAM3 loaded!")

    # Concept prompts for vegetation segmentation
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
                print(f"Error with prompt '{prompt}': {e}")
                masks_dict[category] = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)

        return masks_dict

    # ==================== GLCM TEXTURE FEATURES ====================
    def get_glcm_features(gray_img):
        """Extract GLCM texture features."""
        # Quantize to 64 levels for faster computation
        gray_quantized = (gray_img / 4).astype(np.uint8)

        # Compute GLCM at multiple distances and angles
        distances = [1, 3, 5]
        angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]

        glcm = graycomatrix(gray_quantized, distances=distances, angles=angles,
                           levels=64, symmetric=True, normed=True)

        # Extract 8 texture features
        features = {
            'contrast': graycoprops(glcm, 'contrast').mean(),
            'dissimilarity': graycoprops(glcm, 'dissimilarity').mean(),
            'homogeneity': graycoprops(glcm, 'homogeneity').mean(),
            'energy': graycoprops(glcm, 'energy').mean(),
            'correlation': graycoprops(glcm, 'correlation').mean(),
            'ASM': graycoprops(glcm, 'ASM').mean(),
        }

        # Add entropy
        glcm_sum = glcm.sum(axis=(2, 3))
        glcm_norm = glcm_sum / (glcm_sum.sum() + 1e-10)
        features['entropy'] = -np.sum(glcm_norm * np.log2(glcm_norm + 1e-10))

        # Add variance
        features['variance'] = gray_img.var() / 255.0

        return np.array([features[k] for k in sorted(features.keys())], dtype=np.float32)

    # ==================== LOAD DATA ====================
    print("\n=== Loading Data ===")
    train_df = pd.read_csv(DATA_DIR / "train.csv")

    # Get unique images with all targets + metadata
    pivot_df = train_df.pivot_table(
        index=["image_path"], columns="target_name", values="target"
    ).reset_index()

    images_df = train_df.drop_duplicates('image_path')[
        ['image_path', 'State', 'Species', 'Pre_GSHH_NDVI', 'Height_Ave_cm']
    ].reset_index(drop=True)

    merged_df = pd.merge(images_df, pivot_df, on='image_path')
    unique_images = merged_df["image_path"].tolist()

    # Get height labels (normalized to [0, 1])
    heights = merged_df["Height_Ave_cm"].values
    height_min, height_max = heights.min(), heights.max()
    heights_norm = (heights - height_min) / (height_max - height_min + 1e-8)

    print(f"Unique images: {len(unique_images)}")
    print(f"Height range: {height_min:.2f} - {height_max:.2f} cm")

    # ==================== PRE-COMPUTE FEATURES ====================
    print("\n=== Pre-computing SAM3 Semantic Segmentation Masks ===")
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

        # Periodically clear GPU cache
        if (i + 1) % 50 == 0:
            torch.cuda.empty_cache()

    print(f"Cached masks for {len(masks_cache)} images")

    # Free SAM3 model to save GPU memory for training
    del sam3_model, sam3_processor
    gc.collect()
    torch.cuda.empty_cache()
    print("SAM3 model freed from memory")

    print("\n=== Pre-computing GLCM Features ===")
    glcm_cache = {}
    for i, img_path in enumerate(tqdm(unique_images)):
        full_path = DATA_DIR / img_path
        img = cv2.imread(str(full_path))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (IMAGE_SIZE, IMAGE_SIZE))
        glcm_cache[img_path] = get_glcm_features(gray)

    print(f"Cached GLCM features for {len(glcm_cache)} images")
    print(f"GLCM feature dim: {glcm_cache[unique_images[0]].shape}")

    # ==================== MODEL DEFINITION ====================
    def weighted_r2_score(y_true, y_pred, verbose=False):
        """Competition weighted R² in log space"""
        y_true_log = np.log1p(y_true)
        y_pred_log = np.log1p(np.clip(y_pred, 0, None))

        target_names = ["Green", "Dead", "Clover", "GDM", "Total"]
        weights = [0.1, 0.1, 0.1, 0.2, 0.5]

        individual_r2 = []
        weighted_r2 = 0
        for i, (name, weight) in enumerate(zip(target_names, weights)):
            ss_res = np.sum((y_true_log[:, i] - y_pred_log[:, i]) ** 2)
            ss_tot = np.sum((y_true_log[:, i] - np.mean(y_true_log[:, i])) ** 2)
            r2 = 1 - ss_res / (ss_tot + 1e-8)
            individual_r2.append(r2)
            weighted_r2 += weight * r2

        return weighted_r2, individual_r2

    class SpatialAttentionModule(nn.Module):
        """SAM3 spatial attention - same as v12"""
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

    class SAM3HeightGLCMModel(nn.Module):
        """
        Combined model with improved feature merging:
        - ConvNeXt backbone (pretrained, RGB only - NOT modified!)
        - SAM3 spatial attention
        - Height prediction auxiliary branch with gradient to backbone
        - GLCM features projected to match backbone dim
        - Gated fusion mechanism
        """
        def __init__(self, glcm_dim=8):
            super().__init__()

            # ConvNeXt backbone - UNMODIFIED (full pretrained benefit)
            self.backbone = timm.create_model(
                "convnext_base.fb_in22k_ft_in1k",
                pretrained=True,
                num_classes=0,
                features_only=True,
                out_indices=[3]
            )

            # SAM3 spatial attention
            self.spatial_attention = SpatialAttentionModule(num_masks=4, feature_size=12)
            self.pool = nn.AdaptiveAvgPool2d(1)

            feat_dim = 1024
            hidden_dim = 256

            # ========== Height Prediction Branch ==========
            # Separate projection for height to give it independent gradient path
            self.height_proj = nn.Sequential(
                nn.Linear(feat_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(0.2),
            )
            self.height_out = nn.Sequential(
                nn.Linear(hidden_dim, 1),
                nn.Sigmoid()  # Height normalized to [0, 1]
            )

            # ========== GLCM Feature Processing ==========
            # Project GLCM to meaningful dimension (don't let it drown)
            glcm_hidden = 64
            self.glcm_proj = nn.Sequential(
                nn.Linear(glcm_dim, 32),
                nn.GELU(),
                nn.Linear(32, glcm_hidden),
                nn.GELU(),
            )

            # ========== Gated Fusion ==========
            # Each branch contributes equally weighted features
            # Backbone: feat_dim -> hidden_dim
            self.backbone_proj = nn.Sequential(
                nn.Linear(feat_dim, hidden_dim),
                nn.GELU(),
            )

            # Height embedding (expand predicted height to hidden_dim)
            self.height_embed = nn.Sequential(
                nn.Linear(hidden_dim + 1, hidden_dim),  # height_proj output + height_pred
                nn.GELU(),
            )

            # Fusion: backbone_proj(256) + height_embed(256) + glcm_proj(64) = 576
            fusion_dim = hidden_dim + hidden_dim + glcm_hidden

            # Gate to learn importance of each modality
            self.fusion_gate = nn.Sequential(
                nn.Linear(fusion_dim, fusion_dim),
                nn.Sigmoid()
            )

            # Final prediction head
            self.fusion_head = nn.Sequential(
                nn.Linear(fusion_dim, 256),
                nn.GELU(),
                nn.Dropout(0.3),
                nn.Linear(256, 128),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(128, 5)
            )

        def forward(self, images, masks, glcm_features):
            # Backbone features
            features = self.backbone(images)[0]  # (B, 1024, 12, 12)

            # SAM3 spatial attention
            attention = self.spatial_attention(masks)  # (B, 1, 12, 12)
            features = features * attention

            # Pool
            pooled = self.pool(features).flatten(1)  # (B, 1024)

            # ========== Height Branch ==========
            height_hidden = self.height_proj(pooled)  # (B, 256)
            height_pred = self.height_out(height_hidden)  # (B, 1)

            # Combine height hidden state with prediction for embedding
            height_combined = torch.cat([height_hidden, height_pred], dim=1)  # (B, 257)
            height_embed = self.height_embed(height_combined)  # (B, 256)

            # ========== Backbone Branch ==========
            backbone_embed = self.backbone_proj(pooled)  # (B, 256)

            # ========== GLCM Branch ==========
            glcm_embed = self.glcm_proj(glcm_features)  # (B, 64)

            # ========== Gated Fusion ==========
            fused = torch.cat([backbone_embed, height_embed, glcm_embed], dim=1)  # (B, 576)
            gate = self.fusion_gate(fused)  # (B, 576) - learn importance
            fused = fused * gate  # Gated features

            # Final prediction
            output = self.fusion_head(fused)  # (B, 5)

            return output, height_pred

    # ==================== PREPROCESSING ====================
    MEAN_RGB = np.array([0.485, 0.456, 0.406])
    STD_RGB = np.array([0.229, 0.224, 0.225])

    def preprocess_image(image_np):
        """Standard RGB preprocessing."""
        img = image_np.astype(np.float32) / 255.0
        img = (img - MEAN_RGB) / STD_RGB
        return torch.tensor(np.transpose(img, (2, 0, 1)), dtype=torch.float32)

    # ==================== 5-FOLD CV ====================
    print("\n=== Training SAM3 + Height + GLCM Model (5-Fold CV) ===")
    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = []
    all_indices = list(range(len(unique_images)))

    for fold, (train_idx, val_idx) in enumerate(kfold.split(all_indices)):
        print(f"\n{'='*60}")
        print(f"Fold {fold+1}/5: Train={len(train_idx)}, Val={len(val_idx)}")
        print("="*60)

        model = SAM3HeightGLCMModel(glcm_dim=8).to(DEVICE)

        # Optimizer with different LRs
        optimizer = torch.optim.AdamW([
            {'params': model.backbone.parameters(), 'lr': 1e-5},
            {'params': model.spatial_attention.parameters(), 'lr': 1e-4},
            {'params': model.height_proj.parameters(), 'lr': 1e-4},
            {'params': model.height_out.parameters(), 'lr': 1e-4},
            {'params': model.height_embed.parameters(), 'lr': 1e-4},
            {'params': model.backbone_proj.parameters(), 'lr': 1e-4},
            {'params': model.glcm_proj.parameters(), 'lr': 1e-4},
            {'params': model.fusion_gate.parameters(), 'lr': 1e-4},
            {'params': model.fusion_head.parameters(), 'lr': 1e-4},
        ], weight_decay=0.01)

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

        best_val_score = -float('inf')
        best_model_state = None
        patience = 7
        patience_counter = 0

        for epoch in range(EPOCHS):
            # Training
            model.train()
            train_losses = []
            np.random.shuffle(train_idx)

            for i in range(0, len(train_idx), BATCH_SIZE):
                batch_idx = train_idx[i:i+BATCH_SIZE]

                batch_imgs = []
                batch_masks = []
                batch_glcm = []
                batch_heights = []
                batch_targets = []

                for idx in batch_idx:
                    img_path = unique_images[idx]
                    full_path = DATA_DIR / img_path
                    img = cv2.imread(str(full_path))
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

                    batch_imgs.append(preprocess_image(img))
                    batch_masks.append(torch.tensor(masks_cache[img_path]))
                    batch_glcm.append(torch.tensor(glcm_cache[img_path]))
                    batch_heights.append(heights_norm[idx])

                    targets = [
                        merged_df.iloc[idx]["Dry_Green_g"],
                        merged_df.iloc[idx]["Dry_Dead_g"],
                        merged_df.iloc[idx]["Dry_Clover_g"],
                        merged_df.iloc[idx]["GDM_g"],
                        merged_df.iloc[idx]["Dry_Total_g"],
                    ]
                    batch_targets.append(targets)

                imgs_tensor = torch.stack(batch_imgs).to(DEVICE)
                masks_tensor = torch.stack(batch_masks).to(DEVICE)
                glcm_tensor = torch.stack(batch_glcm).to(DEVICE)
                heights_tensor = torch.tensor(batch_heights, dtype=torch.float32).unsqueeze(1).to(DEVICE)
                targets_tensor = torch.tensor(batch_targets, dtype=torch.float32).to(DEVICE)

                optimizer.zero_grad()
                preds, height_preds = model(imgs_tensor, masks_tensor, glcm_tensor)

                # Main loss: MSE on log1p targets
                targets_log = torch.log1p(targets_tensor)
                preds_log = torch.log1p(F.relu(preds))
                main_loss = F.mse_loss(preds_log, targets_log)

                # Auxiliary loss: height prediction
                height_loss = F.mse_loss(height_preds, heights_tensor)

                # Combined loss (height as regularizer)
                loss = main_loss + 0.1 * height_loss

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                train_losses.append(loss.item())

            scheduler.step()

            # Validation
            model.eval()
            val_preds = []
            val_targets = []

            with torch.no_grad():
                for idx in val_idx:
                    img_path = unique_images[idx]
                    full_path = DATA_DIR / img_path
                    img = cv2.imread(str(full_path))
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

                    img_tensor = preprocess_image(img).unsqueeze(0).to(DEVICE)
                    masks_tensor = torch.tensor(masks_cache[img_path]).unsqueeze(0).to(DEVICE)
                    glcm_tensor = torch.tensor(glcm_cache[img_path]).unsqueeze(0).to(DEVICE)

                    pred, _ = model(img_tensor, masks_tensor, glcm_tensor)
                    val_preds.append(pred.cpu().numpy()[0])

                    targets = [
                        merged_df.iloc[idx]["Dry_Green_g"],
                        merged_df.iloc[idx]["Dry_Dead_g"],
                        merged_df.iloc[idx]["Dry_Clover_g"],
                        merged_df.iloc[idx]["GDM_g"],
                        merged_df.iloc[idx]["Dry_Total_g"],
                    ]
                    val_targets.append(targets)

            val_preds = np.array(val_preds)
            val_targets = np.array(val_targets)
            val_score, individual_r2 = weighted_r2_score(val_targets, val_preds)

            avg_train_loss = np.mean(train_losses)
            print(f"Epoch {epoch+1}/{EPOCHS}: Train Loss={avg_train_loss:.4f}, Val R²={val_score:.4f}")

            if val_score > best_val_score:
                best_val_score = val_score
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping at epoch {epoch+1}")
                    break

        cv_scores.append(best_val_score)
        print(f"\nFold {fold+1} Best Val R²: {best_val_score:.4f}")

        # Get learned mask weights
        model.load_state_dict(best_model_state)
        with torch.no_grad():
            weights = F.softmax(model.spatial_attention.mask_weights, dim=0).cpu().numpy()
            print(f"Learned mask weights: grass={weights[0]:.3f}, clover={weights[1]:.3f}, dead={weights[2]:.3f}, plant={weights[3]:.3f}")

        # Save fold model
        save_path = DATA_DIR / f"sam3_height_glcm_fold{fold}.pth"
        torch.save(best_model_state, save_path)

        del model, best_model_state
        gc.collect()
        torch.cuda.empty_cache()

    # ==================== SUMMARY ====================
    print("\n" + "="*60)
    print("SAM3 + HEIGHT + GLCM MODEL RESULTS")
    print("="*60)
    for i, score in enumerate(cv_scores):
        print(f"  Fold {i+1}: {score:.4f}")

    cv_mean = np.mean(cv_scores)
    cv_std = np.std(cv_scores)
    print(f"\n  Mean: {cv_mean:.4f} ± {cv_std:.4f}")

    print("\n" + "="*60)
    print("COMPARISON")
    print("="*60)
    print("SAM3 Spatial Attention v12 (RGB only):     0.61 LB")
    print("SAM3 + DA3 Depth (RGB + Depth):            0.60 LB")
    print(f"SAM3 + Height + GLCM:                      {cv_mean:.4f} CV")

    vol.commit()

    return {
        'cv_scores': cv_scores,
        'cv_mean': float(cv_mean),
        'cv_std': float(cv_std),
        'height_range': (float(height_min), float(height_max))
    }


if __name__ == "__main__":
    with app.run():
        result = train_sam3_height_glcm.remote()
        print(f"\nFinal: {result}")
