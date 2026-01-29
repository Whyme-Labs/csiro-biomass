"""
SAM3 Encoder Features for Biomass Prediction
=============================================
Uses SAM3's vision encoder (450M params) for dense feature extraction,
combined with semantic masks for guided attention.

Key insight: SAM3's encoder captures rich vegetation semantics through
its multimodal pretraining. We extract these features directly instead
of just using binary masks.

Architecture:
1. SAM3 Vision Encoder (frozen) -> dense features
2. SAM3 Text-guided masks -> spatial attention
3. Lightweight adapter -> fused features
4. Regression head -> predictions
"""

import modal
import os

# Modal setup
app = modal.App("biomass-sam3-encoder")
vol = modal.Volume.from_name("biomass-data", create_if_missing=True)
DATA_DIR = "/data"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.1.0",
        "torchvision",
        "timm>=0.9.0",
        "transformers>=5.0.0.dev0",
        "pandas",
        "numpy",
        "opencv-python-headless",
        "scikit-learn",
        "tqdm",
        "Pillow",
        "safetensors",
        "huggingface_hub>=1.2.0",
    )
)

@app.function(
    image=image,
    gpu="A100",
    timeout=7200,
    volumes={DATA_DIR: vol},
)
def train_sam3_encoder():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import timm
    import cv2
    import pandas as pd
    import numpy as np
    from pathlib import Path
    from tqdm import tqdm
    from sklearn.model_selection import GroupKFold
    from torch.utils.data import Dataset, DataLoader
    from PIL import Image
    from transformers import Sam3Model, Sam3Processor

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {DEVICE}")

    # === CONFIGURATION ===
    IMAGE_SIZE = 1024  # SAM3 native size
    FEATURE_SIZE = 64  # SAM3 output feature map size
    BATCH_SIZE = 2  # Small due to large model
    NUM_EPOCHS = 30
    LR = 5e-5
    WEIGHT_DECAY = 0.01
    NUM_FOLDS = 4

    # === SAM3 FEATURE EXTRACTOR ===
    class SAM3EncoderFeatures(nn.Module):
        """
        Extract dense features from SAM3's vision encoder.
        Also generates semantic masks for attention guidance.
        """
        def __init__(self, sam3_path):
            super().__init__()
            print("Loading SAM3 model...")
            self.model = Sam3Model.from_pretrained(sam3_path)
            self.processor = Sam3Processor.from_pretrained(sam3_path)
            self.model.eval()

            # Freeze SAM3
            for param in self.model.parameters():
                param.requires_grad = False

            # SAM3 vision encoder output dim
            self.feat_dim = 256  # SAM3 image embedding dim

            # Concept prompts for vegetation
            self.prompts = [
                "green grass vegetation",
                "clover plant leaves",
                "dead brown vegetation",
                "healthy plant growth"
            ]

        def get_image_embeddings(self, pixel_values):
            """Extract dense features from vision encoder."""
            with torch.no_grad():
                # Get vision encoder output
                vision_outputs = self.model.vision_encoder(pixel_values)
                image_embeddings = vision_outputs.last_hidden_state

            return image_embeddings  # (B, C, H, W)

        def get_semantic_masks(self, images_pil, device):
            """Generate semantic masks using text prompts."""
            batch_masks = []

            for pil_img in images_pil:
                prompt_masks = []
                for prompt in self.prompts:
                    try:
                        inputs = self.processor(
                            images=pil_img,
                            text=prompt,
                            return_tensors="pt"
                        ).to(device)

                        with torch.no_grad():
                            outputs = self.model(**inputs)

                        # Post-process to get masks
                        results = self.processor.post_process_instance_segmentation(
                            outputs,
                            threshold=0.3,
                            mask_threshold=0.5,
                            target_sizes=[(FEATURE_SIZE, FEATURE_SIZE)]
                        )[0]

                        if len(results["masks"]) > 0:
                            mask = results["masks"].any(dim=0).float()
                        else:
                            mask = torch.zeros(FEATURE_SIZE, FEATURE_SIZE)

                        prompt_masks.append(mask)
                    except Exception as e:
                        prompt_masks.append(torch.zeros(FEATURE_SIZE, FEATURE_SIZE))

                batch_masks.append(torch.stack(prompt_masks))

            return torch.stack(batch_masks).to(device)  # (B, num_prompts, H, W)

    # === SEMANTIC-GUIDED FUSION ===
    class SemanticGuidedFusion(nn.Module):
        """
        Fuse SAM3 encoder features with semantic mask guidance.
        Uses cross-attention between features and mask-weighted features.
        """
        def __init__(self, feat_dim=256, num_masks=4, hidden_dim=512):
            super().__init__()

            # Mask embedding
            self.mask_embed = nn.Sequential(
                nn.Conv2d(num_masks, 64, 3, padding=1),
                nn.BatchNorm2d(64),
                nn.GELU(),
                nn.Conv2d(64, feat_dim, 1)
            )

            # Feature projection
            self.feat_proj = nn.Sequential(
                nn.Conv2d(feat_dim, hidden_dim, 1),
                nn.BatchNorm2d(hidden_dim),
                nn.GELU()
            )

            # Mask-guided attention
            self.attention = nn.Sequential(
                nn.Conv2d(feat_dim * 2, feat_dim, 1),
                nn.BatchNorm2d(feat_dim),
                nn.GELU(),
                nn.Conv2d(feat_dim, 1, 1),
                nn.Sigmoid()
            )

            # Final fusion
            self.fusion = nn.Sequential(
                nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
                nn.BatchNorm2d(hidden_dim),
                nn.GELU(),
                nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
                nn.BatchNorm2d(hidden_dim),
                nn.GELU()
            )

        def forward(self, features, masks):
            """
            Args:
                features: (B, C, H, W) from SAM3 encoder
                masks: (B, num_masks, H, W) semantic masks
            """
            # Embed masks
            mask_feat = self.mask_embed(masks)

            # Compute attention weights
            concat = torch.cat([features, mask_feat], dim=1)
            attn = self.attention(concat)

            # Apply attention
            attended = features * attn + features * 0.5  # Residual

            # Project and fuse
            projected = self.feat_proj(attended)
            fused = self.fusion(projected)

            return fused

    # === LIGHTWEIGHT CONVNEXT BRANCH ===
    class LightweightConvNeXt(nn.Module):
        """Smaller ConvNeXt for complementary local features."""
        def __init__(self, out_dim=512):
            super().__init__()
            self.model = timm.create_model(
                "convnext_small.fb_in22k_ft_in1k",
                pretrained=True,
                features_only=True,
                out_indices=[3]
            )

            # Freeze most layers
            for name, param in self.model.named_parameters():
                if 'stages.3' not in name:
                    param.requires_grad = False

            self.proj = nn.Sequential(
                nn.Conv2d(768, out_dim, 1),
                nn.BatchNorm2d(out_dim),
                nn.GELU()
            )

        def forward(self, x):
            feat = self.model(x)[0]
            return self.proj(feat)

    # === MAIN MODEL ===
    class SAM3EncoderModel(nn.Module):
        """
        Full model combining:
        1. SAM3 encoder features (frozen)
        2. SAM3 semantic masks (frozen)
        3. ConvNeXt local features (partially frozen)
        4. Semantic-guided fusion
        5. Regression head
        """
        def __init__(self, sam3_path):
            super().__init__()

            # SAM3 feature extractor
            self.sam3 = SAM3EncoderFeatures(sam3_path)

            # ConvNeXt branch
            self.convnext = LightweightConvNeXt(out_dim=512)

            # Semantic-guided fusion for SAM3 features
            self.sam3_fusion = SemanticGuidedFusion(
                feat_dim=256,
                num_masks=4,
                hidden_dim=512
            )

            # Final fusion of SAM3 and ConvNeXt
            self.final_fusion = nn.Sequential(
                nn.Conv2d(1024, 512, 1),  # 512 + 512
                nn.BatchNorm2d(512),
                nn.GELU(),
                nn.Conv2d(512, 256, 3, padding=1),
                nn.BatchNorm2d(256),
                nn.GELU()
            )

            # Regression head
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.head = nn.Sequential(
                nn.Flatten(),
                nn.Dropout(0.4),
                nn.Linear(256, 128),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(128, 5)
            )

        def forward(self, images_tensor, images_pil):
            """
            Args:
                images_tensor: (B, 3, H, W) normalized tensor for ConvNeXt
                images_pil: List of PIL images for SAM3
            """
            B = images_tensor.shape[0]
            device = images_tensor.device

            # Get SAM3 encoder features
            # Resize for SAM3 (1024x1024)
            sam3_input = F.interpolate(images_tensor, size=(1024, 1024), mode='bilinear', align_corners=False)
            sam3_features = self.sam3.get_image_embeddings(sam3_input)

            # Get semantic masks
            sam3_masks = self.sam3.get_semantic_masks(images_pil, device)

            # Resize features and masks to common size
            target_size = (16, 16)
            sam3_features = F.interpolate(sam3_features, size=target_size, mode='bilinear', align_corners=False)
            sam3_masks = F.interpolate(sam3_masks, size=target_size, mode='bilinear', align_corners=False)

            # Fuse SAM3 features with semantic guidance
            sam3_fused = self.sam3_fusion(sam3_features, sam3_masks)

            # Get ConvNeXt features
            convnext_input = F.interpolate(images_tensor, size=(384, 384), mode='bilinear', align_corners=False)
            convnext_feat = self.convnext(convnext_input)
            convnext_feat = F.interpolate(convnext_feat, size=target_size, mode='bilinear', align_corners=False)

            # Final fusion
            combined = torch.cat([sam3_fused, convnext_feat], dim=1)
            fused = self.final_fusion(combined)

            # Predict
            pooled = self.pool(fused)
            return self.head(pooled)

    # === DATASET ===
    class BiomassDatasetWithPIL(Dataset):
        def __init__(self, df, data_dir, augment=False):
            self.df = df
            self.data_dir = Path(data_dir)
            self.augment = augment

            self.mean = np.array([0.485, 0.456, 0.406])
            self.std = np.array([0.229, 0.224, 0.225])
            self.target_cols = ['Dry_Green_g', 'Dry_Dead_g', 'Dry_Clover_g', 'GDM_g', 'Dry_Total_g']

        def __len__(self):
            return len(self.df)

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            img_path = self.data_dir / row['image_path']

            # Load image
            img = cv2.imread(str(img_path))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            if self.augment:
                img = self._augment(img)

            # Create PIL image for SAM3
            pil_img = Image.fromarray(img)

            # Create tensor for ConvNeXt
            img_resized = cv2.resize(img, (384, 384))
            img_norm = img_resized.astype(np.float32) / 255.0
            img_norm = (img_norm - self.mean) / self.std
            img_tensor = torch.tensor(img_norm.transpose(2, 0, 1), dtype=torch.float32)

            # Targets
            targets = torch.tensor([row[c] for c in self.target_cols], dtype=torch.float32)

            return img_tensor, pil_img, targets

        def _augment(self, img):
            if np.random.random() > 0.5:
                img = cv2.flip(img, 1)
            if np.random.random() > 0.5:
                img = cv2.flip(img, 0)
            if np.random.random() > 0.5:
                k = np.random.randint(1, 4)
                img = np.rot90(img, k)
            if np.random.random() > 0.5:
                hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
                hsv[:, :, 1] *= np.random.uniform(0.8, 1.2)
                hsv[:, :, 2] *= np.random.uniform(0.8, 1.2)
                hsv = np.clip(hsv, 0, 255).astype(np.uint8)
                img = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
            return np.ascontiguousarray(img)

    def collate_fn(batch):
        tensors, pils, targets = zip(*batch)
        return torch.stack(tensors), list(pils), torch.stack(targets)

    # === TRAINING ===
    def train_one_epoch(model, loader, optimizer, scheduler, device):
        model.train()
        # But keep SAM3 in eval mode
        model.sam3.model.eval()

        total_loss = 0
        for tensors, pils, targets in tqdm(loader, desc="Training"):
            tensors = tensors.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            outputs = model(tensors, pils)

            loss = F.mse_loss(outputs, targets)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()

        return total_loss / len(loader)

    @torch.no_grad()
    def validate(model, loader, device):
        model.eval()
        all_preds, all_targets = [], []

        for tensors, pils, targets in tqdm(loader, desc="Validating"):
            tensors = tensors.to(device)
            outputs = model(tensors, pils)

            all_preds.append(outputs.cpu().numpy())
            all_targets.append(targets.numpy())

        preds = np.concatenate(all_preds)
        targets = np.concatenate(all_targets)

        r2_scores = []
        names = ['Dry_Green_g', 'Dry_Dead_g', 'Dry_Clover_g', 'GDM_g', 'Dry_Total_g']
        for i, name in enumerate(names):
            ss_res = np.sum((targets[:, i] - preds[:, i]) ** 2)
            ss_tot = np.sum((targets[:, i] - targets[:, i].mean()) ** 2)
            r2 = 1 - ss_res / (ss_tot + 1e-8)
            r2_scores.append(r2)
            print(f"  {name}: R² = {r2:.4f}")

        return np.mean(r2_scores), preds

    # === MAIN ===
    print("=" * 60)
    print("SAM3 Encoder Features Training")
    print("=" * 60)

    # Check for SAM3 weights
    sam3_path = Path(DATA_DIR) / "sam3_weights"
    if not sam3_path.exists():
        print("Downloading SAM3 weights...")
        sam3_path = "facebook/sam3"

    # Load data
    train_df = pd.read_csv(Path(DATA_DIR) / "train.csv")
    train_df['State'] = train_df['image_path'].apply(
        lambda x: x.split('/')[1].split('_')[0] if '/' in x else 'Unknown'
    )

    print(f"Total samples: {len(train_df)}")

    # GroupKFold
    gkf = GroupKFold(n_splits=NUM_FOLDS)
    groups = train_df['State'].values

    fold_scores = []

    for fold, (train_idx, val_idx) in enumerate(gkf.split(train_df, groups=groups)):
        print(f"\n{'='*60}")
        print(f"FOLD {fold}")
        print(f"{'='*60}")

        train_data = train_df.iloc[train_idx].reset_index(drop=True)
        val_data = train_df.iloc[val_idx].reset_index(drop=True)

        train_dataset = BiomassDatasetWithPIL(train_data, DATA_DIR, augment=True)
        val_dataset = BiomassDatasetWithPIL(val_data, DATA_DIR, augment=False)

        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                                  num_workers=2, collate_fn=collate_fn)
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False,
                                num_workers=2, collate_fn=collate_fn)

        # Create model
        model = SAM3EncoderModel(str(sam3_path)).to(DEVICE)

        # Optimizer
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, model.parameters()),
            lr=LR,
            weight_decay=WEIGHT_DECAY
        )

        total_steps = len(train_loader) * NUM_EPOCHS
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=LR, total_steps=total_steps, pct_start=0.1
        )

        best_r2 = -float('inf')
        best_state = None
        patience = 8
        patience_counter = 0

        for epoch in range(NUM_EPOCHS):
            print(f"\nEpoch {epoch+1}/{NUM_EPOCHS}")

            train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, DEVICE)
            print(f"Train Loss: {train_loss:.4f}")

            val_r2, _ = validate(model, val_loader, DEVICE)
            print(f"Val R²: {val_r2:.4f}")

            if val_r2 > best_r2:
                best_r2 = val_r2
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()
                             if 'sam3.model' not in k}  # Don't save frozen SAM3
                patience_counter = 0
                print(f"  New best!")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print("Early stopping")
                    break

            torch.cuda.empty_cache()

        fold_scores.append(best_r2)

        # Save
        save_path = Path(DATA_DIR) / f"sam3_encoder_fold{fold}.pth"
        torch.save(best_state, save_path)
        print(f"Saved to {save_path}")

    print("\n" + "=" * 60)
    print("COMPLETE")
    print(f"Fold scores: {fold_scores}")
    print(f"Mean R²: {np.mean(fold_scores):.4f} ± {np.std(fold_scores):.4f}")

    vol.commit()
    return {'fold_scores': fold_scores, 'mean_r2': np.mean(fold_scores)}


@app.local_entrypoint()
def main():
    result = train_sam3_encoder.remote()
    print(f"Results: {result}")
