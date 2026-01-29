"""
2-Stage Training for Biomass Prediction
========================================
Stage 1: Train backbone + height prediction (learn plant structure representations)
Stage 2: Freeze backbone, add GLCM, train fusion heads

Key insight: Single-stage joint training causes gradient interference.
By decoupling, each stage can optimize for its specific objective.
"""
import modal

app = modal.App("train-biomass-2stage")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1-mesa-glx", "libglib2.0-0")
    .pip_install(
        "torch", "torchvision", "timm", "transformers",
        "pandas", "numpy", "opencv-python", "pillow",
        "scikit-learn", "scikit-image", "tqdm", "scipy"
    )
)

vol = modal.Volume.from_name("biomass-data", create_if_missing=True)

@app.function(
    image=image,
    gpu="A100",
    timeout=21600,
    volumes={"/data": vol}
)
def train_2stage():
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
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    IMAGE_SIZE = 384
    BATCH_SIZE = 16

    # Stage 1: More epochs for better representation learning
    STAGE1_EPOCHS = 20
    # Stage 2: Fine-tune fusion
    STAGE2_EPOCHS = 15

    print(f"Device: {DEVICE}")
    print(f"Data dir contents: {list(DATA_DIR.iterdir())[:10]}")

    # ==================== GLCM FEATURES ====================
    def get_glcm_features(gray_img):
        """Extract multi-scale GLCM texture features."""
        gray_quantized = (gray_img / 4).astype(np.uint8)

        # Multi-scale: different distances
        distances = [1, 3, 5]
        angles = [0, np.pi/4, np.pi/2, 3*np.pi/4]

        glcm = graycomatrix(gray_quantized, distances=distances, angles=angles,
                           levels=64, symmetric=True, normed=True)

        features = {
            'contrast': graycoprops(glcm, 'contrast').mean(),
            'dissimilarity': graycoprops(glcm, 'dissimilarity').mean(),
            'homogeneity': graycoprops(glcm, 'homogeneity').mean(),
            'energy': graycoprops(glcm, 'energy').mean(),
            'correlation': graycoprops(glcm, 'correlation').mean(),
            'ASM': graycoprops(glcm, 'ASM').mean(),
        }

        # Add per-scale features for more granularity
        for i, d in enumerate(distances):
            features[f'contrast_d{d}'] = graycoprops(glcm, 'contrast')[i].mean()
            features[f'homogeneity_d{d}'] = graycoprops(glcm, 'homogeneity')[i].mean()

        # Entropy and variance
        glcm_sum = glcm.sum(axis=(2, 3))
        glcm_norm = glcm_sum / (glcm_sum.sum() + 1e-10)
        features['entropy'] = -np.sum(glcm_norm * np.log2(glcm_norm + 1e-10))
        features['variance'] = gray_img.var() / 255.0

        return np.array([features[k] for k in sorted(features.keys())], dtype=np.float32)

    # ==================== LOAD DATA ====================
    print("\n=== Loading Data ===")
    train_df = pd.read_csv(DATA_DIR / "train.csv")

    pivot_df = train_df.pivot_table(
        index=["image_path"], columns="target_name", values="target"
    ).reset_index()

    # Merge with metadata for height
    metadata = train_df[["image_path", "State", "Location", "Species",
                         "Height_Ave_cm", "Height_Range_cm"]].drop_duplicates("image_path")
    pivot_df = pivot_df.merge(metadata, on="image_path", how="left")

    images = pivot_df["image_path"].tolist()
    print(f"Unique images: {len(images)}")

    # Normalize height
    height_max = pivot_df["Height_Ave_cm"].max()
    height_min = pivot_df["Height_Ave_cm"].min()
    print(f"Height range: {height_min:.2f} - {height_max:.2f} cm")

    # ==================== PRE-COMPUTE GLCM ====================
    print("\n=== Pre-computing GLCM Features ===")
    glcm_cache = {}
    for img_path in tqdm(images):
        full_path = DATA_DIR / img_path
        img = cv2.imread(str(full_path))
        if img is None:
            continue
        img_resized = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
        gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
        glcm_cache[img_path] = get_glcm_features(gray)

    glcm_dim = len(list(glcm_cache.values())[0])
    print(f"GLCM feature dim: {glcm_dim}")

    # ==================== STAGE 1 MODEL (Height-Aware Backbone) ====================
    class Stage1Model(nn.Module):
        """
        Stage 1: ConvNeXt backbone with height prediction auxiliary task.
        Goal: Learn representations that understand plant height/structure.
        """
        def __init__(self):
            super().__init__()

            self.backbone = timm.create_model(
                "convnext_base.fb_in22k_ft_in1k",
                pretrained=True,
                num_classes=0,
                global_pool="avg"
            )

            feat_dim = 1024

            # Height prediction head (auxiliary)
            self.height_head = nn.Sequential(
                nn.Linear(feat_dim, 256),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(256, 1),
                nn.Sigmoid()
            )

            # Biomass prediction head
            self.biomass_head = nn.Sequential(
                nn.Linear(feat_dim, 512),
                nn.GELU(),
                nn.Dropout(0.3),
                nn.Linear(512, 256),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(256, 5)
            )

        def forward(self, x):
            features = self.backbone(x)  # (B, 1024)
            height_pred = self.height_head(features)
            biomass_pred = self.biomass_head(features)
            return biomass_pred, height_pred, features

    # ==================== STAGE 2 MODEL (Frozen Backbone + GLCM Fusion) ====================
    class Stage2Model(nn.Module):
        """
        Stage 2: Frozen backbone features + GLCM fusion.
        Goal: Learn optimal fusion of pre-learned features with texture.
        """
        def __init__(self, glcm_dim, backbone_state_dict=None):
            super().__init__()

            # Load frozen backbone from Stage 1
            self.backbone = timm.create_model(
                "convnext_base.fb_in22k_ft_in1k",
                pretrained=False,
                num_classes=0,
                global_pool="avg"
            )

            if backbone_state_dict is not None:
                self.backbone.load_state_dict(backbone_state_dict)

            # FREEZE backbone
            for param in self.backbone.parameters():
                param.requires_grad = False

            feat_dim = 1024

            # GLCM projection (important: don't let GLCM drown)
            self.glcm_proj = nn.Sequential(
                nn.Linear(glcm_dim, 64),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(64, 128),
                nn.GELU(),
            )

            # Attention-based fusion
            fusion_dim = feat_dim + 128  # 1024 + 128 = 1152

            # Cross-attention: GLCM attends to backbone features
            self.cross_attention = nn.MultiheadAttention(
                embed_dim=128,
                num_heads=4,
                dropout=0.1,
                batch_first=True
            )

            # Project backbone features for attention
            self.backbone_to_kv = nn.Linear(feat_dim, 128)

            # Final fusion head
            self.fusion_head = nn.Sequential(
                nn.Linear(feat_dim + 128, 512),  # backbone + attended_glcm
                nn.GELU(),
                nn.Dropout(0.3),
                nn.Linear(512, 256),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(256, 5)
            )

        def forward(self, x, glcm_features):
            # Get frozen backbone features
            with torch.no_grad():
                backbone_feat = self.backbone(x)  # (B, 1024)

            # Project GLCM
            glcm_proj = self.glcm_proj(glcm_features)  # (B, 128)

            # Cross-attention: GLCM queries backbone
            backbone_kv = self.backbone_to_kv(backbone_feat)  # (B, 128)

            # Reshape for attention: (B, 1, 128)
            glcm_q = glcm_proj.unsqueeze(1)
            backbone_kv = backbone_kv.unsqueeze(1)

            attended, _ = self.cross_attention(glcm_q, backbone_kv, backbone_kv)
            attended = attended.squeeze(1)  # (B, 128)

            # Fusion
            fused = torch.cat([backbone_feat, attended], dim=1)
            output = self.fusion_head(fused)

            return output

    # ==================== DATASET ====================
    class BiomassDataset(torch.utils.data.Dataset):
        def __init__(self, df, glcm_cache, height_max, mode="train"):
            self.df = df.reset_index(drop=True)
            self.glcm_cache = glcm_cache
            self.height_max = height_max
            self.mode = mode

        def __len__(self):
            return len(self.df)

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            img_path = row["image_path"]

            full_path = DATA_DIR / img_path
            img = cv2.imread(str(full_path))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

            # Normalize
            img = img.astype(np.float32) / 255.0
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            img = (img - mean) / std
            img = img.transpose(2, 0, 1)

            # Targets
            targets = np.array([
                row["Clover_g"],
                row["Dead_g"],
                row["GDM_g"],
                row["Green_g"],
                row["Total_Dry_Biomass_g"]
            ], dtype=np.float32)

            # Height (normalized)
            height = row["Height_Ave_cm"] / self.height_max

            # GLCM
            glcm = self.glcm_cache.get(img_path, np.zeros(glcm_dim, dtype=np.float32))

            return {
                "image": torch.from_numpy(img),
                "targets": torch.from_numpy(targets),
                "height": torch.tensor(height, dtype=torch.float32),
                "glcm": torch.from_numpy(glcm)
            }

    # ==================== LOSS & METRICS ====================
    def weighted_mse_loss(pred, target):
        """Target-weighted MSE loss."""
        # Work in log space for better distribution
        pred_log = torch.log1p(F.softplus(pred))
        target_log = torch.log1p(target)

        # Weights: Total=0.5, GDM=0.2, others=0.1 each
        # Order: Clover, Dead, GDM, Green, Total
        weights = torch.tensor([0.1, 0.1, 0.2, 0.1, 0.5], device=pred.device)

        mse = (pred_log - target_log) ** 2
        weighted_mse = (mse * weights).sum(dim=1).mean()

        return weighted_mse

    def compute_r2(y_true, y_pred):
        """Competition metric."""
        y_true_log = np.log1p(y_true)
        y_pred_log = np.log1p(np.clip(y_pred, 0, None))

        target_names = ["Clover", "Dead", "GDM", "Green", "Total"]
        weights = [0.1, 0.1, 0.2, 0.1, 0.5]

        weighted_r2 = 0
        for i, (name, weight) in enumerate(zip(target_names, weights)):
            ss_res = np.sum((y_true_log[:, i] - y_pred_log[:, i]) ** 2)
            ss_tot = np.sum((y_true_log[:, i] - np.mean(y_true_log[:, i])) ** 2)
            r2 = 1 - ss_res / (ss_tot + 1e-8)
            weighted_r2 += weight * r2

        return weighted_r2

    # ==================== TRAINING LOOP ====================
    print("\n=== 2-Stage Training ===")

    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    stage1_results = []
    stage2_results = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(pivot_df)):
        print(f"\n{'='*60}")
        print(f"Fold {fold+1}/5: Train={len(train_idx)}, Val={len(val_idx)}")
        print(f"{'='*60}")

        train_df_fold = pivot_df.iloc[train_idx]
        val_df_fold = pivot_df.iloc[val_idx]

        train_dataset = BiomassDataset(train_df_fold, glcm_cache, height_max, "train")
        val_dataset = BiomassDataset(val_df_fold, glcm_cache, height_max, "val")

        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4
        )
        val_loader = torch.utils.data.DataLoader(
            val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4
        )

        # ==================== STAGE 1 ====================
        print(f"\n--- Stage 1: Height-Aware Backbone Training ({STAGE1_EPOCHS} epochs) ---")

        model1 = Stage1Model().to(DEVICE)

        optimizer1 = torch.optim.AdamW([
            {'params': model1.backbone.parameters(), 'lr': 1e-5},
            {'params': model1.height_head.parameters(), 'lr': 1e-4},
            {'params': model1.biomass_head.parameters(), 'lr': 1e-4},
        ], weight_decay=0.01)

        scheduler1 = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer1, T_max=STAGE1_EPOCHS
        )

        best_r2_s1 = -float('inf')
        best_backbone_state = None

        for epoch in range(STAGE1_EPOCHS):
            # Training
            model1.train()
            train_loss = 0
            for batch in train_loader:
                images = batch["image"].to(DEVICE)
                targets = batch["targets"].to(DEVICE)
                heights = batch["height"].to(DEVICE)

                optimizer1.zero_grad()
                biomass_pred, height_pred, _ = model1(images)

                # Biomass loss
                biomass_loss = weighted_mse_loss(biomass_pred, targets)

                # Height loss (MSE in normalized space)
                height_loss = F.mse_loss(height_pred.squeeze(), heights)

                # Combined loss (height as auxiliary)
                loss = biomass_loss + 0.3 * height_loss

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model1.parameters(), 1.0)
                optimizer1.step()

                train_loss += loss.item()

            scheduler1.step()
            train_loss /= len(train_loader)

            # Validation
            model1.eval()
            all_preds = []
            all_targets = []
            with torch.no_grad():
                for batch in val_loader:
                    images = batch["image"].to(DEVICE)
                    targets = batch["targets"].numpy()

                    biomass_pred, _, _ = model1(images)
                    preds = F.softplus(biomass_pred).cpu().numpy()

                    all_preds.append(preds)
                    all_targets.append(targets)

            all_preds = np.vstack(all_preds)
            all_targets = np.vstack(all_targets)
            val_r2 = compute_r2(all_targets, all_preds)

            print(f"Stage1 Epoch {epoch+1}/{STAGE1_EPOCHS}: Loss={train_loss:.4f}, Val R²={val_r2:.4f}")

            if val_r2 > best_r2_s1:
                best_r2_s1 = val_r2
                # Save backbone state dict
                best_backbone_state = {k: v.cpu().clone() for k, v in model1.backbone.state_dict().items()}

        print(f"\nStage 1 Best Val R²: {best_r2_s1:.4f}")
        stage1_results.append(best_r2_s1)

        # ==================== STAGE 2 ====================
        print(f"\n--- Stage 2: GLCM Fusion Training ({STAGE2_EPOCHS} epochs) ---")

        # Free Stage 1 model memory
        del model1
        gc.collect()
        torch.cuda.empty_cache()

        # Create Stage 2 model with frozen backbone from Stage 1
        model2 = Stage2Model(glcm_dim, best_backbone_state).to(DEVICE)

        # Only train fusion components
        optimizer2 = torch.optim.AdamW([
            {'params': model2.glcm_proj.parameters(), 'lr': 1e-3},
            {'params': model2.cross_attention.parameters(), 'lr': 1e-3},
            {'params': model2.backbone_to_kv.parameters(), 'lr': 1e-3},
            {'params': model2.fusion_head.parameters(), 'lr': 1e-3},
        ], weight_decay=0.01)

        scheduler2 = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer2, T_max=STAGE2_EPOCHS
        )

        best_r2_s2 = -float('inf')
        best_model_state = None

        for epoch in range(STAGE2_EPOCHS):
            # Training
            model2.train()
            train_loss = 0
            for batch in train_loader:
                images = batch["image"].to(DEVICE)
                targets = batch["targets"].to(DEVICE)
                glcm = batch["glcm"].to(DEVICE)

                optimizer2.zero_grad()
                preds = model2(images, glcm)
                loss = weighted_mse_loss(preds, targets)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model2.parameters(), 1.0)
                optimizer2.step()

                train_loss += loss.item()

            scheduler2.step()
            train_loss /= len(train_loader)

            # Validation
            model2.eval()
            all_preds = []
            all_targets = []
            with torch.no_grad():
                for batch in val_loader:
                    images = batch["image"].to(DEVICE)
                    targets = batch["targets"].numpy()
                    glcm = batch["glcm"].to(DEVICE)

                    preds = model2(images, glcm)
                    preds = F.softplus(preds).cpu().numpy()

                    all_preds.append(preds)
                    all_targets.append(targets)

            all_preds = np.vstack(all_preds)
            all_targets = np.vstack(all_targets)
            val_r2 = compute_r2(all_targets, all_preds)

            print(f"Stage2 Epoch {epoch+1}/{STAGE2_EPOCHS}: Loss={train_loss:.4f}, Val R²={val_r2:.4f}")

            if val_r2 > best_r2_s2:
                best_r2_s2 = val_r2
                best_model_state = {k: v.cpu().clone() for k, v in model2.state_dict().items()}

        print(f"\nStage 2 Best Val R²: {best_r2_s2:.4f}")
        stage2_results.append(best_r2_s2)

        # Save best model for this fold
        torch.save(best_model_state, DATA_DIR / f"2stage_fold{fold}.pth")
        vol.commit()

        # Cleanup
        del model2
        gc.collect()
        torch.cuda.empty_cache()

    # ==================== SUMMARY ====================
    print(f"\n{'='*60}")
    print("2-STAGE TRAINING RESULTS")
    print(f"{'='*60}")

    print("\nStage 1 (Height-Aware Backbone):")
    for i, r2 in enumerate(stage1_results):
        print(f"  Fold {i+1}: {r2:.4f}")
    print(f"  Mean: {np.mean(stage1_results):.4f} ± {np.std(stage1_results):.4f}")

    print("\nStage 2 (GLCM Fusion):")
    for i, r2 in enumerate(stage2_results):
        print(f"  Fold {i+1}: {r2:.4f}")
    print(f"  Mean: {np.mean(stage2_results):.4f} ± {np.std(stage2_results):.4f}")

    improvement = np.mean(stage2_results) - np.mean(stage1_results)
    print(f"\nImprovement from GLCM fusion: {improvement:+.4f}")

@app.local_entrypoint()
def main():
    train_2stage.remote()
