"""
Stacking Pipeline for Biomass Prediction
=========================================
Combines multiple trained models using ridge regression in log1p space.

Models to stack:
- V17 3-Stream (0.72 LB) - anchor
- V15 2-Stream (0.71 LB) - diversity
- V13 Gating (0.68 LB) - smallest CV-LB gap
- SigLIP2-SO400M (0.71 CV) - different backbone family

Strategy:
1. Generate OOF predictions for each model
2. Train ridge/elastic-net blender in log1p-space
3. Generate test predictions
4. Create submission
"""

import modal
import os

app = modal.App("stacking-pipeline")
vol = modal.Volume.from_name("biomass-data", create_if_missing=True)
DATA_DIR = "/data"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1-mesa-glx", "libglib2.0-0")
    .pip_install(
        "torch==2.5.0", "torchvision",
        extra_options="--index-url https://download.pytorch.org/whl/cu121"
    )
    .pip_install(
        "timm>=0.9.0", "opencv-python-headless",
        "pandas", "numpy<2", "tqdm", "scikit-learn", "albumentations"
    )
)


@app.function(
    image=image,
    gpu="A100",
    timeout=14400,
    volumes={DATA_DIR: vol}
)
def generate_oof_predictions():
    """Generate OOF predictions for all models we want to stack."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    import cv2
    import pandas as pd
    import numpy as np
    from pathlib import Path
    from tqdm import tqdm
    from sklearn.model_selection import KFold
    from sklearn.metrics import r2_score
    from sklearn.linear_model import Ridge, ElasticNet
    import json
    import timm
    import warnings
    import gc
    warnings.filterwarnings("ignore")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(DATA_DIR)

    print("=" * 60)
    print("STACKING PIPELINE")
    print("=" * 60)
    print(f"Device: {device}")

    # Load data
    raw_df = pd.read_csv(data_path / "train.csv")
    img_data = []
    for img_path in raw_df["image_path"].unique():
        img_rows = raw_df[raw_df["image_path"] == img_path]
        first_row = img_rows.iloc[0]
        row_data = {"image_path": img_path, "State": first_row["State"]}
        for _, row in img_rows.iterrows():
            row_data[row["target_name"]] = row["target"]
        if all(t in row_data for t in ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]):
            img_data.append(row_data)
    train_df = pd.DataFrame(img_data)
    print(f"Total training images: {len(train_df)}")

    TARGET_COLS = ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]
    SEED = 42
    N_FOLDS = 5

    # =========================================================================
    # MODEL DEFINITIONS (simplified for inference)
    # =========================================================================

    class DINOv2ThreeStream(nn.Module):
        """V17 3-stream model for inference."""
        def __init__(self, model_name="vit_large_patch14_dinov2.lvd142m",
                     n_targets=3, hidden_dim=512, proj_dim=256, patch_hidden=128,
                     dropout=0.1, token_dropout=0.0):
            super().__init__()
            self.backbone = timm.create_model(model_name, pretrained=False, num_classes=0)
            self.embed_dim = self.backbone.embed_dim
            self.n_targets = n_targets
            self.token_dropout = token_dropout

            self.proj_layer = nn.Sequential(
                nn.LayerNorm(self.embed_dim),
                nn.Linear(self.embed_dim, proj_dim)
            )
            self.density_head = nn.Sequential(
                nn.Linear(proj_dim, patch_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(patch_hidden, n_targets),
                nn.Softplus()
            )
            pooled_dim = proj_dim * 3
            self.mean_head = nn.Sequential(
                nn.Linear(pooled_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_targets)
            )
            self.logvar_head = nn.Sequential(
                nn.Linear(pooled_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_targets)
            )

        def _extract_features(self, x):
            features = self.backbone.forward_features(x)
            if hasattr(self.backbone, 'num_prefix_tokens'):
                cls_token = features[:, 0]
                patch_tokens = features[:, self.backbone.num_prefix_tokens:]
            else:
                cls_token = features[:, 0]
                patch_tokens = features[:, 1:]

            patch_norms = patch_tokens.norm(dim=-1).clamp_min(1e-9)
            saliency_weights = patch_norms / patch_norms.sum(dim=-1, keepdim=True)

            patch_proj = self.proj_layer(patch_tokens)
            cls_proj = self.proj_layer(cls_token)
            avg_pool = patch_proj.mean(dim=1)
            saliency_pool = torch.einsum('bn,bnd->bd', saliency_weights, patch_proj)
            pooled = torch.cat([cls_proj, avg_pool, saliency_pool], dim=1)
            return pooled, patch_proj, saliency_weights

        def forward(self, left_img, center_img, right_img, training=False):
            pooled_left, patches_left, sal_left = self._extract_features(left_img)
            pooled_center, patches_center, sal_center = self._extract_features(center_img)
            pooled_right, patches_right, sal_right = self._extract_features(right_img)

            density_left = self.density_head(patches_left)
            density_center = self.density_head(patches_center)
            density_right = self.density_head(patches_right)

            patch_pred_left = torch.einsum('bn,bnt->bt', sal_left, density_left)
            patch_pred_center = torch.einsum('bn,bnt->bt', sal_center, density_center)
            patch_pred_right = torch.einsum('bn,bnt->bt', sal_right, density_right)

            mu_left = self.mean_head(pooled_left)
            mu_center = self.mean_head(pooled_center)
            mu_right = self.mean_head(pooled_right)

            logvar_left = torch.clamp(self.logvar_head(pooled_left), -6, 3)
            logvar_center = torch.clamp(self.logvar_head(pooled_center), -6, 3)
            logvar_right = torch.clamp(self.logvar_head(pooled_right), -6, 3)

            w_left = torch.exp(-logvar_left)
            w_center = torch.exp(-logvar_center)
            w_right = torch.exp(-logvar_right)
            w_sum = w_left + w_center + w_right + 1e-6

            mu_fused = (w_left * mu_left + w_center * mu_center + w_right * mu_right) / w_sum
            patch_pred_fused = (w_left * patch_pred_left + w_center * patch_pred_center + w_right * patch_pred_right) / w_sum
            final_pred = (mu_fused + patch_pred_fused) / 2

            return {'pred': final_pred}

    class DINOv2TwoStream(nn.Module):
        """V15 2-stream model for inference."""
        def __init__(self, model_name="vit_large_patch14_dinov2.lvd142m",
                     n_targets=3, hidden_dim=512, proj_dim=256, patch_hidden=128,
                     dropout=0.1):
            super().__init__()
            self.backbone = timm.create_model(model_name, pretrained=False, num_classes=0)
            self.embed_dim = self.backbone.embed_dim

            self.proj_layer = nn.Sequential(
                nn.LayerNorm(self.embed_dim),
                nn.Linear(self.embed_dim, proj_dim)
            )
            self.density_head = nn.Sequential(
                nn.Linear(proj_dim, patch_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(patch_hidden, n_targets),
                nn.Softplus()
            )
            pooled_dim = proj_dim * 3
            self.mean_head = nn.Sequential(
                nn.Linear(pooled_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_targets)
            )
            self.logvar_head = nn.Sequential(
                nn.Linear(pooled_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_targets)
            )

        def _extract_features(self, x):
            features = self.backbone.forward_features(x)
            cls_token = features[:, 0]
            patch_tokens = features[:, 1:]

            patch_norms = patch_tokens.norm(dim=-1).clamp_min(1e-9)
            saliency_weights = patch_norms / patch_norms.sum(dim=-1, keepdim=True)

            patch_proj = self.proj_layer(patch_tokens)
            cls_proj = self.proj_layer(cls_token)
            avg_pool = patch_proj.mean(dim=1)
            saliency_pool = torch.einsum('bn,bnd->bd', saliency_weights, patch_proj)
            pooled = torch.cat([cls_proj, avg_pool, saliency_pool], dim=1)
            return pooled, patch_proj, saliency_weights

        def forward(self, left_img, right_img, training=False):
            pooled_left, patches_left, sal_left = self._extract_features(left_img)
            pooled_right, patches_right, sal_right = self._extract_features(right_img)

            density_left = self.density_head(patches_left)
            density_right = self.density_head(patches_right)

            patch_pred_left = torch.einsum('bn,bnt->bt', sal_left, density_left)
            patch_pred_right = torch.einsum('bn,bnt->bt', sal_right, density_right)

            mu_left = self.mean_head(pooled_left)
            mu_right = self.mean_head(pooled_right)

            logvar_left = torch.clamp(self.logvar_head(pooled_left), -6, 3)
            logvar_right = torch.clamp(self.logvar_head(pooled_right), -6, 3)

            w_left = torch.exp(-logvar_left)
            w_right = torch.exp(-logvar_right)
            w_sum = w_left + w_right + 1e-6

            mu_fused = (w_left * mu_left + w_right * mu_right) / w_sum
            patch_pred_fused = (w_left * patch_pred_left + w_right * patch_pred_right) / w_sum
            final_pred = (mu_fused + patch_pred_fused) / 2

            return {'pred': final_pred}

    # =========================================================================
    # DATASET
    # =========================================================================

    class BiomassDataset3Stream(Dataset):
        def __init__(self, df, data_dir, img_size=518):
            self.df = df.reset_index(drop=True)
            self.data_dir = Path(data_dir)
            self.img_size = img_size
            self.target_cols = TARGET_COLS
            self.mean = np.array([0.485, 0.456, 0.406])
            self.std = np.array([0.229, 0.224, 0.225])

        def __len__(self):
            return len(self.df)

        def _extract_crops(self, img):
            h, w = img.shape[:2]
            crop_w = h
            left = img[:, 0:crop_w]
            center = img[:, w//4:w//4 + crop_w]
            right = img[:, w - crop_w:w]
            left = cv2.resize(left, (self.img_size, self.img_size))
            center = cv2.resize(center, (self.img_size, self.img_size))
            right = cv2.resize(right, (self.img_size, self.img_size))
            return left, center, right

        def _normalize(self, img):
            img = img.astype(np.float32) / 255.0
            img = (img - self.mean) / self.std
            return img.transpose(2, 0, 1)

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            img_path = self.data_dir / row["image_path"]
            img = cv2.imread(str(img_path))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            left, center, right = self._extract_crops(img)
            left = torch.tensor(self._normalize(left), dtype=torch.float32)
            center = torch.tensor(self._normalize(center), dtype=torch.float32)
            right = torch.tensor(self._normalize(right), dtype=torch.float32)
            targets = torch.tensor([row[c] for c in self.target_cols], dtype=torch.float32)
            return left, center, right, targets, idx

    class BiomassDataset2Stream(Dataset):
        def __init__(self, df, data_dir, img_size=518):
            self.df = df.reset_index(drop=True)
            self.data_dir = Path(data_dir)
            self.img_size = img_size
            self.target_cols = TARGET_COLS
            self.mean = np.array([0.485, 0.456, 0.406])
            self.std = np.array([0.229, 0.224, 0.225])

        def __len__(self):
            return len(self.df)

        def _extract_crops(self, img):
            h, w = img.shape[:2]
            crop_w = h
            left = img[:, 0:crop_w]
            right = img[:, w - crop_w:w]
            left = cv2.resize(left, (self.img_size, self.img_size))
            right = cv2.resize(right, (self.img_size, self.img_size))
            return left, right

        def _normalize(self, img):
            img = img.astype(np.float32) / 255.0
            img = (img - self.mean) / self.std
            return img.transpose(2, 0, 1)

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            img_path = self.data_dir / row["image_path"]
            img = cv2.imread(str(img_path))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            left, right = self._extract_crops(img)
            left = torch.tensor(self._normalize(left), dtype=torch.float32)
            right = torch.tensor(self._normalize(right), dtype=torch.float32)
            targets = torch.tensor([row[c] for c in self.target_cols], dtype=torch.float32)
            return left, right, targets, idx

    # =========================================================================
    # OOF GENERATION
    # =========================================================================

    def generate_oof_v17(train_df, data_path, device):
        """Generate OOF predictions for V17 3-stream model."""
        print("\n" + "=" * 60)
        print("Generating OOF for V17 3-Stream")
        print("=" * 60)

        oof_preds = np.zeros((len(train_df), 3))
        kfold = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

        for fold, (train_idx, val_idx) in enumerate(kfold.split(train_df)):
            print(f"\nFold {fold}")

            # Load model
            model = DINOv2ThreeStream().to(device)
            weights_path = data_path / f"dinov2_v17_3stream_fold{fold}.pth"
            if not weights_path.exists():
                print(f"  WARNING: {weights_path} not found, skipping")
                continue

            state_dict = torch.load(weights_path, map_location=device)
            model.load_state_dict(state_dict, strict=False)
            model.eval()

            # Create dataset for validation fold
            val_df = train_df.iloc[val_idx]
            val_ds = BiomassDataset3Stream(val_df, data_path)
            val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=4)

            # Generate predictions
            fold_preds = []
            fold_indices = []
            with torch.no_grad():
                for left, center, right, targets, indices in tqdm(val_loader, desc=f"Fold {fold}"):
                    left = left.to(device)
                    center = center.to(device)
                    right = right.to(device)
                    outputs = model(left, center, right, training=False)
                    fold_preds.append(outputs['pred'].cpu().numpy())
                    fold_indices.extend(indices.numpy())

            fold_preds = np.vstack(fold_preds)
            for i, idx in enumerate(fold_indices):
                oof_preds[val_idx[i]] = fold_preds[i]

            del model
            gc.collect()
            torch.cuda.empty_cache()

        return oof_preds

    def generate_oof_v15(train_df, data_path, device):
        """Generate OOF predictions for V15 2-stream model."""
        print("\n" + "=" * 60)
        print("Generating OOF for V15 2-Stream (Triple Innovation)")
        print("=" * 60)

        oof_preds = np.zeros((len(train_df), 3))
        kfold = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)

        for fold, (train_idx, val_idx) in enumerate(kfold.split(train_df)):
            print(f"\nFold {fold}")

            model = DINOv2TwoStream().to(device)

            # Try different weight file names
            for name in [f"dinov2_v15_innovations_fold{fold}.pth",
                        f"dinov2_2stream_v15_fold{fold}.pth"]:
                weights_path = data_path / name
                if weights_path.exists():
                    break

            if not weights_path.exists():
                print(f"  WARNING: V15 weights not found for fold {fold}, skipping")
                continue

            state_dict = torch.load(weights_path, map_location=device)
            model.load_state_dict(state_dict, strict=False)
            model.eval()

            val_df = train_df.iloc[val_idx]
            val_ds = BiomassDataset2Stream(val_df, data_path)
            val_loader = DataLoader(val_ds, batch_size=4, shuffle=False, num_workers=4)

            fold_preds = []
            fold_indices = []
            with torch.no_grad():
                for left, right, targets, indices in tqdm(val_loader, desc=f"Fold {fold}"):
                    left = left.to(device)
                    right = right.to(device)
                    outputs = model(left, right, training=False)
                    fold_preds.append(outputs['pred'].cpu().numpy())
                    fold_indices.extend(indices.numpy())

            fold_preds = np.vstack(fold_preds)
            for i, idx in enumerate(fold_indices):
                oof_preds[val_idx[i]] = fold_preds[i]

            del model
            gc.collect()
            torch.cuda.empty_cache()

        return oof_preds

    # =========================================================================
    # STACKING
    # =========================================================================

    print("\n" + "=" * 60)
    print("STEP 1: Generate OOF Predictions")
    print("=" * 60)

    # Get ground truth
    y_true = train_df[TARGET_COLS].values
    print(f"Ground truth shape: {y_true.shape}")

    # Generate OOF for each model
    oof_v17 = generate_oof_v17(train_df, data_path, device)
    oof_v15 = generate_oof_v15(train_df, data_path, device)

    # Check individual model performance
    print("\n" + "=" * 60)
    print("STEP 2: Individual Model Performance")
    print("=" * 60)

    def eval_model(name, oof, y_true):
        r2_scores = []
        for i, target in enumerate(TARGET_COLS):
            # Filter out zeros (models may not have predictions for all samples)
            mask = oof[:, i] != 0
            if mask.sum() > 0:
                r2 = r2_score(y_true[mask, i], oof[mask, i])
            else:
                r2 = 0
            r2_scores.append(r2)
        mean_r2 = np.mean(r2_scores)
        print(f"{name}: Clover={r2_scores[0]:.4f}, Dead={r2_scores[1]:.4f}, Green={r2_scores[2]:.4f}, Mean={mean_r2:.4f}")
        return r2_scores

    r2_v17 = eval_model("V17 3-Stream", oof_v17, y_true)
    r2_v15 = eval_model("V15 2-Stream", oof_v15, y_true)

    print("\n" + "=" * 60)
    print("STEP 3: Train Stacking Model (Ridge in log1p space)")
    print("=" * 60)

    # Stack features (in log1p space for metric alignment)
    oof_v17_log = np.log1p(np.clip(oof_v17, 0, None))
    oof_v15_log = np.log1p(np.clip(oof_v15, 0, None))
    y_true_log = np.log1p(y_true)

    # Combine OOF predictions as features
    X_stack = np.hstack([oof_v17_log, oof_v15_log])
    print(f"Stacking features shape: {X_stack.shape}")

    # Train ridge regression for each target
    ridge_models = []
    stacked_r2 = []

    for i, target in enumerate(TARGET_COLS):
        ridge = Ridge(alpha=1.0)
        ridge.fit(X_stack, y_true_log[:, i])
        pred_log = ridge.predict(X_stack)
        r2 = r2_score(y_true_log[:, i], pred_log)
        stacked_r2.append(r2)
        ridge_models.append(ridge)
        print(f"{target}: Stacked R² (log space) = {r2:.4f}")

    print(f"\nMean Stacked R² (log space): {np.mean(stacked_r2):.4f}")

    # Save stacking weights
    stacking_result = {
        "models": ["v17_3stream", "v15_2stream"],
        "n_targets": 3,
        "target_names": ["clover", "dead", "green"],
        "ridge_alpha": 1.0,
        "ridge_coefs": [m.coef_.tolist() for m in ridge_models],
        "ridge_intercepts": [m.intercept_.tolist() if hasattr(m.intercept_, 'tolist') else float(m.intercept_) for m in ridge_models],
        "individual_r2": {
            "v17": r2_v17,
            "v15": r2_v15
        },
        "stacked_r2_log": stacked_r2,
        "mean_stacked_r2_log": float(np.mean(stacked_r2))
    }

    # Save
    with open(data_path / "stacking_v17_v15.json", "w") as f:
        json.dump(stacking_result, f, indent=2)

    # Save OOF predictions
    np.savez(data_path / "oof_predictions.npz",
             v17=oof_v17,
             v15=oof_v15,
             y_true=y_true,
             image_paths=train_df["image_path"].values)

    vol.commit()
    print(f"\nStacking weights saved to {data_path / 'stacking_v17_v15.json'}")
    print(f"OOF predictions saved to {data_path / 'oof_predictions.npz'}")

    return stacking_result


@app.local_entrypoint()
def main():
    result = generate_oof_predictions.remote()
    print("\n" + "=" * 60)
    print("STACKING COMPLETE")
    print("=" * 60)
    print(f"Individual R²: {result['individual_r2']}")
    print(f"Stacked R² (log): {result['stacked_r2_log']}")
    print(f"Mean Stacked R²: {result['mean_stacked_r2_log']:.4f}")
