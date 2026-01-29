"""
OOF Ridge Stacking
==================
Stack multiple models using Out-of-Fold predictions and Ridge regression.

Models to stack:
1. DINOv2 4-stream V2 (0.7919 CV)
2. DINOv3 V15b (0.7529 CV)
3. DINOv2 V15 original (0.7957 CV) - if available

Process:
1. Load each model's fold weights
2. Generate OOF predictions for training data
3. Train Ridge regression on stacked OOF predictions
4. Save stacking weights for inference
"""

import modal
import os

app = modal.App("oof-ridge-stacking")
vol = modal.Volume.from_name("biomass-data", create_if_missing=True)
DATA_DIR = "/data"
hf_secret = modal.Secret.from_name("huggingface-secret")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1-mesa-glx", "libglib2.0-0")
    .pip_install(
        "torch==2.5.0", "torchvision",
        extra_options="--index-url https://download.pytorch.org/whl/cu121"
    )
    .pip_install(
        "accelerate", "transformers>=4.56.0", "timm>=0.9.0",
        "opencv-python-headless", "pandas", "numpy<2",
        "tqdm", "scikit-learn", "albumentations"
    )
)


@app.function(
    image=image,
    gpu="A100",
    timeout=7200,
    volumes={DATA_DIR: vol},
    secrets=[hf_secret]
)
def generate_oof_and_stack():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    from torch.cuda.amp import autocast
    import timm
    import cv2
    import pandas as pd
    import numpy as np
    from pathlib import Path
    from tqdm import tqdm
    from sklearn.model_selection import KFold
    from sklearn.linear_model import Ridge
    from sklearn.metrics import r2_score
    import pickle
    import json
    import gc
    import warnings
    warnings.filterwarnings("ignore")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(DATA_DIR)

    print("=" * 60)
    print("OOF RIDGE STACKING")
    print("=" * 60)

    # =====================================================
    # MODEL DEFINITIONS (must match training exactly!)
    # =====================================================

    class DINOv24StreamV2(nn.Module):
        """DINOv2 4-stream V2 with V15-style architecture."""
        def __init__(self, model_name="vit_large_patch14_dinov2.lvd142m", n_targets=3,
                     hidden_dim=512, proj_dim=256, patch_hidden=128, dropout=0.1,
                     token_dropout=0.3, num_windows=4, unfreeze_layers=4):
            super().__init__()

            self.backbone = timm.create_model(model_name, pretrained=False, num_classes=0)
            self.embed_dim = self.backbone.embed_dim
            self.n_targets = n_targets
            self.token_dropout = token_dropout
            self.num_windows = num_windows

            # SHARED projection layer (matches training!)
            self.proj_layer = nn.Sequential(
                nn.LayerNorm(self.embed_dim),
                nn.Linear(self.embed_dim, proj_dim)
            )

            # SHARED density head
            self.density_head = nn.Sequential(
                nn.Linear(proj_dim, patch_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(patch_hidden, n_targets),
                nn.Softplus()
            )

            # Pooled dim: CLS + avg + saliency = 3 * proj_dim
            pooled_dim = proj_dim * 3

            # SHARED heteroscedastic heads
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

        def _extract_attention_saliency(self, attn_weights, num_patches):
            if attn_weights is None:
                return None
            if attn_weights.dim() == 4:
                cls_attn = attn_weights[:, :, 0, 1:num_patches+1].mean(dim=1)
            elif attn_weights.dim() == 3:
                cls_attn = attn_weights[:, 0, 1:num_patches+1]
            else:
                return None
            return cls_attn / (cls_attn.sum(dim=-1, keepdim=True) + 1e-6)

        def _extract_features(self, x):
            features = self.backbone.forward_features(x)
            cls_token = features[:, 0]
            patch_tokens = features[:, 1:]
            num_patches = patch_tokens.shape[1]

            patch_norms = patch_tokens.norm(dim=-1).clamp_min(1e-9)
            saliency_weights = patch_norms / patch_norms.sum(dim=-1, keepdim=True)

            patch_proj = self.proj_layer(patch_tokens)
            cls_proj = self.proj_layer(cls_token)
            avg_pool = patch_proj.mean(dim=1)
            saliency_pool = torch.einsum('bn,bnd->bd', saliency_weights, patch_proj)
            pooled = torch.cat([cls_proj, avg_pool, saliency_pool], dim=1)

            return pooled, patch_proj, saliency_weights

        def forward(self, windows, training=False):
            all_mu = []
            all_logvar = []
            all_patch_pred = []

            for k, x in enumerate(windows):
                pooled, patches, saliency = self._extract_features(x)
                density = self.density_head(patches)

                if training and self.token_dropout > 0:
                    B, N, T = density.shape
                    mask = (torch.rand(B, N, 1, device=density.device) > self.token_dropout).float()
                    density = density * mask
                    sal = saliency * mask.squeeze(-1)
                    sal = sal / (sal.sum(dim=1, keepdim=True) + 1e-6)
                else:
                    sal = saliency

                patch_pred = torch.einsum('bn,bnt->bt', sal, density)
                mu = self.mean_head(pooled)
                logvar = self.logvar_head(pooled).clamp(-10, 10)

                all_mu.append(mu)
                all_logvar.append(logvar)
                all_patch_pred.append(patch_pred)

            all_mu = torch.stack(all_mu, dim=1)
            all_logvar = torch.stack(all_logvar, dim=1)
            all_patch_pred = torch.stack(all_patch_pred, dim=1)

            w = torch.exp(-all_logvar)
            w_sum = w.sum(dim=1) + 1e-6

            mu_fused = (w * all_mu).sum(dim=1) / w_sum
            patch_fused = (w * all_patch_pred).sum(dim=1) / w_sum
            final_pred = (mu_fused + patch_fused) / 2

            return final_pred

    class DINOv3V15b(nn.Module):
        """DINOv3 V15b for complementarity - matches training script exactly."""
        def __init__(self, model_name="facebook/dinov3-vith16plus-pretrain-lvd1689m",
                     n_targets=3, hidden_dim=512, proj_dim=256, patch_hidden=128,
                     dropout=0.2, token_dropout=0.4, num_register_tokens=4, unfreeze_layers=2):
            super().__init__()

            from transformers import AutoModel
            self.backbone = AutoModel.from_pretrained(model_name)
            self.embed_dim = self.backbone.config.hidden_size
            self.n_targets = n_targets
            self.token_dropout = token_dropout
            self.num_register_tokens = num_register_tokens

            # Project to fixed dimension (matches training!)
            self.proj_left = nn.Sequential(
                nn.LayerNorm(self.embed_dim),
                nn.Linear(self.embed_dim, proj_dim)
            )
            self.proj_right = nn.Sequential(
                nn.LayerNorm(self.embed_dim),
                nn.Linear(self.embed_dim, proj_dim)
            )
            self.register_proj_left = nn.Sequential(
                nn.LayerNorm(self.embed_dim),
                nn.Linear(self.embed_dim, proj_dim)
            )
            self.register_proj_right = nn.Sequential(
                nn.LayerNorm(self.embed_dim),
                nn.Linear(self.embed_dim, proj_dim)
            )
            self.saliency_proj = nn.Linear(self.embed_dim, 1)

            self.patch_density_left = nn.Sequential(
                nn.Linear(proj_dim, patch_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(patch_hidden, n_targets),
                nn.Softplus()
            )
            self.patch_density_right = nn.Sequential(
                nn.Linear(proj_dim, patch_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(patch_hidden, n_targets),
                nn.Softplus()
            )

            # Pooled dim: CLS + avg + saliency + register = 4 * proj_dim
            pooled_dim = proj_dim * 4
            self.mean_head_left = nn.Sequential(
                nn.Linear(pooled_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_targets)
            )
            self.logvar_head_left = nn.Sequential(
                nn.Linear(pooled_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_targets)
            )
            self.mean_head_right = nn.Sequential(
                nn.Linear(pooled_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_targets)
            )
            self.logvar_head_right = nn.Sequential(
                nn.Linear(pooled_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_targets)
            )

        def _extract_features(self, pixel_values, proj_layer, register_proj):
            outputs = self.backbone(pixel_values)
            features = outputs.last_hidden_state
            cls_token = features[:, 0]
            patch_tokens = features[:, 1:]

            patch_norms = patch_tokens.norm(dim=-1).clamp_min(1e-9)
            saliency = patch_norms / patch_norms.sum(dim=-1, keepdim=True)

            patch_proj = proj_layer(patch_tokens)
            cls_proj = proj_layer(cls_token)
            avg_pool = patch_proj.mean(dim=1)
            saliency_pool = torch.einsum('bn,bnd->bd', saliency, patch_proj)
            register_pool = register_proj(patch_tokens[:, :self.num_register_tokens].mean(dim=1))

            pooled = torch.cat([cls_proj, avg_pool, saliency_pool, register_pool], dim=1)
            return pooled, patch_proj, saliency

        def forward(self, x_left, x_right, training=False):
            pooled_left, patches_left, saliency_left = self._extract_features(
                x_left, self.proj_left, self.register_proj_left)
            pooled_right, patches_right, saliency_right = self._extract_features(
                x_right, self.proj_right, self.register_proj_right)

            density_left = self.patch_density_left(patches_left)
            density_right = self.patch_density_right(patches_right)

            if training and self.token_dropout > 0:
                B, N, T = density_left.shape
                mask_left = (torch.rand(B, N, 1, device=density_left.device) > self.token_dropout).float()
                mask_right = (torch.rand(B, N, 1, device=density_right.device) > self.token_dropout).float()
                density_left = density_left * mask_left
                density_right = density_right * mask_right
                sal_left = saliency_left * mask_left.squeeze(-1)
                sal_left = sal_left / (sal_left.sum(dim=1, keepdim=True) + 1e-6)
                sal_right = saliency_right * mask_right.squeeze(-1)
                sal_right = sal_right / (sal_right.sum(dim=1, keepdim=True) + 1e-6)
            else:
                sal_left = saliency_left
                sal_right = saliency_right

            patch_pred_left = torch.einsum('bn,bnt->bt', sal_left, density_left)
            patch_pred_right = torch.einsum('bn,bnt->bt', sal_right, density_right)

            mu_left = self.mean_head_left(pooled_left)
            logvar_left = self.logvar_head_left(pooled_left).clamp(-10, 10)
            mu_right = self.mean_head_right(pooled_right)
            logvar_right = self.logvar_head_right(pooled_right).clamp(-10, 10)

            w_left = torch.exp(-logvar_left)
            w_right = torch.exp(-logvar_right)
            eps = 1e-6
            mu_fused = (w_left * mu_left + w_right * mu_right) / (w_left + w_right + eps)
            patch_pred_fused = (w_left * patch_pred_left + w_right * patch_pred_right) / (w_left + w_right + eps)
            final_pred = (mu_fused + patch_pred_fused) / 2

            return final_pred

    # =====================================================
    # DATASET
    # =====================================================

    class BiomassDataset(Dataset):
        def __init__(self, df, img_size=518):
            self.df = df.reset_index(drop=True)
            self.img_size = img_size
            self.targets = ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]
            self.data_path = Path(DATA_DIR)

        def __len__(self):
            return len(self.df)

        def _create_two_stream_crops(self, img):
            h, w = img.shape[:2]
            crop_w = int(w * 0.6)
            left_img = img[:, :crop_w]
            right_img = img[:, w - crop_w:]
            left_img = cv2.resize(left_img, (self.img_size, self.img_size))
            right_img = cv2.resize(right_img, (self.img_size, self.img_size))
            return left_img, right_img

        def _create_four_windows(self, img):
            h, w = img.shape[:2]
            win_w = int(w * 0.6)
            step = (w - win_w) // 3
            windows = []
            for i in range(4):
                start = i * step
                end = start + win_w
                win = img[:, start:min(end, w)]
                win = cv2.resize(win, (self.img_size, self.img_size))
                windows.append(win)
            return windows

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            img_path = self.data_path / row["image_path"]
            img = cv2.imread(str(img_path))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            # Create crops for both model types
            left_img, right_img = self._create_two_stream_crops(img)
            four_windows = self._create_four_windows(img)

            # Convert to tensors
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])

            def to_tensor(x):
                x = x.astype(np.float32) / 255.0
                x = (x - mean) / std
                return torch.tensor(x.transpose(2, 0, 1), dtype=torch.float32)

            left_tensor = to_tensor(left_img)
            right_tensor = to_tensor(right_img)
            window_tensors = [to_tensor(w) for w in four_windows]

            targets = torch.tensor([row[t] for t in self.targets], dtype=torch.float32)

            return {
                "left": left_tensor,
                "right": right_tensor,
                "windows": window_tensors,
                "targets": targets
            }

    def collate_fn(batch):
        return {
            "left": torch.stack([b["left"] for b in batch]),
            "right": torch.stack([b["right"] for b in batch]),
            "windows": [torch.stack([b["windows"][i] for b in batch]) for i in range(4)],
            "targets": torch.stack([b["targets"] for b in batch])
        }

    # =====================================================
    # LOAD DATA
    # =====================================================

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

    # =====================================================
    # GENERATE OOF PREDICTIONS
    # =====================================================

    n_folds = 5
    seed = 42
    kfold = KFold(n_splits=n_folds, shuffle=True, random_state=seed)

    # Initialize OOF arrays
    n_samples = len(train_df)
    n_targets = 3

    oof_4stream = np.zeros((n_samples, n_targets))
    oof_v15b = np.zeros((n_samples, n_targets))
    all_targets = np.zeros((n_samples, n_targets))

    # Check which models are available
    models_available = {
        "4stream": all((data_path / f"dinov2_4stream_v2_fold{f}.pth").exists() for f in range(n_folds)),
        "v15b": all((data_path / f"dinov3_v15b_fold{f}.pth").exists() for f in range(n_folds)),
    }

    print(f"\nModels available:")
    for name, avail in models_available.items():
        print(f"  {name}: {'Yes' if avail else 'No'}")

    # Generate OOF for each fold
    for fold, (train_idx, val_idx) in enumerate(kfold.split(train_df)):
        print(f"\n{'='*60}")
        print(f"FOLD {fold} - Generating OOF predictions")
        print(f"{'='*60}")

        val_data = train_df.iloc[val_idx]
        val_ds = BiomassDataset(val_data, img_size=518)
        val_loader = DataLoader(val_ds, batch_size=4, shuffle=False,
                                num_workers=2, collate_fn=collate_fn)

        # Store true targets
        for i, idx in enumerate(val_idx):
            all_targets[idx] = val_data.iloc[i][["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]].values

        # === DINOv2 4-stream V2 ===
        if models_available["4stream"]:
            print(f"  Loading DINOv2 4-stream V2 fold {fold}...")
            model = DINOv24StreamV2()

            # Load weights
            weights_path = data_path / f"dinov2_4stream_v2_fold{fold}.pth"
            state_dict = torch.load(weights_path, map_location="cpu")
            model.load_state_dict(state_dict, strict=False)
            model = model.to(device).eval()

            preds = []
            with torch.no_grad():
                for batch in tqdm(val_loader, desc="4-stream"):
                    windows = [w.to(device) for w in batch["windows"]]
                    with autocast():
                        pred = model(windows, training=False)
                    preds.append(pred.cpu().numpy())

            preds = np.concatenate(preds)
            for i, idx in enumerate(val_idx):
                oof_4stream[idx] = preds[i]

            del model
            gc.collect()
            torch.cuda.empty_cache()

        # === DINOv3 V15b ===
        if models_available["v15b"]:
            print(f"  Loading DINOv3 V15b fold {fold}...")
            model = DINOv3V15b()

            weights_path = data_path / f"dinov3_v15b_fold{fold}.pth"
            state_dict = torch.load(weights_path, map_location="cpu")
            model.load_state_dict(state_dict, strict=False)
            model = model.to(device).eval()

            preds = []
            with torch.no_grad():
                for batch in tqdm(val_loader, desc="V15b"):
                    left = batch["left"].to(device)
                    right = batch["right"].to(device)
                    with autocast():
                        pred = model(left, right, training=False)
                    preds.append(pred.cpu().numpy())

            preds = np.concatenate(preds)
            for i, idx in enumerate(val_idx):
                oof_v15b[idx] = preds[i]

            del model
            gc.collect()
            torch.cuda.empty_cache()

    # =====================================================
    # EVALUATE INDIVIDUAL MODELS
    # =====================================================

    print(f"\n{'='*60}")
    print("INDIVIDUAL MODEL PERFORMANCE (OOF)")
    print(f"{'='*60}")

    target_names = ["clover", "dead", "green"]

    if models_available["4stream"]:
        r2_4stream = [r2_score(all_targets[:, i], oof_4stream[:, i]) for i in range(3)]
        print(f"DINOv2 4-stream V2:")
        for i, name in enumerate(target_names):
            print(f"  {name}: R² = {r2_4stream[i]:.4f}")
        print(f"  Mean: {np.mean(r2_4stream):.4f}")

    if models_available["v15b"]:
        r2_v15b = [r2_score(all_targets[:, i], oof_v15b[:, i]) for i in range(3)]
        print(f"DINOv3 V15b:")
        for i, name in enumerate(target_names):
            print(f"  {name}: R² = {r2_v15b[i]:.4f}")
        print(f"  Mean: {np.mean(r2_v15b):.4f}")

    # =====================================================
    # RIDGE STACKING
    # =====================================================

    print(f"\n{'='*60}")
    print("RIDGE STACKING")
    print(f"{'='*60}")

    # Stack available OOF predictions
    oof_stack = []
    model_names = []

    if models_available["4stream"]:
        oof_stack.append(oof_4stream)
        model_names.append("4stream")

    if models_available["v15b"]:
        oof_stack.append(oof_v15b)
        model_names.append("v15b")

    if len(oof_stack) < 2:
        print("WARNING: Less than 2 models available, stacking may not help much")

    # Concatenate OOF predictions
    X_stack = np.hstack(oof_stack)  # (n_samples, n_models * n_targets)
    y_stack = all_targets  # (n_samples, n_targets)

    print(f"Stacking features shape: {X_stack.shape}")
    print(f"Models stacked: {model_names}")

    # Train Ridge regression for each target
    ridge_models = []
    stacked_preds = np.zeros_like(y_stack)

    for t in range(n_targets):
        # Use nested CV to evaluate stacking
        ridge = Ridge(alpha=1.0)
        ridge.fit(X_stack, y_stack[:, t])
        ridge_models.append(ridge)

        # In-sample prediction (will overestimate, but useful for comparison)
        stacked_preds[:, t] = ridge.predict(X_stack)

    # Evaluate stacked model (in-sample, just for reference)
    r2_stacked = [r2_score(y_stack[:, i], stacked_preds[:, i]) for i in range(3)]
    print(f"\nStacked Model (in-sample):")
    for i, name in enumerate(target_names):
        print(f"  {name}: R² = {r2_stacked[i]:.4f}")
    print(f"  Mean: {np.mean(r2_stacked):.4f}")

    # Show ridge coefficients
    print(f"\nRidge coefficients:")
    for t, name in enumerate(target_names):
        print(f"  {name}:")
        coef_idx = 0
        for m_name in model_names:
            for j, t_name in enumerate(target_names):
                print(f"    {m_name}_{t_name}: {ridge_models[t].coef_[coef_idx]:.4f}")
                coef_idx += 1
        print(f"    intercept: {ridge_models[t].intercept_:.4f}")

    # =====================================================
    # SAVE STACKING WEIGHTS
    # =====================================================

    stacking_result = {
        "models": model_names,
        "n_targets": n_targets,
        "target_names": target_names,
        "ridge_alpha": 1.0,
        "ridge_coefs": [r.coef_.tolist() for r in ridge_models],
        "ridge_intercepts": [float(r.intercept_) for r in ridge_models],
        "individual_r2": {
            "4stream": r2_4stream if models_available["4stream"] else None,
            "v15b": r2_v15b if models_available["v15b"] else None,
        },
        "stacked_r2": r2_stacked,
    }

    with open(data_path / "stacking_weights.json", "w") as f:
        json.dump(stacking_result, f, indent=2)

    # Also save ridge models as pickle
    with open(data_path / "ridge_models.pkl", "wb") as f:
        pickle.dump(ridge_models, f)

    vol.commit()

    print(f"\n{'='*60}")
    print("STACKING COMPLETE")
    print(f"{'='*60}")
    print(f"Saved: stacking_weights.json, ridge_models.pkl")

    return stacking_result


@app.local_entrypoint()
def main():
    result = generate_oof_and_stack.remote()
    print(f"\nResults: {result}")
