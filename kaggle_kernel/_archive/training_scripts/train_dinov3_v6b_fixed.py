"""
DINOv3 V6b: Fixed Query Architecture
=====================================
Fixes the issues identified in V6 Causal Flow:

1. REMOVED causal masking - biomass has no sequential structure
2. PRESERVED view identity - separate query processing per view
3. KEPT multi-view voting - uncertainty-weighted fusion like V5
4. REDUCED complexity - 8 queries, 1 layer (was 32 queries, 2 layers)
5. REMOVED diversity loss - might have been harmful

Key insight: The DeepEncoder V2 causal flow works for OCR because text
has sequential structure. Biomass prediction has NO such ordering.

Architecture:
- Backbone: DINOv3 ViT-L (fine-tuned)
- Per-view: Query cross-attention (8 queries attend to view tokens)
- Bidirectional self-attention between queries (NOT causal)
- View-specific predictions with uncertainty
- Uncertainty-weighted fusion (proven to work in V5)
"""

import modal

HOURS = 6
GPU_TYPE = "a100-80gb"

vol = modal.Volume.from_name("biomass-data", create_if_missing=True)
DATA_DIR = "/data"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.0.0",
        "torchvision",
        "transformers>=4.40.0",
        "pandas",
        "numpy",
        "scikit-learn",
        "opencv-python-headless",
        "tqdm",
        "albumentations",
        "safetensors",
        "huggingface_hub",
        "accelerate",
    )
)

app = modal.App("dinov3-v6b-fixed", image=image, secrets=[modal.Secret.from_name("huggingface-secret")])


@app.function(
    gpu=GPU_TYPE,
    volumes={DATA_DIR: vol},
    timeout=HOURS * 3600,
)
def train():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import numpy as np
    import pandas as pd
    import cv2
    from pathlib import Path
    from tqdm import tqdm
    from sklearn.model_selection import KFold
    from sklearn.metrics import r2_score
    from transformers import AutoModel
    import albumentations as A
    import gc
    import json
    import warnings
    import os
    import hashlib
    import shutil
    warnings.filterwarnings("ignore")

    from huggingface_hub import login
    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        login(token=hf_token)
        print("Logged in to HuggingFace")

    # CONFIG - V6b: Fixed Query Architecture
    CONFIG = {
        "seed": 42,
        "n_folds": 5,
        "epochs": 30,
        "batch_size": 6,  # Same as V5
        # Learning rates like V5
        "backbone_lr": 5e-6,
        "head_lr": 1e-3,
        "weight_decay": 1e-4,
        "img_size": 576,
        "patience": 15,
        "n_targets": 3,
        # Head dimensions
        "hidden_dim": 512,
        "proj_dim": 256,
        "dropout": 0.1,
        # DINOv3 specific
        "model_name": "facebook/dinov3-vitl16-pretrain-lvd1689m",
        "num_register_tokens": 4,
        # V6b FIXED: Simpler query architecture
        "num_queries": 8,  # Reduced from 32
        "num_query_layers": 1,  # Reduced from 2
        "num_query_heads": 4,
        "query_dropout": 0.1,
        # NO diversity loss
    }

    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(DATA_DIR)

    print("=" * 60)
    print("DINOv3 V6b: FIXED QUERY ARCHITECTURE")
    print("=" * 60)
    print("Fixes from V6 analysis:")
    print("  1. REMOVED causal masking (biomass has no order)")
    print("  2. PRESERVED view identity (separate query processing)")
    print("  3. KEPT multi-view voting (uncertainty fusion)")
    print("  4. REDUCED complexity (8 queries, 1 layer)")
    print("  5. REMOVED diversity loss")
    print(f"  Queries: {CONFIG['num_queries']}, Layers: {CONFIG['num_query_layers']}")
    print(f"Device: {device}")

    # Load Data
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

    class BidirectionalQueryHead(nn.Module):
        """
        Fixed Query Head with BIDIRECTIONAL attention.

        Unlike V6's causal flow, this uses full self-attention
        because biomass prediction has no sequential structure.
        """
        def __init__(self, proj_dim=256, num_queries=8, num_heads=4, dropout=0.1):
            super().__init__()
            self.num_queries = num_queries
            self.proj_dim = proj_dim

            # Learnable queries
            self.queries = nn.Parameter(torch.randn(1, num_queries, proj_dim) * 0.02)

            # Cross-attention: queries attend to visual tokens
            self.cross_attn = nn.MultiheadAttention(
                proj_dim, num_heads, dropout=dropout, batch_first=True
            )
            self.cross_norm = nn.LayerNorm(proj_dim)

            # BIDIRECTIONAL self-attention (NOT causal!)
            self.self_attn = nn.MultiheadAttention(
                proj_dim, num_heads, dropout=dropout, batch_first=True
            )
            self.self_norm = nn.LayerNorm(proj_dim)

            # FFN
            self.ffn = nn.Sequential(
                nn.Linear(proj_dim, proj_dim * 4),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(proj_dim * 4, proj_dim),
                nn.Dropout(dropout)
            )
            self.ffn_norm = nn.LayerNorm(proj_dim)

        def forward(self, tokens):
            """
            Args:
                tokens: (B, N, proj_dim) - visual tokens from one view

            Returns:
                queries: (B, K, proj_dim) - processed query embeddings
            """
            B = tokens.shape[0]
            queries = self.queries.expand(B, -1, -1)

            # Cross-attention: queries attend to visual tokens
            cross_out, _ = self.cross_attn(queries, tokens, tokens)
            queries = self.cross_norm(queries + cross_out)

            # BIDIRECTIONAL self-attention (all queries see all queries)
            # NO causal mask!
            self_out, _ = self.self_attn(queries, queries, queries)
            queries = self.self_norm(queries + self_out)

            # FFN
            ffn_out = self.ffn(queries)
            queries = self.ffn_norm(queries + ffn_out)

            return queries

    class DINOv3V6bFixedModel(nn.Module):
        """
        DINOv3 V6b with Fixed Query Architecture.

        Key fixes from V6:
        1. Process each view SEPARATELY (preserve view identity)
        2. Bidirectional self-attention (no causal mask)
        3. Uncertainty-weighted fusion (like V5)
        """
        def __init__(self, model_name, n_targets=3, hidden_dim=512, proj_dim=256,
                     dropout=0.1, num_register_tokens=4, num_queries=8,
                     num_query_heads=4, query_dropout=0.1):
            super().__init__()

            print(f"Loading DINOv3 from {model_name}...")
            self.backbone = AutoModel.from_pretrained(
                model_name,
                torch_dtype=torch.float32,
                output_hidden_states=True,
            )
            self.embed_dim = self.backbone.config.hidden_size
            self.n_targets = n_targets
            self.num_register_tokens = num_register_tokens

            print(f"DINOv3 embed_dim: {self.embed_dim}")
            print(f"Register tokens: {num_register_tokens}")
            print(f"Queries per view: {num_queries}")

            # Fine-tuning enabled (like V5)
            print("Backbone TRAINABLE (fine-tuning enabled)")

            # Token projection
            self.proj = nn.Sequential(
                nn.LayerNorm(self.embed_dim),
                nn.Linear(self.embed_dim, proj_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )

            # Query head (shared across views for efficiency)
            self.query_head = BidirectionalQueryHead(
                proj_dim=proj_dim,
                num_queries=num_queries,
                num_heads=num_query_heads,
                dropout=query_dropout
            )
            print(f"Bidirectional query head: {num_queries} queries")

            # Pooled features: CLS + register_mean + query_mean
            pooled_dim = proj_dim * 3

            # Mean head (per view)
            self.mean_head = nn.Sequential(
                nn.Linear(pooled_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_targets)
            )

            # Log-variance head for uncertainty (per view)
            self.logvar_head = nn.Sequential(
                nn.Linear(pooled_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_targets)
            )

            trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
            total = sum(p.numel() for p in self.parameters())
            print(f"Trainable params: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")

        def get_param_groups(self, backbone_lr, head_lr):
            """Return parameter groups with different learning rates."""
            backbone_params = list(self.backbone.parameters())
            head_params = [p for n, p in self.named_parameters() if not n.startswith("backbone")]
            return [
                {"params": backbone_params, "lr": backbone_lr},
                {"params": head_params, "lr": head_lr}
            ]

        def _extract_features(self, pixel_values):
            """
            Extract features from a single view.
            Combines CLS, register tokens, and query attention.
            """
            outputs = self.backbone(pixel_values=pixel_values, output_hidden_states=True)
            hidden = outputs.last_hidden_state  # (B, 1+R+N, D)

            B = hidden.shape[0]
            R = self.num_register_tokens

            # Split tokens
            cls_token = hidden[:, 0]                    # (B, D)
            reg_tokens = hidden[:, 1:1+R]               # (B, R, D)
            patch_tokens = hidden[:, 1+R:]              # (B, N, D)

            # Project tokens
            cls_proj = self.proj(cls_token)             # (B, proj_dim)
            reg_proj = self.proj(reg_tokens)            # (B, R, proj_dim)
            patch_proj = self.proj(patch_tokens)        # (B, N, proj_dim)

            # Register mean
            reg_mean = reg_proj.mean(dim=1)             # (B, proj_dim)

            # Query attention over patches and registers
            kv_tokens = torch.cat([reg_proj, patch_proj], dim=1)  # (B, R+N, proj_dim)
            query_out = self.query_head(kv_tokens)      # (B, K, proj_dim)
            query_mean = query_out.mean(dim=1)          # (B, proj_dim)

            # Combine features
            pooled = torch.cat([cls_proj, reg_mean, query_mean], dim=1)  # (B, 3*proj_dim)

            return pooled

        def forward(self, left_img, center_img, right_img):
            """
            Forward pass with VIEW-SPECIFIC processing and uncertainty fusion.

            Key difference from V6: Each view is processed SEPARATELY,
            preserving view identity and enabling multi-view voting.
            """
            # Extract features from each view SEPARATELY
            pooled_left = self._extract_features(left_img)
            pooled_center = self._extract_features(center_img)
            pooled_right = self._extract_features(right_img)

            # Predictions with uncertainty for each view
            mu_left = self.mean_head(pooled_left)
            mu_center = self.mean_head(pooled_center)
            mu_right = self.mean_head(pooled_right)

            logvar_left = torch.clamp(self.logvar_head(pooled_left), -6, 3)
            logvar_center = torch.clamp(self.logvar_head(pooled_center), -6, 3)
            logvar_right = torch.clamp(self.logvar_head(pooled_right), -6, 3)

            # Uncertainty-weighted fusion (proven in V5!)
            w_left = torch.exp(-logvar_left)
            w_center = torch.exp(-logvar_center)
            w_right = torch.exp(-logvar_right)
            w_sum = w_left + w_center + w_right + 1e-6

            mu_fused = (w_left * mu_left + w_center * mu_center + w_right * mu_right) / w_sum

            return {
                'pred': mu_fused,
                'mu_left': mu_left,
                'mu_center': mu_center,
                'mu_right': mu_right,
                'logvar_left': logvar_left,
                'logvar_center': logvar_center,
                'logvar_right': logvar_right,
            }

    # Dataset (same as V5)
    def get_transforms(img_size, training=True):
        if training:
            return A.Compose([
                A.HorizontalFlip(p=0.5),
                A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
                A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.15, rotate_limit=15,
                                   border_mode=cv2.BORDER_REFLECT_101, p=0.5),
            ])
        return None

    class BiomassDataset(torch.utils.data.Dataset):
        def __init__(self, df, data_path, img_size=576, augment=False, transform=None):
            self.df = df.reset_index(drop=True)
            self.data_path = Path(data_path)
            self.img_size = img_size
            self.augment = augment
            self.transform = transform
            self.mean = np.array([0.485, 0.456, 0.406])
            self.std = np.array([0.229, 0.224, 0.225])

        def __len__(self):
            return len(self.df)

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            img_path = self.data_path / row["image_path"]
            img = cv2.imread(str(img_path))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            H, W = img.shape[:2]

            # H × H square crops (same as V5)
            if W >= 2 * H:
                crop_size = H
                left = img[:, :crop_size, :]
                center_start = (W - crop_size) // 2
                center = img[:, center_start:center_start + crop_size, :]
                right = img[:, W - crop_size:, :]
            else:
                left = img.copy()
                center = img.copy()
                right = img.copy()

            # Augmentation
            if self.augment and np.random.random() > 0.5:
                left, center, right = (
                    right[:, ::-1, :].copy(),
                    center[:, ::-1, :].copy(),
                    left[:, ::-1, :].copy()
                )

            if self.transform is not None:
                left = self.transform(image=left)["image"]
                center = self.transform(image=center)["image"]
                right = self.transform(image=right)["image"]

            def to_tensor(view):
                view = cv2.resize(view, (self.img_size, self.img_size))
                view = view.astype(np.float32) / 255.0
                view = (view - self.mean) / self.std
                view = view.transpose(2, 0, 1)
                return torch.from_numpy(view).float()

            targets = torch.tensor([
                row["Dry_Clover_g"],
                row["Dry_Dead_g"],
                row["Dry_Green_g"]
            ]).float()

            return to_tensor(left), to_tensor(center), to_tensor(right), targets

    # Training functions
    def compute_md5(filepath):
        hash_md5 = hashlib.md5()
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()

    def save_weights_verified(state_dict, save_path, vol):
        save_path = Path(save_path)
        temp_path = save_path.with_suffix('.pth.tmp')

        print(f"  Saving weights to {save_path}...")
        torch.save(state_dict, temp_path)
        md5_before = compute_md5(temp_path)
        print(f"    MD5: {md5_before}")

        try:
            loaded = torch.load(temp_path, map_location="cpu", weights_only=False)
            if len(loaded) != len(state_dict):
                raise ValueError(f"Key count mismatch: {len(loaded)} vs {len(state_dict)}")
            del loaded
            print(f"    Verification passed!")
        except Exception as e:
            print(f"    VERIFICATION FAILED: {e}")
            temp_path.unlink()
            raise

        if save_path.exists():
            save_path.unlink()
        shutil.move(str(temp_path), str(save_path))

        vol.commit()
        print(f"    Volume committed")

        md5_after = compute_md5(save_path)
        if md5_after != md5_before:
            raise ValueError(f"MD5 changed after commit! {md5_before} -> {md5_after}")

        return md5_before

    def heteroscedastic_loss(outputs, targets):
        """
        Negative log-likelihood loss with learned uncertainty.
        Same as V5 for fair comparison.
        """
        total_loss = 0
        for key in ['left', 'center', 'right']:
            mu = outputs[f'mu_{key}']
            logvar = outputs[f'logvar_{key}']

            # NLL: 0.5 * (logvar + (y - mu)^2 / exp(logvar))
            precision = torch.exp(-logvar)
            loss = 0.5 * (logvar + precision * (targets - mu) ** 2)
            total_loss = total_loss + loss.mean()

        return total_loss / 3

    def train_epoch(model, loader, optimizer, scheduler, device):
        model.train()
        total_loss = 0
        pbar = tqdm(loader, desc="Training")

        for left, center, right, targets in pbar:
            left = left.to(device)
            center = center.to(device)
            right = right.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            outputs = model(left, center, right)
            loss = heteroscedastic_loss(outputs, targets)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        return total_loss / len(loader)

    @torch.no_grad()
    def validate(model, loader, device):
        model.eval()
        all_preds = []
        all_targets = []

        for left, center, right, targets in tqdm(loader, desc="Validation"):
            left = left.to(device)
            center = center.to(device)
            right = right.to(device)

            outputs = model(left, center, right)
            all_preds.append(outputs['pred'].cpu())
            all_targets.append(targets)

        preds = torch.cat(all_preds, dim=0).numpy()
        targets = torch.cat(all_targets, dim=0).numpy()

        r2_clover = r2_score(targets[:, 0], preds[:, 0])
        r2_dead = r2_score(targets[:, 1], preds[:, 1])
        r2_green = r2_score(targets[:, 2], preds[:, 2])
        mse = ((preds - targets) ** 2).mean()

        return mse, r2_clover, r2_dead, r2_green

    # Main training loop
    print("\nStarting 5-fold cross-validation...")
    kfold = KFold(n_splits=CONFIG["n_folds"], shuffle=True, random_state=CONFIG["seed"])

    fold_results = []
    md5_manifest = {}

    for fold, (train_idx, val_idx) in enumerate(kfold.split(train_df)):
        weights_path = Path(DATA_DIR) / f"dinov3_v6b_fixed_fold{fold}.pth"

        if weights_path.exists():
            print(f"\n{'='*60}")
            print(f"Fold {fold} weights already exist, skipping...")
            continue

        print(f"\n{'='*60}")
        print(f"FOLD {fold + 1}/{CONFIG['n_folds']}")
        print(f"{'='*60}")

        train_data = train_df.iloc[train_idx]
        val_data = train_df.iloc[val_idx]
        print(f"Train: {len(train_data)}, Val: {len(val_data)}")

        train_transform = get_transforms(CONFIG["img_size"], training=True)
        train_dataset = BiomassDataset(
            train_data, DATA_DIR, CONFIG["img_size"],
            augment=True, transform=train_transform
        )
        val_dataset = BiomassDataset(
            val_data, DATA_DIR, CONFIG["img_size"],
            augment=False, transform=None
        )

        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=CONFIG["batch_size"],
            shuffle=True, num_workers=4, pin_memory=True
        )
        val_loader = torch.utils.data.DataLoader(
            val_dataset, batch_size=CONFIG["batch_size"],
            shuffle=False, num_workers=4, pin_memory=True
        )

        model = DINOv3V6bFixedModel(
            model_name=CONFIG["model_name"],
            n_targets=CONFIG["n_targets"],
            hidden_dim=CONFIG["hidden_dim"],
            proj_dim=CONFIG["proj_dim"],
            dropout=CONFIG["dropout"],
            num_register_tokens=CONFIG["num_register_tokens"],
            num_queries=CONFIG["num_queries"],
            num_query_heads=CONFIG["num_query_heads"],
            query_dropout=CONFIG["query_dropout"],
        ).to(device)

        param_groups = model.get_param_groups(CONFIG["backbone_lr"], CONFIG["head_lr"])
        optimizer = torch.optim.AdamW(param_groups, weight_decay=CONFIG["weight_decay"])

        total_steps = len(train_loader) * CONFIG["epochs"]
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total_steps, eta_min=1e-7
        )

        best_r2 = -float("inf")
        best_mse = float("inf")
        best_model_state = None
        patience_counter = 0

        for epoch in range(CONFIG["epochs"]):
            print(f"\nEpoch {epoch + 1}/{CONFIG['epochs']}")

            train_loss = train_epoch(model, train_loader, optimizer, scheduler, device)
            val_mse, r2_clover, r2_dead, r2_green = validate(model, val_loader, device)

            mean_r2 = (r2_clover + r2_dead + r2_green) / 3

            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Val MSE: {val_mse:.4f}")
            print(f"  R² - Clover: {r2_clover:.4f}, Dead: {r2_dead:.4f}, Green: {r2_green:.4f}")
            print(f"  Mean R²: {mean_r2:.4f}")

            if mean_r2 > best_r2:
                best_r2 = mean_r2
                best_mse = val_mse
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
                print(f"  ★ New best! R² = {best_r2:.4f}")
            else:
                patience_counter += 1

            if patience_counter >= CONFIG["patience"]:
                print(f"Early stopping at epoch {epoch + 1}")
                break

        print(f"\nFold {fold} complete. Best R²: {best_r2:.4f}")
        md5_hash = save_weights_verified(best_model_state, weights_path, vol)
        md5_manifest[f"fold{fold}"] = {"md5": md5_hash, "r2": float(best_r2)}

        fold_results.append({
            "fold": fold,
            "best_mse": float(best_mse),
            "best_r2": float(best_r2)
        })

        del model, optimizer, scheduler, train_loader, val_loader
        gc.collect()
        torch.cuda.empty_cache()

    # Save manifest
    manifest = {
        "model": "DINOv3 V6b Fixed Query",
        "config": {k: v for k, v in CONFIG.items() if k != "model_name"},
        "fold_results": fold_results,
        "files": md5_manifest
    }
    manifest_path = Path(DATA_DIR) / "dinov3_v6b_fixed_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    vol.commit()

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    if fold_results:
        mean_r2 = np.mean([r["best_r2"] for r in fold_results])
        print(f"Mean CV R²: {mean_r2:.4f}")
        for r in fold_results:
            print(f"  Fold {r['fold']}: R² = {r['best_r2']:.4f}")
    print(f"\nWeights saved to: {DATA_DIR}/dinov3_v6b_fixed_fold*.pth")

    return manifest


@app.local_entrypoint()
def main():
    result = train.remote()
    print(result)
