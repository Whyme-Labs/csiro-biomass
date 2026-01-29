"""
DINOv3 V6d: Synchronized Augmentation Fix
==========================================
V6c plateaued at R²=0.74 vs V5's 0.82.

Root cause: V6c applied INDEPENDENT random augmentations to each view,
breaking spatial consistency. V5 uses the SAME random seed for all views.

V6d fixes:
1. SYNCHRONIZED augmentations - same seed for all three views
2. Match V5's augmentation style (VerticalFlip, RandomRotate90)
3. Remove color augmentation (V5 doesn't use it)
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

app = modal.App("dinov3-v6d-sync-aug", image=image, secrets=[modal.Secret.from_name("huggingface-secret")])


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

    # CONFIG - V6d: Exactly like V5
    CONFIG = {
        "seed": 42,
        "n_folds": 5,
        "epochs": 30,
        "batch_size": 6,
        "backbone_lr": 5e-6,
        "head_lr": 1e-3,
        "weight_decay": 1e-4,
        "img_size": 576,
        "patience": 15,
        "n_targets": 3,
        "hidden_dim": 512,
        "proj_dim": 256,
        "dropout": 0.1,
        "model_name": "facebook/dinov3-vitl16-pretrain-lvd1689m",
        "num_register_tokens": 4,
        "num_query_tokens": 4,
        "num_attn_heads": 4,
        "attn_dropout": 0.1,
        "gate_temp": 1.0,
    }

    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(DATA_DIR)

    print("=" * 60)
    print("DINOv3 V6d: SYNCHRONIZED AUGMENTATION FIX")
    print("=" * 60)
    print("Fixes from V6c:")
    print("  1. SYNCHRONIZED augmentation seeds across views")
    print("  2. Matching V5's augmentation style exactly")
    print("  3. Removed independent color augmentation")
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

    class DINOv3V6dModel(nn.Module):
        """DINOv3 V6d - V5 architecture with fixed augmentation."""
        def __init__(self, model_name, n_targets=3, hidden_dim=512, proj_dim=256,
                     dropout=0.1, num_register_tokens=4, num_query_tokens=4,
                     num_attn_heads=4, attn_dropout=0.1, gate_temp=1.0):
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
            self.gate_temp = gate_temp

            print(f"DINOv3 embed_dim: {self.embed_dim}")

            # Projection
            self.proj = nn.Sequential(
                nn.LayerNorm(self.embed_dim),
                nn.Linear(self.embed_dim, proj_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )

            # LEARNED PATCH GATING
            self.patch_gate = nn.Sequential(
                nn.Linear(proj_dim, proj_dim // 4),
                nn.GELU(),
                nn.Linear(proj_dim // 4, 1),
            )

            # Cross-attention probe
            self.query_tokens = nn.Parameter(torch.randn(1, num_query_tokens, proj_dim) * 0.02)
            self.cross_attn = nn.MultiheadAttention(
                embed_dim=proj_dim,
                num_heads=num_attn_heads,
                dropout=attn_dropout,
                batch_first=True
            )
            self.cross_attn_norm = nn.LayerNorm(proj_dim)

            # Pooled: CLS + reg_mean + patch_attn + query_mean = 4 * proj_dim
            pooled_dim = proj_dim * 4

            # Regression heads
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

            trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
            total = sum(p.numel() for p in self.parameters())
            print(f"Trainable params: {trainable:,} / {total:,}")

        def get_param_groups(self, backbone_lr, head_lr):
            backbone_params = list(self.backbone.parameters())
            head_params = [p for n, p in self.named_parameters() if not n.startswith("backbone")]
            return [
                {"params": backbone_params, "lr": backbone_lr},
                {"params": head_params, "lr": head_lr}
            ]

        def _extract_features(self, pixel_values):
            outputs = self.backbone(pixel_values=pixel_values, output_hidden_states=True)
            hidden = outputs.last_hidden_state

            B = hidden.shape[0]
            R = self.num_register_tokens

            cls_token = hidden[:, 0]
            reg_tokens = hidden[:, 1:1+R]
            patch_tokens = hidden[:, 1+R:]

            cls_proj = self.proj(cls_token)
            reg_proj = self.proj(reg_tokens)
            patch_proj = self.proj(patch_tokens)

            reg_mean = reg_proj.mean(dim=1)

            gate_logits = self.patch_gate(patch_proj)
            gate_weights = F.softmax(gate_logits / self.gate_temp, dim=1)
            patch_attn = (gate_weights * patch_proj).sum(dim=1)

            kv_tokens = torch.cat([reg_proj, patch_proj], dim=1)
            queries = self.query_tokens.expand(B, -1, -1)
            attn_out, _ = self.cross_attn(queries, kv_tokens, kv_tokens)
            attn_out = self.cross_attn_norm(queries + attn_out)
            query_mean = attn_out.mean(dim=1)

            pooled = torch.cat([cls_proj, reg_mean, patch_attn, query_mean], dim=1)
            return pooled

        def forward(self, left_img, center_img, right_img):
            pooled_left = self._extract_features(left_img)
            pooled_center = self._extract_features(center_img)
            pooled_right = self._extract_features(right_img)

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

            return {
                'pred': mu_fused,
                'mu_left': mu_left,
                'mu_center': mu_center,
                'mu_right': mu_right,
                'logvar_left': logvar_left,
                'logvar_center': logvar_center,
                'logvar_right': logvar_right,
            }

    class BiomassDataset3Stream(torch.utils.data.Dataset):
        """
        Dataset with SYNCHRONIZED augmentation - matching V5 EXACTLY.

        Key difference from V6c:
        - V6c: Applied independent random transforms to each view
        - V6d: Uses SAME random seed for all views, matching V5
        """
        def __init__(self, df, data_dir, img_size=576, is_train=True):
            self.df = df.reset_index(drop=True)
            self.data_dir = Path(data_dir)
            self.img_size = img_size
            self.is_train = is_train

            self.mean = np.array([0.485, 0.456, 0.406])
            self.std = np.array([0.229, 0.224, 0.225])

            # V5's augmentations - spatial transforms only, NO color augmentation
            self.spatial_transforms = A.Compose([
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
            ]) if is_train else None

            self.do_hflip = is_train

        def __len__(self):
            return len(self.df)

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            img_path = self.data_dir / row["image_path"]
            img = cv2.imread(str(img_path))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            H, W = img.shape[:2]

            # Extract 3 H×H crops
            if W >= 2 * H:
                crop_size = H
                left_crop = img[:, :crop_size, :]
                center_start = (W - crop_size) // 2
                center_crop = img[:, center_start:center_start + crop_size, :]
                right_crop = img[:, W - crop_size:, :]
            else:
                left_crop = img.copy()
                center_crop = img.copy()
                right_crop = img.copy()

            # Horizontal flip with left-right swap (V5 style)
            if self.do_hflip and np.random.random() < 0.5:
                left_crop, center_crop, right_crop = (
                    right_crop[:, ::-1, :].copy(),
                    center_crop[:, ::-1, :].copy(),
                    left_crop[:, ::-1, :].copy()
                )

            # CRITICAL FIX: Apply SAME random augmentation to all views
            # This is what V5 does but V6c missed!
            if self.spatial_transforms:
                seed = np.random.randint(0, 2**32)
                np.random.seed(seed)
                left_crop = self.spatial_transforms(image=left_crop)["image"]
                np.random.seed(seed)  # SAME SEED!
                center_crop = self.spatial_transforms(image=center_crop)["image"]
                np.random.seed(seed)  # SAME SEED!
                right_crop = self.spatial_transforms(image=right_crop)["image"]

            def process_crop(crop):
                crop = cv2.resize(crop, (self.img_size, self.img_size))
                crop = crop.astype(np.float32) / 255.0
                crop = (crop - self.mean) / self.std
                crop = crop.transpose(2, 0, 1)
                return torch.from_numpy(crop).float()

            left_tensor = process_crop(left_crop)
            center_tensor = process_crop(center_crop)
            right_tensor = process_crop(right_crop)

            targets = torch.tensor([
                row["Dry_Clover_g"],
                row["Dry_Dead_g"],
                row["Dry_Green_g"]
            ]).float()

            return left_tensor, center_tensor, right_tensor, targets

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
                raise ValueError(f"Key count mismatch")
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

        return md5_before

    def heteroscedastic_loss(outputs, targets):
        total_loss = 0
        for key in ['left', 'center', 'right']:
            mu = outputs[f'mu_{key}']
            logvar = outputs[f'logvar_{key}']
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

    # Main loop - ONLY TRAIN FOLD 0 FOR QUICK VALIDATION
    print("\nTraining FOLD 0 ONLY for quick validation...")
    kfold = KFold(n_splits=CONFIG["n_folds"], shuffle=True, random_state=CONFIG["seed"])

    fold_results = []
    md5_manifest = {}

    for fold, (train_idx, val_idx) in enumerate(kfold.split(train_df)):
        if fold > 0:
            print(f"\nSkipping fold {fold} (quick validation mode)")
            continue

        weights_path = Path(DATA_DIR) / f"dinov3_v6d_fold{fold}.pth"

        if weights_path.exists():
            print(f"\nFold {fold} weights exist, skipping...")
            continue

        print(f"\n{'='*60}")
        print(f"FOLD {fold + 1}/{CONFIG['n_folds']}")
        print(f"{'='*60}")

        train_data = train_df.iloc[train_idx]
        val_data = train_df.iloc[val_idx]
        print(f"Train: {len(train_data)}, Val: {len(val_data)}")

        # V6d: Use V5-style dataset with synchronized augmentation
        train_dataset = BiomassDataset3Stream(
            train_data, DATA_DIR, CONFIG["img_size"], is_train=True
        )
        val_dataset = BiomassDataset3Stream(
            val_data, DATA_DIR, CONFIG["img_size"], is_train=False
        )

        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=CONFIG["batch_size"],
            shuffle=True, num_workers=4, pin_memory=True
        )
        val_loader = torch.utils.data.DataLoader(
            val_dataset, batch_size=CONFIG["batch_size"],
            shuffle=False, num_workers=4, pin_memory=True
        )

        model = DINOv3V6dModel(
            model_name=CONFIG["model_name"],
            n_targets=CONFIG["n_targets"],
            hidden_dim=CONFIG["hidden_dim"],
            proj_dim=CONFIG["proj_dim"],
            dropout=CONFIG["dropout"],
            num_register_tokens=CONFIG["num_register_tokens"],
            num_query_tokens=CONFIG["num_query_tokens"],
            num_attn_heads=CONFIG["num_attn_heads"],
            attn_dropout=CONFIG["attn_dropout"],
            gate_temp=CONFIG["gate_temp"],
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

        # Compare to V5
        print("\n" + "=" * 60)
        print("COMPARISON TO V5:")
        print(f"  V5 Fold 0: R² ~ 0.82")
        print(f"  V6c Fold 0: R² = 0.7369 (broken augmentation)")
        print(f"  V6d Fold 0: R² = {best_r2:.4f}")
        if best_r2 >= 0.80:
            print("  ✓ SUCCESS - V6d matches V5!")
        elif best_r2 >= 0.77:
            print("  ~ CLOSE - Minor gap, may be acceptable")
        else:
            print(f"  ✗ NEED INVESTIGATION - Gap too large")
        print("=" * 60)

        md5_hash = save_weights_verified(best_model_state, weights_path, vol)
        md5_manifest[f"fold{fold}"] = {"md5": md5_hash, "r2": float(best_r2)}

        fold_results.append({
            "fold": fold,
            "best_mse": float(best_mse),
            "best_r2": float(best_r2)
        })

    # Save manifest
    manifest = {
        "model": "DINOv3 V6d Sync Aug",
        "fix": "Synchronized augmentation across views (matching V5)",
        "config": {k: v for k, v in CONFIG.items() if k != "model_name"},
        "fold_results": fold_results,
        "files": md5_manifest
    }
    manifest_path = Path(DATA_DIR) / "dinov3_v6d_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    vol.commit()

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)

    return manifest


@app.local_entrypoint()
def main():
    result = train.remote()
    print(result)
