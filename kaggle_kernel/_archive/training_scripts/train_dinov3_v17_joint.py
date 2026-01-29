"""
DINOv3 V17 - Joint Training with 3-Stream Architecture
=======================================================
Based on DINOv2 V17 which achieved 0.72 LB.

Key differences from dynamic/progressive approach:
- Train backbone (unfrozen layers) + head JOINTLY from start
- NO phased training (Head→LoRA→LayerNorm was WORSE)
- Use partial unfreezing instead of LoRA (simpler, proven to work)

Key adaptations for DINOv3:
- HuggingFace transformers model (not timm)
- 4 register tokens that MUST be excluded from pooling
- Simple head (triple innovation hurts DINOv3)
"""

import modal
import os

app = modal.App("dinov3-v17-joint")
vol = modal.Volume.from_name("biomass-data", create_if_missing=True)
DATA_DIR = "/data"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1-mesa-glx", "libglib2.0-0")
    .pip_install(
        "torch==2.5.0", "torchvision",  # Upgraded for transformers 4.56+ compatibility
        extra_options="--index-url https://download.pytorch.org/whl/cu121"
    )
    .pip_install(
        "transformers>=4.56.0",  # DINOv3 requires recent transformers
        "huggingface_hub",
        "opencv-python-headless",
        "pandas", "numpy<2", "tqdm", "scikit-learn", "albumentations",
        "safetensors", "accelerate"
    )
)


def compute_md5(filepath):
    import hashlib
    hash_md5 = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()


def save_weights_verified(state_dict, save_path, vol):
    import torch
    import shutil
    from pathlib import Path

    save_path = Path(save_path)
    temp_path = save_path.with_suffix('.pth.tmp')

    print(f"  Saving weights to {save_path}...")
    torch.save(state_dict, temp_path)
    md5_hash = compute_md5(temp_path)
    print(f"    MD5: {md5_hash}")

    try:
        loaded = torch.load(temp_path, map_location="cpu", weights_only=True)
        if len(loaded) != len(state_dict):
            raise ValueError(f"Key count mismatch")
        del loaded
        print(f"    Verification passed!")
    except Exception as e:
        print(f"    VERIFICATION FAILED: {e}")
        if temp_path.exists():
            temp_path.unlink()
        raise

    if save_path.exists():
        save_path.unlink()
    shutil.move(str(temp_path), str(save_path))

    vol.commit()
    print(f"    Volume committed")

    return md5_hash


@app.function(
    image=image,
    gpu="A100",
    timeout=14400,
    volumes={DATA_DIR: vol},
    secrets=[modal.Secret.from_name("huggingface-secret")]
)
def train_dinov3_v17_joint():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    from torch.cuda.amp import GradScaler, autocast
    from transformers import AutoModel, AutoImageProcessor
    from huggingface_hub import login
    import cv2
    import pandas as pd
    import numpy as np
    from pathlib import Path
    from tqdm import tqdm
    from sklearn.model_selection import KFold
    from sklearn.metrics import r2_score
    import albumentations as A
    import gc
    import json
    import warnings
    warnings.filterwarnings("ignore")

    # Login to HuggingFace
    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        login(token=hf_token)
        print("Logged into HuggingFace")

    CONFIG = {
        "seed": 42,
        "n_folds": 5,
        "epochs": 15,
        "batch_size": 4,
        "backbone_lr": 1e-5,  # Same as V17
        "head_lr": 1e-3,      # Same as V17
        "weight_decay": 1e-5,
        "img_size": 512,      # DINOv3's native size
        "patience": 10,
        "n_targets": 3,
        "hidden_dim": 512,
        "proj_dim": 256,
        "patch_hidden": 128,
        "dropout": 0.1,
        "token_dropout": 0.3,
        "unfreeze_layers": 4,  # Same as V17
        "sigma_penalty": 0.01,
        "saliency_temp": 0.1,
        "num_register_tokens": 4,  # DINOv3 specific
        "model_name": "facebook/dinov3-vith16plus-pretrain-lvd1689m",
    }

    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(DATA_DIR)

    print("=" * 60)
    print("DINOv3 V17 - JOINT TRAINING (like DINOv2 V17)")
    print("=" * 60)
    print("Strategy: Unfreeze last N blocks + head, train JOINTLY")
    print("Key: NO progressive/dynamic training (it HURTS!)")
    print("Key: Exclude register tokens from pooling!")
    print(f"Config: {CONFIG}")
    print(f"Device: {device}")

    # Load image processor
    print("\nLoading DINOv3 image processor...")
    image_processor = AutoImageProcessor.from_pretrained(CONFIG["model_name"])
    print("  Image processor loaded")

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

    class DINOv3ThreeStream(nn.Module):
        """
        DINOv3 3-stream with left/center/right image crops.
        Based on DINOv2 V17 architecture which achieved 0.72 LB.

        Key: Use JOINT training (not progressive/dynamic)
        Key: Exclude register tokens from pooling
        """
        def __init__(self, model_name, n_targets=3, hidden_dim=512, proj_dim=256,
                     patch_hidden=128, dropout=0.1, token_dropout=0.3,
                     unfreeze_layers=4, saliency_temp=0.1, num_register_tokens=4):
            super().__init__()

            print(f"Loading DINOv3 from {model_name}...")
            self.backbone = AutoModel.from_pretrained(model_name)
            self.embed_dim = self.backbone.config.hidden_size
            self.num_layers = self.backbone.config.num_hidden_layers
            self.num_register_tokens = num_register_tokens
            self.n_targets = n_targets
            self.token_dropout = token_dropout
            self.saliency_temp = saliency_temp

            print(f"  Embed dim: {self.embed_dim}")
            print(f"  Num layers: {self.num_layers}")
            print(f"  Register tokens: {num_register_tokens}")

            # Freeze all layers first
            for param in self.backbone.parameters():
                param.requires_grad = False

            # Debug: print model structure to find correct attribute
            print(f"  Model attributes: {[a for a in dir(self.backbone) if not a.startswith('_')][:20]}")

            # Find the layers attribute (different HuggingFace models use different names)
            if hasattr(self.backbone, 'encoder') and hasattr(self.backbone.encoder, 'layers'):
                layers = self.backbone.encoder.layers
            elif hasattr(self.backbone, 'layers'):
                layers = self.backbone.layers
            elif hasattr(self.backbone, 'blocks'):
                layers = self.backbone.blocks
            else:
                # Try to find it dynamically
                print("  Searching for layers attribute...")
                for attr_name in dir(self.backbone):
                    attr = getattr(self.backbone, attr_name)
                    if hasattr(attr, '__len__') and len(attr) == self.num_layers:
                        print(f"    Found: {attr_name} with {len(attr)} items")
                        layers = attr
                        break
                else:
                    raise AttributeError("Could not find layers in backbone model")

            # Unfreeze last N layers (JOINT training, not progressive!)
            layers_to_unfreeze = list(range(self.num_layers - unfreeze_layers, self.num_layers))
            print(f"  Unfreezing layers: {layers_to_unfreeze} (of {self.num_layers} total)")

            for layer_idx in layers_to_unfreeze:
                for param in layers[layer_idx].parameters():
                    param.requires_grad = True

            # Unfreeze final layernorm (try different names)
            for norm_name in ['layernorm', 'norm', 'final_norm', 'ln']:
                if hasattr(self.backbone, norm_name):
                    for param in getattr(self.backbone, norm_name).parameters():
                        param.requires_grad = True
                    print(f"  Unfroze {norm_name}")
                    break

            trainable = sum(p.numel() for p in self.backbone.parameters() if p.requires_grad)
            total = sum(p.numel() for p in self.backbone.parameters())
            print(f"  Trainable backbone params: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")

            # SHARED projection layer
            self.proj_layer = nn.Sequential(
                nn.LayerNorm(self.embed_dim),
                nn.Linear(self.embed_dim, proj_dim)
            )

            # SHARED density head (per-patch predictions)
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

        def _extract_features(self, x):
            """
            Extract features for one crop.
            CRITICAL: Exclude CLS and register tokens!
            Sequence: [CLS] + [REG x 4] + [PATCH x N]
            """
            outputs = self.backbone(x, output_hidden_states=True, return_dict=True)
            hidden_states = outputs.last_hidden_state  # (B, seq_len, D)

            # Extract CLS token
            cls_token = hidden_states[:, 0]  # (B, D)

            # CRITICAL: Skip register tokens!
            # Patch tokens start at index 1 + num_register_tokens
            patch_start = 1 + self.num_register_tokens
            patch_tokens = hidden_states[:, patch_start:]  # (B, N_patches, D)

            # Norm-based saliency (proven to work well)
            patch_norms = patch_tokens.norm(dim=-1)  # (B, N)
            patch_norms = patch_norms.clamp_min(1e-9)
            saliency_weights = patch_norms / patch_norms.sum(dim=-1, keepdim=True)

            # Project with SHARED layer
            patch_proj = self.proj_layer(patch_tokens)
            cls_proj = self.proj_layer(cls_token)

            # Pooling
            avg_pool = patch_proj.mean(dim=1)
            saliency_pool = torch.einsum('bn,bnd->bd', saliency_weights, patch_proj)

            # Concatenate
            pooled = torch.cat([cls_proj, avg_pool, saliency_pool], dim=1)

            return pooled, patch_proj, saliency_weights

        def forward(self, left_img, center_img, right_img, training=True):
            """
            Forward pass for left, center, and right crops.
            """
            # Extract features for all three crops
            pooled_left, patches_left, saliency_left = self._extract_features(left_img)
            pooled_center, patches_center, saliency_center = self._extract_features(center_img)
            pooled_right, patches_right, saliency_right = self._extract_features(right_img)

            # Per-patch density predictions
            density_left = self.density_head(patches_left)
            density_center = self.density_head(patches_center)
            density_right = self.density_head(patches_right)

            # Token dropout during training
            if training and self.token_dropout > 0:
                B, N, T = density_left.shape

                mask_left = (torch.rand(B, N, 1, device=density_left.device) > self.token_dropout).float()
                mask_center = (torch.rand(B, N, 1, device=density_center.device) > self.token_dropout).float()
                mask_right = (torch.rand(B, N, 1, device=density_right.device) > self.token_dropout).float()

                density_left = density_left * mask_left
                density_center = density_center * mask_center
                density_right = density_right * mask_right

                sal_left = saliency_left * mask_left.squeeze(-1)
                sal_left = sal_left / (sal_left.sum(dim=1, keepdim=True) + 1e-6)

                sal_center = saliency_center * mask_center.squeeze(-1)
                sal_center = sal_center / (sal_center.sum(dim=1, keepdim=True) + 1e-6)

                sal_right = saliency_right * mask_right.squeeze(-1)
                sal_right = sal_right / (sal_right.sum(dim=1, keepdim=True) + 1e-6)
            else:
                sal_left = saliency_left
                sal_center = saliency_center
                sal_right = saliency_right

            # Patch predictions
            patch_pred_left = torch.einsum('bn,bnt->bt', sal_left, density_left)
            patch_pred_center = torch.einsum('bn,bnt->bt', sal_center, density_center)
            patch_pred_right = torch.einsum('bn,bnt->bt', sal_right, density_right)

            # Heteroscedastic predictions
            mu_left = self.mean_head(pooled_left)
            mu_center = self.mean_head(pooled_center)
            mu_right = self.mean_head(pooled_right)

            logvar_left = torch.clamp(self.logvar_head(pooled_left), -6, 3)
            logvar_center = torch.clamp(self.logvar_head(pooled_center), -6, 3)
            logvar_right = torch.clamp(self.logvar_head(pooled_right), -6, 3)

            # Variance-weighted fusion
            w_left = torch.exp(-logvar_left)
            w_center = torch.exp(-logvar_center)
            w_right = torch.exp(-logvar_right)
            w_sum = w_left + w_center + w_right + 1e-6

            mu_fused = (w_left * mu_left + w_center * mu_center + w_right * mu_right) / w_sum
            patch_pred_fused = (w_left * patch_pred_left + w_center * patch_pred_center + w_right * patch_pred_right) / w_sum

            final_pred = (mu_fused + patch_pred_fused) / 2

            return {
                'pred': final_pred,
                'mu_fused': mu_fused,
                'patch_pred_fused': patch_pred_fused,
                'logvar_left': logvar_left,
                'logvar_center': logvar_center,
                'logvar_right': logvar_right,
            }

        def get_param_groups(self, backbone_lr, head_lr):
            backbone_params = []
            head_params = []
            for name, param in self.named_parameters():
                if param.requires_grad:
                    if 'backbone' in name:
                        backbone_params.append(param)
                    else:
                        head_params.append(param)
            return [
                {"params": backbone_params, "lr": backbone_lr},
                {"params": head_params, "lr": head_lr}
            ]

    class BiomassDataset3Stream(Dataset):
        """
        Dataset that extracts 3 aspect-ratio-preserving crops.
        """
        def __init__(self, df, data_dir, image_processor, img_size=512, is_train=True):
            self.df = df.reset_index(drop=True)
            self.data_dir = Path(data_dir)
            self.image_processor = image_processor
            self.img_size = img_size
            self.target_cols = ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]

            if is_train:
                self.aug = A.Compose([
                    A.HorizontalFlip(p=0.5),
                    A.VerticalFlip(p=0.3),
                    A.RandomBrightnessContrast(p=0.3),
                    A.HueSaturationValue(p=0.2),
                ])
            else:
                self.aug = None

        def __len__(self):
            return len(self.df)

        def _extract_crops(self, img):
            """Extract left, center, right crops from panoramic image."""
            h, w = img.shape[:2]
            crop_w = h  # 1000x1000 crops from 2000x1000

            left = img[:, 0:crop_w]
            center = img[:, w//4:w//4 + crop_w]  # 500:1500
            right = img[:, w - crop_w:w]

            # Resize to model input size
            left = cv2.resize(left, (self.img_size, self.img_size))
            center = cv2.resize(center, (self.img_size, self.img_size))
            right = cv2.resize(right, (self.img_size, self.img_size))

            return left, center, right

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            img_path = self.data_dir / row["image_path"]

            # Load image (BGR)
            img = cv2.imread(str(img_path))
            if img is None:
                raise ValueError(f"Could not load image: {img_path}")
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            # Apply augmentation to full image first
            if self.aug:
                img = self.aug(image=img)["image"]

            # Extract crops
            left, center, right = self._extract_crops(img)

            # Process with HuggingFace image processor
            left_proc = self.image_processor(images=left, return_tensors="pt")
            center_proc = self.image_processor(images=center, return_tensors="pt")
            right_proc = self.image_processor(images=right, return_tensors="pt")

            left_tensor = left_proc["pixel_values"].squeeze(0)
            center_tensor = center_proc["pixel_values"].squeeze(0)
            right_tensor = right_proc["pixel_values"].squeeze(0)

            # Targets
            targets = torch.tensor([row[c] for c in self.target_cols], dtype=torch.float32)

            return left_tensor, center_tensor, right_tensor, targets

    def heteroscedastic_loss(pred, target, logvar, sigma_penalty=0.01):
        """NLL loss with uncertainty estimation."""
        precision = torch.exp(-logvar)
        mse = (pred - target) ** 2
        loss = precision * mse + logvar
        return loss.mean() + sigma_penalty * logvar.mean()

    # Training loop
    kfold = KFold(n_splits=CONFIG["n_folds"], shuffle=True, random_state=CONFIG["seed"])
    fold_results = []
    md5_manifest = {}

    for fold, (train_idx, val_idx) in enumerate(kfold.split(train_df)):
        print(f"\n{'='*60}")
        print(f"FOLD {fold}")
        print(f"{'='*60}")

        train_fold = train_df.iloc[train_idx]
        val_fold = train_df.iloc[val_idx]

        train_ds = BiomassDataset3Stream(train_fold, data_path, image_processor,
                                          CONFIG["img_size"], is_train=True)
        val_ds = BiomassDataset3Stream(val_fold, data_path, image_processor,
                                        CONFIG["img_size"], is_train=False)

        train_loader = DataLoader(train_ds, batch_size=CONFIG["batch_size"],
                                   shuffle=True, num_workers=4, pin_memory=True)
        val_loader = DataLoader(val_ds, batch_size=CONFIG["batch_size"],
                                 shuffle=False, num_workers=4, pin_memory=True)

        # Create model
        model = DINOv3ThreeStream(
            model_name=CONFIG["model_name"],
            n_targets=CONFIG["n_targets"],
            hidden_dim=CONFIG["hidden_dim"],
            proj_dim=CONFIG["proj_dim"],
            patch_hidden=CONFIG["patch_hidden"],
            dropout=CONFIG["dropout"],
            token_dropout=CONFIG["token_dropout"],
            unfreeze_layers=CONFIG["unfreeze_layers"],
            saliency_temp=CONFIG["saliency_temp"],
            num_register_tokens=CONFIG["num_register_tokens"],
        ).to(device)

        param_groups = model.get_param_groups(CONFIG["backbone_lr"], CONFIG["head_lr"])
        optimizer = torch.optim.AdamW(param_groups, weight_decay=CONFIG["weight_decay"])
        scaler = GradScaler()

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=CONFIG["epochs"], eta_min=1e-7
        )

        best_r2 = -float('inf')
        best_model_state = None
        patience_counter = 0

        for epoch in range(CONFIG["epochs"]):
            # Training
            model.train()
            train_loss = 0

            for left, center, right, targets in tqdm(train_loader, desc="Training"):
                left = left.to(device)
                center = center.to(device)
                right = right.to(device)
                targets = targets.to(device)

                optimizer.zero_grad()

                with autocast():
                    outputs = model(left, center, right, training=True)

                    # Heteroscedastic loss for each stream
                    loss_left = heteroscedastic_loss(
                        outputs['mu_fused'], targets,
                        outputs['logvar_left'], CONFIG["sigma_penalty"]
                    )
                    loss_center = heteroscedastic_loss(
                        outputs['mu_fused'], targets,
                        outputs['logvar_center'], CONFIG["sigma_penalty"]
                    )
                    loss_right = heteroscedastic_loss(
                        outputs['mu_fused'], targets,
                        outputs['logvar_right'], CONFIG["sigma_penalty"]
                    )

                    # Final prediction loss
                    loss_final = F.mse_loss(outputs['pred'], targets)

                    loss = (loss_left + loss_center + loss_right) / 3 + loss_final

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                train_loss += loss.item()

            scheduler.step()
            train_loss /= len(train_loader)

            # Validation
            model.eval()
            all_preds = []
            all_targets = []

            with torch.no_grad():
                for left, center, right, targets in tqdm(val_loader, desc="Validating"):
                    left = left.to(device)
                    center = center.to(device)
                    right = right.to(device)

                    outputs = model(left, center, right, training=False)
                    all_preds.append(outputs['pred'].cpu())
                    all_targets.append(targets)

            all_preds = torch.cat(all_preds).numpy()
            all_targets = torch.cat(all_targets).numpy()

            # Per-target R²
            r2_scores = {}
            target_names = ["clover", "dead", "green"]
            for i, name in enumerate(target_names):
                r2_scores[name] = r2_score(all_targets[:, i], all_preds[:, i])

            mean_r2 = np.mean(list(r2_scores.values()))

            print(f"Epoch {epoch+1}/{CONFIG['epochs']}: Train Loss: {train_loss:.4f}, Val R²: {mean_r2:.4f}")
            print(f"  Details: {r2_scores}")

            if mean_r2 > best_r2:
                best_r2 = mean_r2
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
                print(f"  -> New best R²: {best_r2:.4f}")
            else:
                patience_counter += 1
                if patience_counter >= CONFIG["patience"]:
                    print(f"  Early stopping at epoch {epoch+1}")
                    break

        # Save best model
        fold_results.append(best_r2)
        save_path = data_path / f"dinov3_v17_joint_fold{fold}.pth"
        md5_hash = save_weights_verified(best_model_state, save_path, vol)
        md5_manifest[f"fold{fold}"] = {
            "file": f"dinov3_v17_joint_fold{fold}.pth",
            "md5": md5_hash,
            "r2": float(best_r2)
        }

        print(f"Fold {fold} Best R²: {best_r2:.4f}")

        # Cleanup
        del model, optimizer, scaler, train_loader, val_loader
        gc.collect()
        torch.cuda.empty_cache()

    # Save manifest
    mean_r2 = np.mean(fold_results)
    print(f"\n{'='*60}")
    print(f"FINAL RESULTS")
    print(f"{'='*60}")
    print(f"Fold R² scores: {fold_results}")
    print(f"Mean R²: {mean_r2:.4f}")
    print(f"Std R²: {np.std(fold_results):.4f}")

    manifest = {
        "model": "dinov3_v17_joint",
        "config": CONFIG,
        "fold_results": fold_results,
        "mean_r2": float(mean_r2),
        "files": md5_manifest
    }

    manifest_path = data_path / "dinov3_v17_joint_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    vol.commit()
    print(f"Manifest saved to {manifest_path}")

    return fold_results


@app.local_entrypoint()
def main():
    results = train_dinov3_v17_joint.remote()
    print(f"\nTraining complete!")
    print(f"Results: {results}")
