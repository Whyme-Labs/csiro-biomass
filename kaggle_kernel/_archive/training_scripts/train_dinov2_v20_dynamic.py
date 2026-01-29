"""
DINOv2 V20 - 3-Stream with DYNAMIC Progressive Finetuning
==========================================================
Building on V17's 3-stream architecture with progressive finetuning:

Phase 1: Head-only (frozen backbone) - 5 epochs warmup
Phase 2: LoRA on last 2 blocks (when Phase 1 plateaus) - K=2, r=16
Phase 3: Unfreeze LayerNorm only (when Phase 2 plateaus)

Key insight: DINOv2 is tolerant of various pooling strategies but benefits
from gradual unfreezing to prevent catastrophic forgetting.
"""

import modal
import os

app = modal.App("dinov2-v20-dynamic")
vol = modal.Volume.from_name("biomass-data", create_if_missing=True)
DATA_DIR = "/data"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1-mesa-glx", "libglib2.0-0")
    .pip_install(
        "torch==2.4.0", "torchvision",
        extra_options="--index-url https://download.pytorch.org/whl/cu121"
    )
    .pip_install(
        "timm>=0.9.0", "opencv-python-headless",
        "pandas", "numpy<2", "tqdm", "scikit-learn", "albumentations",
        "peft>=0.7.0"  # For LoRA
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
    timeout=18000,  # 5 hours (longer for progressive training)
    volumes={DATA_DIR: vol}
)
def train_dinov2_v20_dynamic():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    from torch.cuda.amp import GradScaler, autocast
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
    import timm
    from peft import LoraConfig, get_peft_model
    import warnings
    warnings.filterwarnings("ignore")

    CONFIG = {
        "seed": 42,
        "n_folds": 5,
        "total_epochs": 25,  # More epochs for progressive training
        "batch_size": 4,
        # Phase-specific learning rates
        "head_lr": 1e-3,
        "lora_lr": 5e-5,
        "layernorm_lr": 1e-5,
        "weight_decay": 1e-5,
        "img_size": 518,
        # Phase switching
        "phase_patience": 4,  # Switch phase after N epochs without improvement
        "early_stop_patience": 8,  # Global early stopping
        # Model
        "n_targets": 3,
        "hidden_dim": 512,
        "proj_dim": 256,
        "patch_hidden": 128,
        "dropout": 0.1,
        "token_dropout": 0.3,
        "sigma_penalty": 0.01,
        "model_name": "vit_large_patch14_dinov2.lvd142m",
        # LoRA config (for Phase 2)
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_target_modules": ["qkv", "proj"],  # DINOv2/timm uses combined qkv
        "lora_layers": 2,  # Last 2 blocks
    }

    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(DATA_DIR)

    print("=" * 60)
    print("DINOv2 V20 - DYNAMIC PROGRESSIVE FINETUNING")
    print("=" * 60)
    print("Strategy: Head-only → LoRA (K=2) → Unfreeze LayerNorm")
    print("Phase 1: Frozen backbone, train head only")
    print("Phase 2: Add LoRA to last 2 blocks (when Phase 1 plateaus)")
    print("Phase 3: Unfreeze LayerNorm only (when Phase 2 plateaus)")
    print(f"Config: {CONFIG}")
    print(f"Device: {device}")

    # Load Data
    raw_df = pd.read_csv(data_path / "train.csv")
    img_data = []
    for img_path in raw_df["image_path"].unique():
        img_rows = raw_df[raw_df["image_path"] == img_path]
        first_row = img_rows.iloc[0]
        targets = {}
        for _, row in img_rows.iterrows():
            targets[row["target_name"]] = row["target"]
        img_data.append({
            "image_path": img_path,
            "state": first_row["State"],
            "species": first_row["Species"],
            "Dry_Total": targets.get("Dry_Total_g", 0),
            "GDM": targets.get("GDM_g", 0),
            "Height": targets.get("Height_cm", 0),
        })
    train_df = pd.DataFrame(img_data)
    print(f"Total training images: {len(train_df)}")

    # Dataset class (3-stream)
    class BiomassDataset3Stream(Dataset):
        def __init__(self, df, data_path, img_size=518, augment=False):
            self.df = df.reset_index(drop=True)
            self.data_path = data_path
            self.img_size = img_size
            self.augment = augment

            if augment:
                self.transform = A.Compose([
                    A.HorizontalFlip(p=0.5),
                    A.VerticalFlip(p=0.5),
                    A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=15, p=0.3),
                ])
            else:
                self.transform = None

        def __len__(self):
            return len(self.df)

        def _process_crop(self, crop):
            """Process a single crop: compute veg indices, normalize"""
            crop = cv2.resize(crop, (self.img_size, self.img_size))
            crop = crop.astype(np.float32) / 255.0

            R, G, B = crop[:, :, 2], crop[:, :, 1], crop[:, :, 0]
            eps = 1e-8
            exg = np.clip((2 * G - R - B + 1) / 2, 0, 1)
            vari = np.clip(((G - R) / (G + R - B + eps) + 1) / 2, 0, 1)
            gli = np.clip(((2 * G - R - B) / (2 * G + R + B + eps) + 1) / 2, 0, 1)

            x = np.stack([R, G, B, exg, vari, gli], axis=0)

            # Normalize
            mean = np.array([0.485, 0.456, 0.406, 0.5, 0.5, 0.5]).reshape(6, 1, 1)
            std = np.array([0.229, 0.224, 0.225, 0.25, 0.25, 0.25]).reshape(6, 1, 1)
            x = (x - mean) / std

            return torch.tensor(x, dtype=torch.float32)

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            img_path = self.data_path / row["image_path"]
            img = cv2.imread(str(img_path))

            if img is None:
                img = np.zeros((1000, 2000, 3), dtype=np.uint8)

            h, w = img.shape[:2]

            # Extract 3 crops
            crop_size = min(h, w // 2)
            left_crop = img[:crop_size, :crop_size]
            center_crop = img[:crop_size, w // 4: w // 4 + crop_size]
            right_crop = img[:crop_size, w - crop_size:]

            # Apply same augmentation to all crops
            if self.transform:
                transformed = self.transform(image=left_crop)
                left_crop = transformed["image"]
                transformed = self.transform(image=center_crop)
                center_crop = transformed["image"]
                transformed = self.transform(image=right_crop)
                right_crop = transformed["image"]

            # Process crops
            left = self._process_crop(left_crop)
            center = self._process_crop(center_crop)
            right = self._process_crop(right_crop)

            # Targets (log transform)
            targets = torch.tensor([
                np.log1p(row["Dry_Total"]),
                np.log1p(row["GDM"]),
                np.log1p(row["Height"])
            ], dtype=torch.float32)

            return {"left": left, "center": center, "right": right, "targets": targets}

    def collate_fn(batch):
        return {
            "left": torch.stack([b["left"] for b in batch]),
            "center": torch.stack([b["center"] for b in batch]),
            "right": torch.stack([b["right"] for b in batch]),
            "targets": torch.stack([b["targets"] for b in batch])
        }

    # Model with progressive unfreezing support
    class DINOv2ThreeStreamDynamic(nn.Module):
        def __init__(self, model_name, n_targets=3, hidden_dim=512, proj_dim=256,
                     patch_hidden=128, dropout=0.1, token_dropout=0.3):
            super().__init__()
            self.token_dropout = token_dropout
            self.current_phase = 1  # Start in Phase 1
            self.lora_applied = False

            # Load backbone - FULLY FROZEN initially
            self.backbone = timm.create_model(
                model_name, pretrained=True, num_classes=0, in_chans=6
            )

            # Freeze entire backbone for Phase 1
            for param in self.backbone.parameters():
                param.requires_grad = False

            self.embed_dim = self.backbone.embed_dim
            print(f"DINOv2 embed_dim: {self.embed_dim}")
            print(f"Backbone fully frozen (Phase 1)")

            # Count blocks for later LoRA application
            if hasattr(self.backbone, 'blocks'):
                self.num_blocks = len(self.backbone.blocks)
            else:
                self.num_blocks = 24  # Default for ViT-L
            print(f"Total transformer blocks: {self.num_blocks}")

            # SHARED projection layer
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

        def apply_lora(self, lora_r, lora_alpha, target_modules, lora_layers):
            """Apply LoRA to last N blocks (Phase 2)"""
            if self.lora_applied:
                print("  LoRA already applied, skipping")
                return

            blocks_to_adapt = list(range(self.num_blocks - lora_layers, self.num_blocks))
            print(f"  Applying LoRA to blocks: {blocks_to_adapt} (of {self.num_blocks} total)")

            # Build target module list for specific blocks
            # timm uses: blocks.{idx}.attn.qkv, blocks.{idx}.attn.proj
            lora_target_list = []
            for block_idx in blocks_to_adapt:
                for module_name in target_modules:
                    lora_target_list.append(f"blocks.{block_idx}.attn.{module_name}")

            lora_config = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                target_modules=lora_target_list,
                lora_dropout=0.05,
                bias="none",
            )

            self.backbone = get_peft_model(self.backbone, lora_config)
            self.backbone.print_trainable_parameters()
            self.lora_applied = True
            self.current_phase = 2

        def unfreeze_layernorm(self):
            """Unfreeze LayerNorm layers only (Phase 3)"""
            print("  Unfreezing LayerNorm layers...")
            unfrozen_count = 0

            # Get the base model if LoRA is applied
            base_model = self.backbone.base_model if self.lora_applied else self.backbone

            for name, param in base_model.named_parameters():
                if 'norm' in name.lower() or 'ln' in name.lower():
                    param.requires_grad = True
                    unfrozen_count += 1

            print(f"  Unfrozen {unfrozen_count} LayerNorm parameters")
            self.current_phase = 3

        def get_param_groups(self, head_lr, lora_lr=None, layernorm_lr=None):
            """Get parameter groups based on current phase"""
            # Head params (always trained)
            head_params = list(self.proj_layer.parameters()) + \
                         list(self.density_head.parameters()) + \
                         list(self.mean_head.parameters()) + \
                         list(self.logvar_head.parameters())

            param_groups = [{"params": head_params, "lr": head_lr}]

            if self.current_phase >= 2 and self.lora_applied:
                # LoRA params
                lora_params = [p for n, p in self.backbone.named_parameters()
                              if 'lora_' in n and p.requires_grad]
                if lora_params and lora_lr:
                    param_groups.append({"params": lora_params, "lr": lora_lr})

            if self.current_phase >= 3:
                # LayerNorm params
                base_model = self.backbone.base_model if self.lora_applied else self.backbone
                ln_params = [p for n, p in base_model.named_parameters()
                            if ('norm' in n.lower() or 'ln' in n.lower()) and p.requires_grad]
                if ln_params and layernorm_lr:
                    param_groups.append({"params": ln_params, "lr": layernorm_lr})

            return param_groups

        def _extract_features(self, x):
            """Extract features for one crop"""
            # Get features - need to use forward_features for proper output
            if self.lora_applied:
                # For PEFT-wrapped model, access forward_features through base_model
                features = self.backbone.base_model.forward_features(x)
            else:
                features = self.backbone.forward_features(x)

            # Extract CLS and patches
            if hasattr(self.backbone, 'num_prefix_tokens'):
                num_prefix = self.backbone.num_prefix_tokens
            elif hasattr(self.backbone, 'base_model') and hasattr(self.backbone.base_model, 'num_prefix_tokens'):
                num_prefix = self.backbone.base_model.num_prefix_tokens
            else:
                num_prefix = 1

            cls_token = features[:, 0]
            patch_tokens = features[:, num_prefix:]

            # Norm-based saliency
            patch_norms = patch_tokens.norm(dim=-1)
            patch_norms = patch_norms.clamp_min(1e-9)
            saliency_weights = patch_norms / patch_norms.sum(dim=-1, keepdim=True)

            # Project
            patch_proj = self.proj_layer(patch_tokens)
            cls_proj = self.proj_layer(cls_token)

            # Pooling
            avg_pool = patch_proj.mean(dim=1)
            saliency_pool = torch.einsum('bn,bnd->bd', saliency_weights, patch_proj)

            pooled = torch.cat([cls_proj, avg_pool, saliency_pool], dim=1)

            return pooled, patch_proj, saliency_weights

        def forward(self, left_img, center_img, right_img, training=True):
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
                sal_left, sal_center, sal_right = saliency_left, saliency_center, saliency_right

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
                "pred": final_pred,
                "mu_fused": mu_fused,
                "patch_pred": patch_pred_fused,
                "logvar_left": logvar_left,
                "logvar_center": logvar_center,
                "logvar_right": logvar_right,
            }

    # Loss function
    def heteroscedastic_loss(outputs, targets, sigma_penalty=0.01):
        pred = outputs["pred"]
        mse_loss = F.mse_loss(pred, targets)

        # Penalize high uncertainty
        all_logvars = torch.cat([outputs["logvar_left"], outputs["logvar_center"], outputs["logvar_right"]], dim=0)
        sigma_reg = sigma_penalty * all_logvars.exp().mean()

        return mse_loss + sigma_reg

    # Weighted R² for biomass
    def weighted_r2_score(y_true, y_pred):
        target_weights = {"total": 1.0, "gdm": 1.0, "green": 0.5, "dead": 0.5, "clover": 0.5}
        target_names = ["total", "gdm", "green", "dead", "clover"][:y_true.shape[1]]

        total_weight = 0
        weighted_r2 = 0
        details = {}

        for i, name in enumerate(target_names):
            r2 = r2_score(y_true[:, i], y_pred[:, i])
            weight = target_weights.get(name, 0.5)
            weighted_r2 += r2 * weight
            total_weight += weight
            details[name] = r2

        return weighted_r2 / total_weight, details

    # Training functions
    def train_epoch(model, loader, optimizer, scaler, device, sigma_penalty):
        model.train()
        total_loss = 0

        for batch in tqdm(loader, desc="Training"):
            left = batch["left"].to(device)
            center = batch["center"].to(device)
            right = batch["right"].to(device)
            targets = batch["targets"].to(device)

            optimizer.zero_grad()
            with autocast():
                outputs = model(left, center, right, training=True)
                loss = heteroscedastic_loss(outputs, targets, sigma_penalty)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()

        return total_loss / len(loader)

    @torch.no_grad()
    def validate(model, loader, device):
        model.eval()
        all_preds, all_targets = [], []

        for batch in tqdm(loader, desc="Validating"):
            left = batch["left"].to(device)
            center = batch["center"].to(device)
            right = batch["right"].to(device)
            with autocast():
                outputs = model(left, center, right, training=False)
            all_preds.append(outputs['pred'].cpu().numpy())
            all_targets.append(batch["targets"].numpy())

        return weighted_r2_score(np.vstack(all_targets), np.vstack(all_preds))

    # Training loop with progressive phases
    kfold = KFold(n_splits=CONFIG["n_folds"], shuffle=True, random_state=CONFIG["seed"])
    fold_results = []
    md5_manifest = {}

    for fold, (train_idx, val_idx) in enumerate(kfold.split(train_df)):
        print(f"\n{'='*60}\nFOLD {fold}\n{'='*60}")
        train_fold = train_df.iloc[train_idx]
        val_fold = train_df.iloc[val_idx]

        train_loader = DataLoader(
            BiomassDataset3Stream(train_fold, data_path, CONFIG["img_size"], True),
            CONFIG["batch_size"], shuffle=True, num_workers=4, pin_memory=True,
            collate_fn=collate_fn
        )
        val_loader = DataLoader(
            BiomassDataset3Stream(val_fold, data_path, CONFIG["img_size"], False),
            CONFIG["batch_size"], shuffle=False, num_workers=4, pin_memory=True,
            collate_fn=collate_fn
        )

        # Create model (starts in Phase 1: frozen backbone)
        model = DINOv2ThreeStreamDynamic(
            CONFIG["model_name"],
            n_targets=CONFIG["n_targets"],
            hidden_dim=CONFIG["hidden_dim"],
            proj_dim=CONFIG["proj_dim"],
            patch_hidden=CONFIG["patch_hidden"],
            dropout=CONFIG["dropout"],
            token_dropout=CONFIG["token_dropout"],
        ).to(device)

        print(f"\n--- Phase 1: Head-only (frozen backbone) ---")

        # Phase tracking
        current_phase = 1
        phase_best_r2 = -float("inf")
        phase_patience_counter = 0
        global_best_r2 = -float("inf")
        global_best_state = None
        global_patience_counter = 0
        final_phase = 1

        # Create optimizer for Phase 1
        optimizer = torch.optim.AdamW(
            model.get_param_groups(CONFIG["head_lr"]),
            weight_decay=CONFIG["weight_decay"]
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=5, T_mult=2, eta_min=1e-7
        )
        scaler = GradScaler()

        for epoch in range(CONFIG["total_epochs"]):
            print(f"\nEpoch {epoch+1}/{CONFIG['total_epochs']} (Phase {current_phase})")

            train_loss = train_epoch(model, train_loader, optimizer, scaler, device,
                                    CONFIG["sigma_penalty"])
            val_r2, val_details = validate(model, val_loader, device)
            scheduler.step()

            print(f"Train Loss: {train_loss:.4f}, Val R²: {val_r2:.4f}")
            print(f"  Details: {val_details}")

            # Global best tracking
            if val_r2 > global_best_r2:
                global_best_r2 = val_r2
                global_best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                global_patience_counter = 0
                print(f"  -> New global best R²: {global_best_r2:.4f}")
            else:
                global_patience_counter += 1

            # Phase-specific tracking
            if val_r2 > phase_best_r2:
                phase_best_r2 = val_r2
                phase_patience_counter = 0
            else:
                phase_patience_counter += 1

            # Check for phase transition
            if phase_patience_counter >= CONFIG["phase_patience"]:
                if current_phase == 1:
                    print(f"\n--- Phase 1 plateaued, switching to Phase 2 (LoRA) ---")
                    model.apply_lora(
                        CONFIG["lora_r"],
                        CONFIG["lora_alpha"],
                        CONFIG["lora_target_modules"],
                        CONFIG["lora_layers"]
                    )
                    current_phase = 2
                    final_phase = 2
                    phase_best_r2 = val_r2
                    phase_patience_counter = 0

                    # New optimizer with LoRA params
                    optimizer = torch.optim.AdamW(
                        model.get_param_groups(CONFIG["head_lr"], CONFIG["lora_lr"]),
                        weight_decay=CONFIG["weight_decay"]
                    )
                    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                        optimizer, T_0=5, T_mult=2, eta_min=1e-7
                    )

                elif current_phase == 2:
                    print(f"\n--- Phase 2 plateaued, switching to Phase 3 (Unfreeze LayerNorm) ---")
                    model.unfreeze_layernorm()
                    current_phase = 3
                    final_phase = 3
                    phase_best_r2 = val_r2
                    phase_patience_counter = 0

                    # New optimizer with LayerNorm params
                    optimizer = torch.optim.AdamW(
                        model.get_param_groups(CONFIG["head_lr"], CONFIG["lora_lr"], CONFIG["layernorm_lr"]),
                        weight_decay=CONFIG["weight_decay"]
                    )
                    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                        optimizer, T_0=5, T_mult=2, eta_min=1e-7
                    )

            # Global early stopping
            if global_patience_counter >= CONFIG["early_stop_patience"]:
                print(f"Global early stopping at epoch {epoch+1}")
                break

        # Save best model for this fold
        print(f"\nFold {fold} best R²: {global_best_r2:.4f} (reached Phase {final_phase})")

        if global_best_state:
            save_path = data_path / f"dinov2_v20_fold{fold}.pth"
            try:
                md5_hash = save_weights_verified(global_best_state, save_path, vol)
                md5_manifest[f"fold{fold}"] = {
                    "file": f"dinov2_v20_fold{fold}.pth",
                    "md5": md5_hash,
                    "r2": float(global_best_r2),
                    "final_phase": final_phase
                }
                fold_results.append(global_best_r2)
            except Exception as e:
                print(f"Fold {fold} save FAILED: {e}")
                fold_results.append(-999)

        del model, optimizer, scheduler
        gc.collect()
        torch.cuda.empty_cache()

    # Save manifest
    manifest_path = data_path / "dinov2_v20_manifest.json"
    manifest_data = {
        "model": "dinov2_v20_dynamic",
        "config": CONFIG,
        "fold_results": fold_results,
        "mean_r2": float(np.mean([r for r in fold_results if r > -100])),
        "files": md5_manifest
    }
    with open(manifest_path, "w") as f:
        json.dump(manifest_data, f, indent=2)
    vol.commit()

    print("\n" + "=" * 60)
    print("DINOv2 V20 DYNAMIC PROGRESSIVE FINETUNING COMPLETE")
    print("=" * 60)
    for fold_idx, r2 in enumerate(fold_results):
        phase = md5_manifest.get(f"fold{fold_idx}", {}).get("final_phase", "?")
        print(f"Fold {fold_idx} R²: {r2:.4f} (Phase {phase})")
    print(f"Mean R²: {manifest_data['mean_r2']:.4f}")
    print(f"Std R²:  {np.std([r for r in fold_results if r > -100]):.4f}")

    print(f"\nFinal Result: {manifest_data}")

    return manifest_data


@app.local_entrypoint()
def main():
    result = train_dinov2_v20_dynamic.remote()
    print(f"\nResults: {result}")
