"""
DINOv3 V16 - Dynamic LoRA + 3-Stream Progressive Finetuning
============================================================
Strategy for large models (DINOv3-H+):
- Phase 1: Head-only (frozen backbone)
- Phase 2: LoRA on last 1-2 blocks (conservative K=1)
- Phase 3: Unfreeze LayerNorm only

Key DINOv3 considerations:
- Has 4 register tokens (must exclude from pooling!)
- Sequence: [CLS] + [REG x 4] + [PATCH x N]
- Needs transformers>=4.56.0
- Use simple head (triple innovation HURTS DINOv3)

Model: facebook/dinov3-vith16plus-pretrain-lvd1689m
"""

import modal
import os

app = modal.App("dinov3-dynamic-lora")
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
        "accelerate", "transformers>=4.56.0", "opencv-python-headless",
        "pandas", "numpy<2", "tqdm", "scikit-learn", "albumentations",
        "safetensors", "huggingface_hub", "peft>=0.7.0"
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
    timeout=18000,
    volumes={DATA_DIR: vol},
    secrets=[hf_secret]
)
def train_dinov3_dynamic_lora():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    from torch.cuda.amp import GradScaler, autocast
    from transformers import AutoModel, AutoImageProcessor
    from peft import LoraConfig, get_peft_model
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

    CONFIG = {
        "seed": 42,
        "n_folds": 5,
        "total_epochs": 25,
        "batch_size": 4,
        # Phase-specific learning rates
        "head_lr": 1e-3,
        "lora_lr": 2e-5,  # Very conservative for DINOv3
        "layernorm_lr": 5e-6,
        "weight_decay": 1e-5,
        "img_size": 512,  # 512 = 16 * 32, divisible by patch 16
        # Phase switching
        "phase_patience": 4,
        "early_stop_patience": 8,
        # Model
        "n_targets": 3,
        "hidden_dim": 512,
        "proj_dim": 256,
        "dropout": 0.1,
        "num_register_tokens": 4,  # DINOv3 has 4 register tokens!
        "model_name": "facebook/dinov3-vith16plus-pretrain-lvd1689m",
        # LoRA config (conservative for DINOv3)
        "lora_r": 8,
        "lora_alpha": 16,
        "lora_target_modules": ["query", "key", "value", "projection"],  # HuggingFace ViT naming
        "lora_layers": 1,  # VERY conservative: only last 1 block
    }

    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(DATA_DIR)

    print("=" * 60)
    print("DINOv3 V16 - DYNAMIC LoRA + 3-STREAM")
    print("=" * 60)
    print("Strategy: Head-only → LoRA (K=1) → Unfreeze LayerNorm")
    print("Key: Simple head (triple innovation HURTS DINOv3)")
    print("Key: Exclude register tokens from pooling!")
    print(f"Config: {CONFIG}")
    print(f"Device: {device}")

    # Load image processor
    print(f"\nLoading DINOv3 image processor...")
    image_processor = AutoImageProcessor.from_pretrained(CONFIG["model_name"])
    print(f"  Image processor loaded")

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

    # Dataset class (3-stream for DINOv3)
    class BiomassDataset3Stream(Dataset):
        def __init__(self, df, data_path, image_processor, img_size=512, augment=False):
            self.df = df.reset_index(drop=True)
            self.data_path = data_path
            self.image_processor = image_processor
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
            """Process a single crop through DINOv3 image processor."""
            crop = cv2.resize(crop, (self.img_size, self.img_size))
            crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

            # Use DINOv3's image processor
            processed = self.image_processor(images=crop_rgb, return_tensors="pt")
            return processed["pixel_values"].squeeze(0)

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            img_path = self.data_path / row["image_path"]
            img = cv2.imread(str(img_path))

            if img is None:
                img = np.zeros((1000, 2000, 3), dtype=np.uint8)

            h, w = img.shape[:2]

            # Extract 3 crops (left, center, right)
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

    # Model with dynamic LoRA support
    class DINOv3ThreeStreamDynamic(nn.Module):
        def __init__(self, model_name, n_targets=3, hidden_dim=512, proj_dim=256,
                     dropout=0.1, num_register_tokens=4):
            super().__init__()
            self.num_register_tokens = num_register_tokens
            self.current_phase = 1
            self.lora_applied = False

            # Load DINOv3 backbone - FULLY FROZEN initially
            print(f"Loading DINOv3 from {model_name}...")
            self.backbone = AutoModel.from_pretrained(model_name)
            self.embed_dim = self.backbone.config.hidden_size
            print(f"  Embed dim: {self.embed_dim}")

            # Freeze entire backbone
            for param in self.backbone.parameters():
                param.requires_grad = False
            print(f"  Backbone fully frozen (Phase 1)")

            # Count layers
            if hasattr(self.backbone, 'layers'):
                self.num_layers = len(self.backbone.layers)
            elif hasattr(self.backbone, 'encoder') and hasattr(self.backbone.encoder, 'layer'):
                self.num_layers = len(self.backbone.encoder.layer)
            else:
                self.num_layers = 40  # Default for ViT-H+
            print(f"  Total transformer layers: {self.num_layers}")

            # Simple head (NOT triple innovation - it hurts DINOv3!)
            # Use avg pooling of patch tokens (exclude CLS and register tokens)
            self.head = nn.Sequential(
                nn.LayerNorm(self.embed_dim),
                nn.Linear(self.embed_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_targets)
            )

            # Heteroscedastic variance head
            self.logvar_head = nn.Sequential(
                nn.LayerNorm(self.embed_dim),
                nn.Linear(self.embed_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_targets)
            )

        def apply_lora(self, lora_r, lora_alpha, target_modules, lora_layers):
            """Apply LoRA to last N layers (Phase 2)"""
            if self.lora_applied:
                return

            target_layer_indices = list(range(self.num_layers - lora_layers, self.num_layers))
            print(f"  Applying LoRA to layers: {target_layer_indices} (of {self.num_layers} total)")

            # Debug: print available module names to help identify correct targets
            print("  Available modules containing 'attention':")
            attn_modules = [n for n, _ in self.backbone.named_modules() if 'attention' in n.lower()]
            for m in attn_modules[:20]:  # Print first 20
                print(f"    {m}")
            if len(attn_modules) > 20:
                print(f"    ... and {len(attn_modules) - 20} more")

            # Try different naming patterns for HuggingFace DINOv3
            # Pattern 1: encoder.layers.{idx}.attention.{module}
            # Pattern 2: layers.{idx}.attention.{module}
            # Pattern 3: dinov3.encoder.layers.{idx}.attention.attention.{module}
            patterns = [
                "encoder.layers.{idx}.attention.attention.{mod}",
                "dinov3.encoder.layers.{idx}.attention.attention.{mod}",
                "layers.{idx}.attention.{mod}",
                "encoder.layer.{idx}.attention.self.{mod}",  # BERT-style
            ]

            lora_config = None
            for pattern in patterns:
                lora_target_list = []
                for layer_idx in target_layer_indices:
                    for module_name in target_modules:
                        lora_target_list.append(pattern.format(idx=layer_idx, mod=module_name))

                try:
                    test_config = LoraConfig(
                        r=lora_r,
                        lora_alpha=lora_alpha,
                        target_modules=lora_target_list,
                        lora_dropout=0.05,
                        bias="none",
                    )
                    self.backbone = get_peft_model(self.backbone, test_config)
                    self.backbone.print_trainable_parameters()
                    lora_config = test_config
                    print(f"  SUCCESS: Used pattern '{pattern}'")
                    break
                except Exception as e:
                    print(f"  Pattern '{pattern}' failed: {str(e)[:100]}...")
                    continue

            if lora_config is None:
                print(f"  WARNING: All specific patterns failed, trying regex fallback...")
                # Fallback: use regex to match any attention modules
                try:
                    lora_config = LoraConfig(
                        r=lora_r,
                        lora_alpha=lora_alpha,
                        target_modules=r".*attention.*(?:query|key|value|projection|qkv|proj).*",
                        lora_dropout=0.05,
                        bias="none",
                    )
                    self.backbone = get_peft_model(self.backbone, lora_config)
                    self.backbone.print_trainable_parameters()
                    print(f"  SUCCESS: Used regex fallback")
                except Exception as e2:
                    print(f"  Regex fallback failed: {e2}")
                    # Last resort: target all linear layers with common attention names
                    lora_config = LoraConfig(
                        r=lora_r,
                        lora_alpha=lora_alpha,
                        target_modules=["query", "key", "value", "projection", "qkv", "proj", "out_proj"],
                        lora_dropout=0.05,
                        bias="none",
                    )
                    self.backbone = get_peft_model(self.backbone, lora_config)
                    self.backbone.print_trainable_parameters()
                    print(f"  SUCCESS: Used list fallback")

            self.lora_applied = True
            self.current_phase = 2

        def unfreeze_layernorm(self):
            """Unfreeze LayerNorm layers only (Phase 3)"""
            print("  Unfreezing LayerNorm layers...")
            unfrozen_count = 0

            base_model = self.backbone.base_model if self.lora_applied else self.backbone

            for name, param in base_model.named_parameters():
                if 'norm' in name.lower() or 'ln' in name.lower():
                    param.requires_grad = True
                    unfrozen_count += 1

            print(f"  Unfrozen {unfrozen_count} LayerNorm parameters")
            self.current_phase = 3

        def get_param_groups(self, head_lr, lora_lr=None, layernorm_lr=None):
            head_params = list(self.head.parameters()) + list(self.logvar_head.parameters())
            param_groups = [{"params": head_params, "lr": head_lr}]

            if self.current_phase >= 2 and self.lora_applied:
                lora_params = [p for n, p in self.backbone.named_parameters()
                              if 'lora_' in n and p.requires_grad]
                if lora_params and lora_lr:
                    param_groups.append({"params": lora_params, "lr": lora_lr})

            if self.current_phase >= 3:
                base_model = self.backbone.base_model if self.lora_applied else self.backbone
                ln_params = [p for n, p in base_model.named_parameters()
                            if ('norm' in n.lower() or 'ln' in n.lower()) and p.requires_grad]
                if ln_params and layernorm_lr:
                    param_groups.append({"params": ln_params, "lr": layernorm_lr})

            return param_groups

        def _extract_features(self, x):
            """Extract features for one crop, EXCLUDING register tokens!"""
            if self.lora_applied:
                outputs = self.backbone.base_model(x, output_hidden_states=True, return_dict=True)
            else:
                outputs = self.backbone(x, output_hidden_states=True, return_dict=True)

            hidden_states = outputs.last_hidden_state  # (B, seq_len, D)

            # CRITICAL: Exclude CLS and register tokens!
            # Sequence: [CLS] + [REG x 4] + [PATCH x N]
            # So patch tokens start at index 1 + num_register_tokens = 5
            patch_start = 1 + self.num_register_tokens
            patch_tokens = hidden_states[:, patch_start:]  # (B, N_patches, D)

            # Simple avg pooling over patch tokens
            pooled = patch_tokens.mean(dim=1)  # (B, D)

            return pooled

        def forward(self, left_img, center_img, right_img):
            # Extract features for all three crops
            pooled_left = self._extract_features(left_img)
            pooled_center = self._extract_features(center_img)
            pooled_right = self._extract_features(right_img)

            # Simple predictions
            mu_left = self.head(pooled_left)
            mu_center = self.head(pooled_center)
            mu_right = self.head(pooled_right)

            logvar_left = torch.clamp(self.logvar_head(pooled_left), -6, 3)
            logvar_center = torch.clamp(self.logvar_head(pooled_center), -6, 3)
            logvar_right = torch.clamp(self.logvar_head(pooled_right), -6, 3)

            # Variance-weighted fusion
            w_left = torch.exp(-logvar_left)
            w_center = torch.exp(-logvar_center)
            w_right = torch.exp(-logvar_right)
            w_sum = w_left + w_center + w_right + 1e-6

            mu_fused = (w_left * mu_left + w_center * mu_center + w_right * mu_right) / w_sum

            return {
                "pred": mu_fused,
                "logvar_left": logvar_left,
                "logvar_center": logvar_center,
                "logvar_right": logvar_right,
            }

    # Loss function
    def heteroscedastic_loss(outputs, targets, sigma_penalty=0.01):
        pred = outputs["pred"]
        mse_loss = F.mse_loss(pred, targets)

        all_logvars = torch.cat([outputs["logvar_left"], outputs["logvar_center"], outputs["logvar_right"]], dim=0)
        sigma_reg = sigma_penalty * all_logvars.exp().mean()

        return mse_loss + sigma_reg

    # Weighted R²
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
    def train_epoch(model, loader, optimizer, scaler, device, sigma_penalty=0.01):
        model.train()
        total_loss = 0

        for batch in tqdm(loader, desc="Training"):
            left = batch["left"].to(device)
            center = batch["center"].to(device)
            right = batch["right"].to(device)
            targets = batch["targets"].to(device)

            optimizer.zero_grad()
            with autocast():
                outputs = model(left, center, right)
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
                outputs = model(left, center, right)
            all_preds.append(outputs['pred'].cpu().numpy())
            all_targets.append(batch["targets"].numpy())

        return weighted_r2_score(np.vstack(all_targets), np.vstack(all_preds))

    # Training loop
    kfold = KFold(n_splits=CONFIG["n_folds"], shuffle=True, random_state=CONFIG["seed"])
    fold_results = []
    md5_manifest = {}

    for fold, (train_idx, val_idx) in enumerate(kfold.split(train_df)):
        print(f"\n{'='*60}\nFOLD {fold}\n{'='*60}")
        train_fold = train_df.iloc[train_idx]
        val_fold = train_df.iloc[val_idx]

        train_loader = DataLoader(
            BiomassDataset3Stream(train_fold, data_path, image_processor, CONFIG["img_size"], True),
            CONFIG["batch_size"], shuffle=True, num_workers=4, pin_memory=True,
            collate_fn=collate_fn
        )
        val_loader = DataLoader(
            BiomassDataset3Stream(val_fold, data_path, image_processor, CONFIG["img_size"], False),
            CONFIG["batch_size"], shuffle=False, num_workers=4, pin_memory=True,
            collate_fn=collate_fn
        )

        model = DINOv3ThreeStreamDynamic(
            CONFIG["model_name"],
            n_targets=CONFIG["n_targets"],
            hidden_dim=CONFIG["hidden_dim"],
            proj_dim=CONFIG["proj_dim"],
            dropout=CONFIG["dropout"],
            num_register_tokens=CONFIG["num_register_tokens"],
        ).to(device)

        print(f"\n--- Phase 1: Head-only (frozen backbone) ---")

        current_phase = 1
        phase_best_r2 = -float("inf")
        phase_patience_counter = 0
        global_best_r2 = -float("inf")
        global_best_state = None
        global_patience_counter = 0
        final_phase = 1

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

            train_loss = train_epoch(model, train_loader, optimizer, scaler, device)
            val_r2, val_details = validate(model, val_loader, device)
            scheduler.step()

            print(f"Train Loss: {train_loss:.4f}, Val R²: {val_r2:.4f}")
            print(f"  Details: {val_details}")

            if val_r2 > global_best_r2:
                global_best_r2 = val_r2
                global_best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                global_patience_counter = 0
                print(f"  -> New global best R²: {global_best_r2:.4f}")
            else:
                global_patience_counter += 1

            if val_r2 > phase_best_r2:
                phase_best_r2 = val_r2
                phase_patience_counter = 0
            else:
                phase_patience_counter += 1

            # Phase transitions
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

                    optimizer = torch.optim.AdamW(
                        model.get_param_groups(CONFIG["head_lr"], CONFIG["lora_lr"], CONFIG["layernorm_lr"]),
                        weight_decay=CONFIG["weight_decay"]
                    )
                    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                        optimizer, T_0=5, T_mult=2, eta_min=1e-7
                    )

            if global_patience_counter >= CONFIG["early_stop_patience"]:
                print(f"Global early stopping at epoch {epoch+1}")
                break

        print(f"\nFold {fold} best R²: {global_best_r2:.4f} (reached Phase {final_phase})")

        if global_best_state:
            save_path = data_path / f"dinov3_dynamic_fold{fold}.pth"
            try:
                md5_hash = save_weights_verified(global_best_state, save_path, vol)
                md5_manifest[f"fold{fold}"] = {
                    "file": f"dinov3_dynamic_fold{fold}.pth",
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
    manifest_path = data_path / "dinov3_dynamic_manifest.json"
    manifest_data = {
        "model": "dinov3_dynamic_lora",
        "config": CONFIG,
        "fold_results": fold_results,
        "mean_r2": float(np.mean([r for r in fold_results if r > -100])),
        "files": md5_manifest
    }
    with open(manifest_path, "w") as f:
        json.dump(manifest_data, f, indent=2)
    vol.commit()

    print("\n" + "=" * 60)
    print("DINOv3 DYNAMIC LoRA TRAINING COMPLETE")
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
    result = train_dinov3_dynamic_lora.remote()
    print(f"\nResults: {result}")
