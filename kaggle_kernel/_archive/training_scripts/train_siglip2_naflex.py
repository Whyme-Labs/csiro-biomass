"""
SigLIP2 NaFlex - Native Aspect Ratio for 2:1 Panoramas
=======================================================
Purpose-built backbone for preserving native aspect ratio.

PROGRESSIVE FINETUNING STRATEGY (per CLAUDE.md):
1. Phase 1: Frozen backbone, head-only (POOLING-FIRST!)
2. Phase 2: Apply LoRA to last 1-2 blocks (when Phase 1 plateaus)
3. Phase 3: Unfreeze LayerNorm only (very rare, only if needed)

Key insights:
- Mask-aware pooling is 80% of the work
- SigLIP2 overfits fast with aggressive unfreezing
- max_num_patches: 512 (debug) → 1024 (final)
"""

import modal
import os
import hashlib

app = modal.App("siglip2-naflex-progressive")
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
        "transformers>=4.51.0",  # Need recent version for SigLIP2 NaFlex
        "opencv-python-headless",
        "pandas", "numpy<2", "tqdm", "scikit-learn", "albumentations",
        "peft>=0.7.0",  # For LoRA
    )
)


def compute_md5(filepath):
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
    volumes={DATA_DIR: vol}
)
def train_siglip2_naflex():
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
    from transformers import AutoImageProcessor, Siglip2VisionModel
    from peft import LoraConfig, get_peft_model
    import warnings
    warnings.filterwarnings("ignore")

    CONFIG = {
        "seed": 42,
        "n_folds": 5,
        "total_epochs": 25,  # Total across all phases
        "batch_size": 4,
        # Learning rates
        "head_lr": 1e-3,
        "lora_lr": 5e-5,
        "weight_decay": 1e-5,
        # Phase switching
        "phase_patience": 4,  # Epochs to wait before switching phase
        "early_stop_patience": 8,  # Global early stopping
        # Model
        "n_targets": 3,
        "hidden_dim": 256,  # Small head (avoid overfit)
        "dropout": 0.3,  # Heavy dropout
        # SigLIP2 NaFlex specific
        "model_name": "google/siglip2-so400m-patch16-naflex",
        "max_num_patches": 1024,  # 1024 for final (H≈362, W≈724)
        # LoRA config (for Phase 2)
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_target_modules": ["q_proj", "k_proj", "v_proj", "out_proj"],
        "lora_layers": 1,  # Very conservative: only last 1 block
    }

    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(DATA_DIR)

    print("=" * 60)
    print("SigLIP2 NaFlex - PROGRESSIVE FINETUNING")
    print("=" * 60)
    print("Strategy: Pooling-first → Head-only → LoRA (K=1)")
    print("Phase 1: Frozen backbone, train head only")
    print("Phase 2: Add LoRA to last 1 block (when Phase 1 plateaus)")
    print(f"Config: {CONFIG}")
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

    # Load processor with NaFlex settings
    print(f"\nLoading SigLIP2 NaFlex processor...")
    processor = AutoImageProcessor.from_pretrained(
        CONFIG["model_name"],
        max_num_patches=CONFIG["max_num_patches"],
    )
    print(f"  Processor loaded with max_num_patches={CONFIG['max_num_patches']}")

    class SigLIP2NaFlexRegressor(nn.Module):
        """
        SigLIP2 NaFlex with mask-aware pooling for regression.
        Supports progressive finetuning phases.
        """
        def __init__(self, model_name, n_targets=3, hidden_dim=256, dropout=0.3):
            super().__init__()

            print(f"Loading SigLIP2 NaFlex backbone: {model_name}...")
            self.backbone = Siglip2VisionModel.from_pretrained(model_name)
            self.embed_dim = self.backbone.config.hidden_size
            print(f"  Embed dim: {self.embed_dim}")

            # Start with frozen backbone (Phase 1)
            self._freeze_backbone()

            # Small regression head (avoid overfit)
            self.head = nn.Sequential(
                nn.LayerNorm(self.embed_dim),
                nn.Dropout(dropout),
                nn.Linear(self.embed_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_targets)
            )

            # Heteroscedastic logvar head
            self.logvar_head = nn.Sequential(
                nn.LayerNorm(self.embed_dim),
                nn.Dropout(dropout),
                nn.Linear(self.embed_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_targets)
            )

            self.phase = 1
            self.lora_applied = False

        def _freeze_backbone(self):
            """Freeze entire backbone for Phase 1."""
            for param in self.backbone.parameters():
                param.requires_grad = False
            print("  Backbone frozen (Phase 1)")

        def apply_lora(self, lora_r, lora_alpha, target_modules, lora_layers):
            """Apply LoRA to last N layers for Phase 2."""
            if self.lora_applied:
                print("  LoRA already applied, skipping")
                return

            # Siglip2VisionModel structure: vision_model.encoder.layers or encoder.layers
            # Try different paths to find the encoder layers
            if hasattr(self.backbone, 'vision_model') and hasattr(self.backbone.vision_model, 'encoder'):
                encoder = self.backbone.vision_model.encoder
            elif hasattr(self.backbone, 'encoder'):
                encoder = self.backbone.encoder
            else:
                # Print model structure for debugging
                print(f"  Model attributes: {[attr for attr in dir(self.backbone) if not attr.startswith('_')]}")
                # Fallback: apply LoRA to all attention modules without layer filtering
                print("  WARNING: Could not find encoder layers, applying LoRA to all attention modules")
                lora_config = LoraConfig(
                    r=lora_r,
                    lora_alpha=lora_alpha,
                    target_modules=target_modules,
                    lora_dropout=0.1,
                    bias="none",
                )
                self.backbone = get_peft_model(self.backbone, lora_config)
                self.backbone.print_trainable_parameters()
                self.lora_applied = True
                self.phase = 2
                print("  LoRA applied to all attention modules (Phase 2)")
                return

            num_layers = len(encoder.layers)
            target_layer_indices = list(range(num_layers - lora_layers, num_layers))
            print(f"  Applying LoRA to layers: {target_layer_indices} (of {num_layers} total)")

            lora_config = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                target_modules=target_modules,
                lora_dropout=0.1,
                bias="none",
                layers_to_transform=target_layer_indices,
            )

            self.backbone = get_peft_model(self.backbone, lora_config)
            self.backbone.print_trainable_parameters()
            self.lora_applied = True
            self.phase = 2
            print("  LoRA applied (Phase 2)")

        def masked_mean_pool(self, hidden_states, attention_mask):
            """
            CRITICAL: Mask-aware mean pooling.
            This is 80% of the work for SigLIP2 NaFlex!
            """
            mask = attention_mask.unsqueeze(-1).float()  # (B, seq_len, 1)
            masked_hidden = hidden_states * mask
            sum_hidden = masked_hidden.sum(dim=1)  # (B, D)
            valid_count = mask.sum(dim=1).clamp(min=1)  # (B, 1)
            pooled = sum_hidden / valid_count  # (B, D)
            return pooled

        def forward(self, pixel_values, pixel_attention_mask=None, spatial_shapes=None):
            """Forward pass with mask-aware pooling."""
            # NaFlex requires pixel_attention_mask and spatial_shapes
            outputs = self.backbone(
                pixel_values=pixel_values,
                pixel_attention_mask=pixel_attention_mask,
                spatial_shapes=spatial_shapes,
                output_hidden_states=True,
                return_dict=True,
            )

            hidden_states = outputs.last_hidden_state  # (B, seq_len, D)

            # Mask-aware pooling (CRITICAL!)
            if pixel_attention_mask is not None:
                pooled = self.masked_mean_pool(hidden_states, pixel_attention_mask)
            else:
                pooled = hidden_states.mean(dim=1)

            mu = self.head(pooled)
            logvar = torch.clamp(self.logvar_head(pooled), -6, 3)

            return mu, logvar

        def get_param_groups(self, head_lr, lora_lr):
            """Get param groups with different LRs for LoRA vs head."""
            lora_params = []
            head_params = []

            for name, param in self.named_parameters():
                if param.requires_grad:
                    if 'lora' in name.lower():
                        lora_params.append(param)
                    else:
                        head_params.append(param)

            groups = [{"params": head_params, "lr": head_lr}]
            if lora_params:
                groups.append({"params": lora_params, "lr": lora_lr})

            return groups

    class NaFlexDataset(Dataset):
        """Dataset that uses NaFlex processor for native aspect ratio."""
        def __init__(self, df, data_dir, processor, is_train=True):
            self.df = df.reset_index(drop=True)
            self.data_dir = Path(data_dir)
            self.processor = processor
            self.target_cols = ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]
            self.is_train = is_train

            self.transforms = A.Compose([
                A.VerticalFlip(p=0.5),
                A.HorizontalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
            ]) if is_train else None

        def __len__(self):
            return len(self.df)

        def __getitem__(self, idx):
            row = self.df.iloc[idx]

            img = cv2.imread(str(self.data_dir / row["image_path"]))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            if self.transforms:
                img = self.transforms(image=img)["image"]

            # NaFlex processor returns pixel_values, pixel_attention_mask, spatial_shapes
            processed = self.processor(images=img, return_tensors="pt")

            pixel_values = processed["pixel_values"].squeeze(0)

            # NaFlex-specific: attention mask for valid patches
            if "pixel_attention_mask" in processed:
                attention_mask = processed["pixel_attention_mask"].squeeze(0)
            else:
                attention_mask = None

            # NaFlex-specific: spatial shapes for each image
            if "spatial_shapes" in processed:
                spatial_shapes = processed["spatial_shapes"].squeeze(0)
            else:
                spatial_shapes = None

            targets = torch.tensor([row[col] for col in self.target_cols], dtype=torch.float32)

            return {
                "pixel_values": pixel_values,
                "attention_mask": attention_mask,
                "spatial_shapes": spatial_shapes,
                "targets": targets
            }

    def collate_fn(batch):
        """Custom collate for NaFlex processor outputs."""
        pixel_values = torch.stack([b["pixel_values"] for b in batch])
        targets = torch.stack([b["targets"] for b in batch])

        # Handle attention masks (may be None)
        if batch[0]["attention_mask"] is not None:
            max_len = max(b["attention_mask"].shape[0] for b in batch)
            attention_masks = []
            for b in batch:
                mask = b["attention_mask"]
                if mask.shape[0] < max_len:
                    pad = torch.zeros(max_len - mask.shape[0])
                    mask = torch.cat([mask, pad])
                attention_masks.append(mask)
            attention_masks = torch.stack(attention_masks)
        else:
            attention_masks = None

        # Handle spatial shapes (may be None)
        if batch[0]["spatial_shapes"] is not None:
            spatial_shapes = torch.stack([b["spatial_shapes"] for b in batch])
        else:
            spatial_shapes = None

        return {
            "pixel_values": pixel_values,
            "attention_mask": attention_masks,
            "spatial_shapes": spatial_shapes,
            "targets": targets
        }

    def gaussian_nll_loss(mu, logvar, target):
        var = torch.exp(logvar)
        loss = 0.5 * (logvar + (target - mu) ** 2 / (var + 1e-6))
        return loss.mean()

    def weighted_r2_score(y_true, y_pred):
        pred_clover = np.clip(y_pred[:, 0], 0, None)
        pred_dead = np.clip(y_pred[:, 1], 0, None)
        pred_green = np.clip(y_pred[:, 2], 0, None)
        true_clover, true_dead, true_green = y_true[:, 0], y_true[:, 1], y_true[:, 2]
        weights = {"clover": 0.1, "dead": 0.1, "green": 0.1, "gdm": 0.2, "total": 0.5}
        r2_clover = r2_score(np.log1p(true_clover), np.log1p(pred_clover))
        r2_dead = r2_score(np.log1p(true_dead), np.log1p(pred_dead))
        r2_green = r2_score(np.log1p(true_green), np.log1p(pred_green))
        r2_gdm = r2_score(np.log1p(true_green + true_clover), np.log1p(pred_green + pred_clover))
        r2_total = r2_score(np.log1p(true_green + true_dead + true_clover),
                           np.log1p(pred_green + pred_dead + pred_clover))
        weighted = sum(weights[k] * v for k, v in zip(
            ["clover", "dead", "green", "gdm", "total"],
            [r2_clover, r2_dead, r2_green, r2_gdm, r2_total]
        ))
        return weighted, {"clover": r2_clover, "dead": r2_dead, "green": r2_green,
                         "gdm": r2_gdm, "total": r2_total}

    def train_epoch(model, loader, optimizer, scaler, device):
        model.train()
        total_loss = 0

        for batch in tqdm(loader, desc="Training"):
            pixel_values = batch["pixel_values"].to(device)
            attention_mask = batch["attention_mask"]
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)
            spatial_shapes = batch["spatial_shapes"]
            if spatial_shapes is not None:
                spatial_shapes = spatial_shapes.to(device)
            targets = batch["targets"].to(device)

            optimizer.zero_grad()

            with autocast():
                mu, logvar = model(pixel_values, attention_mask, spatial_shapes)
                loss = gaussian_nll_loss(mu, logvar, targets)
                mse = F.mse_loss(mu, targets)
                loss = loss + mse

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
            pixel_values = batch["pixel_values"].to(device)
            attention_mask = batch["attention_mask"]
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)
            spatial_shapes = batch["spatial_shapes"]
            if spatial_shapes is not None:
                spatial_shapes = spatial_shapes.to(device)

            with autocast():
                mu, _ = model(pixel_values, attention_mask, spatial_shapes)

            all_preds.append(mu.cpu().numpy())
            all_targets.append(batch["targets"].numpy())

        return weighted_r2_score(np.vstack(all_targets), np.vstack(all_preds))

    # Training loop with progressive finetuning
    kfold = KFold(n_splits=5, shuffle=True, random_state=CONFIG["seed"])
    fold_results = []
    md5_manifest = {}

    for fold, (train_idx, val_idx) in enumerate(kfold.split(train_df)):
        if fold >= CONFIG["n_folds"]:
            break

        print(f"\n{'='*60}\nFOLD {fold}\n{'='*60}")
        train_fold = train_df.iloc[train_idx]
        val_fold = train_df.iloc[val_idx]

        train_loader = DataLoader(
            NaFlexDataset(train_fold, data_path, processor, True),
            CONFIG["batch_size"], shuffle=True, num_workers=4, pin_memory=True,
            collate_fn=collate_fn
        )
        val_loader = DataLoader(
            NaFlexDataset(val_fold, data_path, processor, False),
            CONFIG["batch_size"], shuffle=False, num_workers=4, pin_memory=True,
            collate_fn=collate_fn
        )

        # Initialize model (Phase 1: frozen backbone)
        model = SigLIP2NaFlexRegressor(
            CONFIG["model_name"],
            n_targets=CONFIG["n_targets"],
            hidden_dim=CONFIG["hidden_dim"],
            dropout=CONFIG["dropout"],
        ).to(device)

        optimizer = torch.optim.AdamW(
            model.get_param_groups(CONFIG["head_lr"], CONFIG["lora_lr"]),
            weight_decay=CONFIG["weight_decay"]
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, CONFIG["total_epochs"], eta_min=1e-7
        )
        scaler = GradScaler()

        # Phase tracking
        current_phase = 1
        phase_best_r2 = -float("inf")
        phase_plateau_counter = 0

        # Global tracking
        global_best_r2 = -float("inf")
        global_best_state = None
        global_plateau_counter = 0

        print(f"\n--- Phase 1: Head-only (frozen backbone) ---")

        for epoch in range(CONFIG["total_epochs"]):
            print(f"\nEpoch {epoch+1}/{CONFIG['total_epochs']} (Phase {current_phase})")
            train_loss = train_epoch(model, train_loader, optimizer, scaler, device)
            val_r2, val_details = validate(model, val_loader, device)
            scheduler.step()

            print(f"Train Loss: {train_loss:.4f}, Val R²: {val_r2:.4f}")
            print(f"  Details: {val_details}")

            # Global best tracking
            if val_r2 > global_best_r2:
                global_best_r2 = val_r2
                global_best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                global_plateau_counter = 0
                print(f"  -> New global best R²: {global_best_r2:.4f}")
            else:
                global_plateau_counter += 1

            # Phase plateau tracking
            if val_r2 > phase_best_r2:
                phase_best_r2 = val_r2
                phase_plateau_counter = 0
            else:
                phase_plateau_counter += 1

            # Check if should switch phase
            if phase_plateau_counter >= CONFIG["phase_patience"] and current_phase == 1:
                print(f"\n--- Phase 1 plateaued, switching to Phase 2 (LoRA) ---")
                current_phase = 2
                phase_plateau_counter = 0
                phase_best_r2 = -float("inf")

                # Apply LoRA
                model.apply_lora(
                    CONFIG["lora_r"],
                    CONFIG["lora_alpha"],
                    CONFIG["lora_target_modules"],
                    CONFIG["lora_layers"]
                )

                # Rebuild optimizer with LoRA params
                optimizer = torch.optim.AdamW(
                    model.get_param_groups(CONFIG["head_lr"], CONFIG["lora_lr"]),
                    weight_decay=CONFIG["weight_decay"]
                )
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, CONFIG["total_epochs"] - epoch, eta_min=1e-7
                )

            # Global early stopping
            if global_plateau_counter >= CONFIG["early_stop_patience"]:
                print(f"Early stopping at epoch {epoch+1}")
                break

        fold_results.append(global_best_r2)
        print(f"\nFold {fold} best R²: {global_best_r2:.4f} (reached Phase {current_phase})")

        # Save weights
        save_path = data_path / f"siglip2_naflex_fold{fold}.pth"
        md5_hash = save_weights_verified(global_best_state, save_path, vol)
        md5_manifest[f"fold{fold}"] = {
            "file": f"siglip2_naflex_fold{fold}.pth",
            "md5": md5_hash,
            "r2": global_best_r2,
            "final_phase": current_phase
        }

        del model, optimizer, scheduler, global_best_state
        gc.collect()
        torch.cuda.empty_cache()

    # Save manifest
    manifest = {
        "model": "siglip2_naflex_progressive",
        "config": CONFIG,
        "fold_results": fold_results,
        "mean_r2": float(np.mean(fold_results)),
        "files": md5_manifest
    }
    with open(data_path / "siglip2_naflex_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    vol.commit()

    print("\n" + "=" * 60)
    print("SigLIP2 NaFlex PROGRESSIVE FINETUNING COMPLETE")
    print("=" * 60)
    for i, r2 in enumerate(fold_results):
        phase = md5_manifest.get(f"fold{i}", {}).get("final_phase", "?")
        print(f"Fold {i} R²: {r2:.4f} (Phase {phase})")
    print(f"Mean R²: {np.mean(fold_results):.4f}")
    print(f"Std R²:  {np.std(fold_results):.4f}")

    return manifest


@app.local_entrypoint()
def main():
    result = train_siglip2_naflex.remote()
    print(f"\nFinal Result: {result}")
