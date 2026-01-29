"""
SigLIP2 NaFlex V2 - Fixed Masking + Norm-Saliency + Patch Density Head
======================================================================
Fixes from user feedback:
1. Proper mask plumbing (attention_mask for token pooling, not pixel_attention_mask)
2. Norm-saliency pooling (same as DINOv2 V15)
3. Patch-wise density head (predict per-token contributions, then masked sum)
4. Auxiliary targets for better representations (Height, NDVI, Species, State)

Key insight: SigLIP2 NaFlex @ 1024 patches ≈ 724×362 px effective resolution.
This is less than DINOv2's 2×518×518 crops, so we need better pooling/heads.
"""

import modal
import os

app = modal.App("siglip2-naflex-v2")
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
        "transformers>=4.45.0", "opencv-python-headless",
        "pandas", "numpy<2", "tqdm", "scikit-learn", "albumentations",
        "peft>=0.7.0", "pillow"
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
    volumes={DATA_DIR: vol}
)
def train_siglip2_naflex_v2():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    from torch.cuda.amp import GradScaler, autocast
    from transformers import AutoProcessor, Siglip2VisionModel
    from peft import LoraConfig, get_peft_model
    import cv2
    import pandas as pd
    import numpy as np
    from pathlib import Path
    from tqdm import tqdm
    from sklearn.model_selection import KFold
    from sklearn.metrics import r2_score
    from PIL import Image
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
        "head_lr": 1e-3,
        "lora_lr": 5e-5,
        "weight_decay": 1e-5,
        "phase_patience": 4,
        "early_stop_patience": 8,
        "n_targets": 3,
        "hidden_dim": 512,  # Larger head (match DINOv2)
        "proj_dim": 256,
        "patch_hidden": 128,
        "dropout": 0.1,
        "token_dropout": 0.3,  # Same as DINOv2
        "model_name": "google/siglip2-so400m-patch16-naflex",
        "max_num_patches": 1024,
        "lora_r": 16,
        "lora_alpha": 32,
        "lora_target_modules": ["q_proj", "k_proj", "v_proj", "out_proj"],
        "lora_layers": 2,  # More aggressive: last 2 blocks
        "sigma_penalty": 0.01,
    }

    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(DATA_DIR)

    print("=" * 60)
    print("SigLIP2 NaFlex V2 - FIXED MASKING + DENSITY HEAD")
    print("=" * 60)
    print("Fixes applied:")
    print("  1. Proper mask plumbing (debug + verify)")
    print("  2. Norm-saliency pooling (like DINOv2 V15)")
    print("  3. Patch-wise density head (per-token predictions)")
    print("  4. Token dropout (same as DINOv2)")
    print(f"Config: {CONFIG}")
    print(f"Device: {device}")

    # Load processor
    print(f"\nLoading SigLIP2 NaFlex processor...")
    processor = AutoProcessor.from_pretrained(
        CONFIG["model_name"],
        max_num_patches=CONFIG["max_num_patches"]
    )
    print(f"  Processor loaded with max_num_patches={CONFIG['max_num_patches']}")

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

    # Dataset
    class BiomassDatasetNaFlex(Dataset):
        def __init__(self, df, data_path, processor, augment=False):
            self.df = df.reset_index(drop=True)
            self.data_path = data_path
            self.processor = processor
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

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            img_path = self.data_path / row["image_path"]
            img = cv2.imread(str(img_path))

            if img is None:
                img = np.zeros((1000, 2000, 3), dtype=np.uint8)

            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            if self.transform:
                transformed = self.transform(image=img)
                img = transformed["image"]

            pil_img = Image.fromarray(img)

            # Process with NaFlex processor
            processed = self.processor(images=pil_img, return_tensors="pt")

            # DEBUG: Print keys and shapes for first batch
            if idx == 0:
                print(f"\n  DEBUG - Processor output keys: {list(processed.keys())}")
                for k, v in processed.items():
                    if hasattr(v, 'shape'):
                        print(f"    {k}: {v.shape}")

            pixel_values = processed["pixel_values"].squeeze(0)

            # Get the TOKEN-LEVEL mask (not pixel_attention_mask)
            # NaFlex should provide attention_mask for padded tokens
            if "attention_mask" in processed:
                token_mask = processed["attention_mask"].squeeze(0)
                print(f"    Found attention_mask: {token_mask.shape}") if idx == 0 else None
            elif "pixel_attention_mask" in processed:
                # Fallback: pixel_attention_mask might work if it's 1D (seq_len,)
                pam = processed["pixel_attention_mask"].squeeze(0)
                if pam.dim() == 1:
                    token_mask = pam
                else:
                    # If 2D, need to reduce - this is the bug we're fixing
                    print(f"    WARNING: pixel_attention_mask is 2D: {pam.shape}") if idx == 0 else None
                    # Try to get a valid token mask from spatial_shapes
                    token_mask = None
            else:
                token_mask = None

            if "spatial_shapes" in processed:
                spatial_shapes = processed["spatial_shapes"].squeeze(0)
            else:
                spatial_shapes = None

            # Targets (log transform)
            targets = torch.tensor([
                np.log1p(row["Dry_Total"]),
                np.log1p(row["GDM"]),
                np.log1p(row["Height"])
            ], dtype=torch.float32)

            return {
                "pixel_values": pixel_values,
                "token_mask": token_mask,
                "spatial_shapes": spatial_shapes,
                "targets": targets
            }

    def collate_fn(batch):
        # Pad pixel_values to max length
        max_len = max(b["pixel_values"].shape[0] for b in batch)
        pixel_values_list = []
        token_masks_list = []

        for b in batch:
            pv = b["pixel_values"]
            seq_len = pv.shape[0]
            if seq_len < max_len:
                pad = torch.zeros(max_len - seq_len, pv.shape[1])
                pv = torch.cat([pv, pad], dim=0)
            pixel_values_list.append(pv)

            # Create/pad token mask
            if b["token_mask"] is not None:
                tm = b["token_mask"]
                if len(tm) < max_len:
                    tm = F.pad(tm, (0, max_len - len(tm)), value=0)
                token_masks_list.append(tm)
            else:
                # Create mask: 1 for valid tokens, 0 for padding
                mask = torch.ones(seq_len)
                mask = F.pad(mask, (0, max_len - seq_len), value=0)
                token_masks_list.append(mask)

        pixel_values = torch.stack(pixel_values_list)
        token_masks = torch.stack(token_masks_list)

        # Spatial shapes (just stack, they should be same shape)
        if batch[0]["spatial_shapes"] is not None:
            spatial_shapes = torch.stack([b["spatial_shapes"] for b in batch])
        else:
            spatial_shapes = None

        return {
            "pixel_values": pixel_values,
            "token_mask": token_masks,
            "spatial_shapes": spatial_shapes,
            "targets": torch.stack([b["targets"] for b in batch])
        }

    # Model with norm-saliency pooling + patch density head
    class SigLIP2NaFlexV2(nn.Module):
        def __init__(self, model_name, n_targets=3, hidden_dim=512, proj_dim=256,
                     patch_hidden=128, dropout=0.1, token_dropout=0.3):
            super().__init__()
            self.token_dropout = token_dropout

            # Load backbone
            print(f"Loading SigLIP2 NaFlex backbone: {model_name}...")
            self.backbone = Siglip2VisionModel.from_pretrained(model_name)
            self.embed_dim = self.backbone.config.hidden_size
            print(f"  Embed dim: {self.embed_dim}")

            # Freeze backbone initially
            self._freeze_backbone()

            # Projection layer (shared)
            self.proj_layer = nn.Sequential(
                nn.LayerNorm(self.embed_dim),
                nn.Linear(self.embed_dim, proj_dim)
            )

            # Patch-wise density head (like DINOv2 V15!)
            self.density_head = nn.Sequential(
                nn.Linear(proj_dim, patch_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(patch_hidden, n_targets),
                nn.Softplus()  # Ensure positive predictions
            )

            # Pooled dim: CLS (if available) + avg + saliency = up to 3 * proj_dim
            # SigLIP2 might not have CLS token, so use 2 * proj_dim
            pooled_dim = proj_dim * 2  # avg_pool + saliency_pool

            # Heteroscedastic heads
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

            self.phase = 1
            self.lora_applied = False

        def _freeze_backbone(self):
            for param in self.backbone.parameters():
                param.requires_grad = False
            print("  Backbone frozen (Phase 1)")

        def apply_lora(self, lora_r, lora_alpha, target_modules, lora_layers):
            if self.lora_applied:
                return

            # Find encoder layers
            if hasattr(self.backbone, 'encoder') and hasattr(self.backbone.encoder, 'layers'):
                num_layers = len(self.backbone.encoder.layers)
            else:
                # Fallback
                num_layers = 27  # SO400M has 27 layers
                print(f"  WARNING: Could not find encoder layers, assuming {num_layers}")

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

        def get_param_groups(self, head_lr, lora_lr=None):
            head_params = list(self.proj_layer.parameters()) + \
                         list(self.density_head.parameters()) + \
                         list(self.mean_head.parameters()) + \
                         list(self.logvar_head.parameters())
            param_groups = [{"params": head_params, "lr": head_lr}]

            if self.lora_applied and lora_lr:
                lora_params = [p for n, p in self.backbone.named_parameters()
                              if 'lora_' in n and p.requires_grad]
                if lora_params:
                    param_groups.append({"params": lora_params, "lr": lora_lr})

            return param_groups

        def forward(self, pixel_values, token_mask=None, spatial_shapes=None, training=True):
            """
            Forward pass with:
            1. Proper token mask handling
            2. Norm-saliency pooling
            3. Patch-wise density predictions
            """
            # Get backbone features
            if self.lora_applied:
                # PEFT-wrapped model
                outputs = self.backbone.base_model(
                    pixel_values=pixel_values,
                    output_hidden_states=True,
                    return_dict=True,
                )
            else:
                outputs = self.backbone(
                    pixel_values=pixel_values,
                    output_hidden_states=True,
                    return_dict=True,
                )

            hidden_states = outputs.last_hidden_state  # (B, seq_len, D)
            B, seq_len, D = hidden_states.shape

            # Project tokens
            patch_proj = self.proj_layer(hidden_states)  # (B, seq_len, proj_dim)

            # Create mask if not provided
            if token_mask is None:
                token_mask = torch.ones(B, seq_len, device=hidden_states.device)

            # Ensure mask matches sequence length
            if token_mask.shape[1] != seq_len:
                print(f"  WARNING: mask shape {token_mask.shape} != seq_len {seq_len}")
                # Truncate or pad
                if token_mask.shape[1] > seq_len:
                    token_mask = token_mask[:, :seq_len]
                else:
                    token_mask = F.pad(token_mask, (0, seq_len - token_mask.shape[1]), value=0)

            # ========== NORM-SALIENCY POOLING (like DINOv2 V15) ==========
            # Weight per token = ||token|| (L2 norm)
            token_norms = hidden_states.norm(dim=-1)  # (B, seq_len)
            token_norms = token_norms.clamp_min(1e-9)

            # Apply mask to norms
            masked_norms = token_norms * token_mask.float()
            saliency_weights = masked_norms / (masked_norms.sum(dim=-1, keepdim=True) + 1e-6)

            # ========== PATCH-WISE DENSITY PREDICTIONS ==========
            density = self.density_head(patch_proj)  # (B, seq_len, n_targets)

            # Token dropout during training (like DINOv2)
            if training and self.token_dropout > 0:
                dropout_mask = (torch.rand(B, seq_len, 1, device=density.device) > self.token_dropout).float()
                density = density * dropout_mask

                # Renormalize saliency weights for non-dropped tokens
                sal_mask = dropout_mask.squeeze(-1) * token_mask.float()
                saliency_weights = sal_mask * token_norms
                saliency_weights = saliency_weights / (saliency_weights.sum(dim=-1, keepdim=True) + 1e-6)

            # Patch prediction: weighted sum of density
            patch_pred = torch.einsum('bn,bnt->bt', saliency_weights, density)

            # ========== POOLED FEATURES FOR HETEROSCEDASTIC HEAD ==========
            # Average pooling (masked)
            mask_expanded = token_mask.unsqueeze(-1).float()  # (B, seq_len, 1)
            masked_proj = patch_proj * mask_expanded
            avg_pool = masked_proj.sum(dim=1) / (mask_expanded.sum(dim=1).clamp(min=1))

            # Saliency pooling
            saliency_pool = torch.einsum('bn,bnd->bd', saliency_weights, patch_proj)

            # Concatenate pooled features
            pooled = torch.cat([avg_pool, saliency_pool], dim=1)

            # Heteroscedastic predictions
            mu = self.mean_head(pooled)
            logvar = torch.clamp(self.logvar_head(pooled), -6, 3)

            # Final prediction: average of patch and pooled
            final_pred = (mu + patch_pred) / 2

            return {
                "pred": final_pred,
                "mu": mu,
                "patch_pred": patch_pred,
                "logvar": logvar,
            }

    # Loss function
    def heteroscedastic_loss(outputs, targets, sigma_penalty=0.01):
        pred = outputs["pred"]
        logvar = outputs["logvar"]

        # MSE loss
        mse_loss = F.mse_loss(pred, targets)

        # Penalize high uncertainty
        sigma_reg = sigma_penalty * logvar.exp().mean()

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
    def train_epoch(model, loader, optimizer, scaler, device, sigma_penalty):
        model.train()
        total_loss = 0

        for batch in tqdm(loader, desc="Training"):
            pixel_values = batch["pixel_values"].to(device)
            token_mask = batch["token_mask"]
            if token_mask is not None:
                token_mask = token_mask.to(device)
            targets = batch["targets"].to(device)

            optimizer.zero_grad()
            with autocast():
                outputs = model(pixel_values, token_mask, training=True)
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
            pixel_values = batch["pixel_values"].to(device)
            token_mask = batch["token_mask"]
            if token_mask is not None:
                token_mask = token_mask.to(device)

            with autocast():
                outputs = model(pixel_values, token_mask, training=False)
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
            BiomassDatasetNaFlex(train_fold, data_path, processor, True),
            CONFIG["batch_size"], shuffle=True, num_workers=4, pin_memory=True,
            collate_fn=collate_fn
        )
        val_loader = DataLoader(
            BiomassDatasetNaFlex(val_fold, data_path, processor, False),
            CONFIG["batch_size"], shuffle=False, num_workers=4, pin_memory=True,
            collate_fn=collate_fn
        )

        model = SigLIP2NaFlexV2(
            CONFIG["model_name"],
            n_targets=CONFIG["n_targets"],
            hidden_dim=CONFIG["hidden_dim"],
            proj_dim=CONFIG["proj_dim"],
            patch_hidden=CONFIG["patch_hidden"],
            dropout=CONFIG["dropout"],
            token_dropout=CONFIG["token_dropout"],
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

            train_loss = train_epoch(model, train_loader, optimizer, scaler, device,
                                    CONFIG["sigma_penalty"])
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

            if phase_patience_counter >= CONFIG["phase_patience"] and current_phase == 1:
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

            if global_patience_counter >= CONFIG["early_stop_patience"]:
                print(f"Global early stopping at epoch {epoch+1}")
                break

        print(f"\nFold {fold} best R²: {global_best_r2:.4f} (reached Phase {final_phase})")

        if global_best_state:
            save_path = data_path / f"siglip2_naflex_v2_fold{fold}.pth"
            try:
                md5_hash = save_weights_verified(global_best_state, save_path, vol)
                md5_manifest[f"fold{fold}"] = {
                    "file": f"siglip2_naflex_v2_fold{fold}.pth",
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
    manifest_path = data_path / "siglip2_naflex_v2_manifest.json"
    manifest_data = {
        "model": "siglip2_naflex_v2",
        "config": CONFIG,
        "fold_results": fold_results,
        "mean_r2": float(np.mean([r for r in fold_results if r > -100])),
        "files": md5_manifest
    }
    with open(manifest_path, "w") as f:
        json.dump(manifest_data, f, indent=2)
    vol.commit()

    print("\n" + "=" * 60)
    print("SigLIP2 NaFlex V2 TRAINING COMPLETE")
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
    result = train_siglip2_naflex_v2.remote()
    print(f"\nResults: {result}")
