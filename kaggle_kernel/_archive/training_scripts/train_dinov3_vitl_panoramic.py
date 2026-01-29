"""
DINOv3 ViT-L Full Panoramic - Native Non-Square Input
======================================================
Key insight: DINOv3 uses RoPE (Rotary Position Embeddings) which natively
supports non-square inputs! We can feed the FULL 2:1 panoramic image directly
without cropping to 3 square patches.

Advantages over 3-stream:
1. No information loss from cropping
2. Full spatial context preserved (transition zones intact)
3. Simpler architecture (no stream fusion, no variance weighting)
4. RoPE handles aspect ratio naturally via axial coordinates

Architecture:
- Input: 1280×640 (80×40 patches = 3200 patches, similar to 3-stream total)
- Shared DINOv3 ViT-L backbone (300M params)
- Dense feature prediction with saliency-weighted pooling
- 5-fold ensemble

References:
- HuggingFace: https://huggingface.co/docs/transformers/main/model_doc/dinov3
- Paper: https://arxiv.org/abs/2508.10104
"""

import modal
import os

app = modal.App("dinov3-vitl-panoramic")
vol = modal.Volume.from_name("biomass-data", create_if_missing=True)
DATA_DIR = "/data"

hf_secret = modal.Secret.from_name("huggingface-secret")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1-mesa-glx", "libglib2.0-0", "git")
    .pip_install(
        "torch==2.5.0", "torchvision",
        extra_options="--index-url https://download.pytorch.org/whl/cu121"
    )
    .pip_install(
        "accelerate", "transformers>=4.56.0", "opencv-python-headless",
        "pandas", "numpy<2", "tqdm", "scikit-learn", "albumentations",
        "safetensors", "huggingface_hub"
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
        loaded = torch.load(temp_path, map_location="cpu")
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
    timeout=21600,  # 6 hours
    volumes={DATA_DIR: vol},
    secrets=[hf_secret]
)
def train_dinov3_vitl_panoramic():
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
    from transformers import AutoModel
    import albumentations as A
    import gc
    import json
    import warnings
    import os
    warnings.filterwarnings("ignore")

    # Login to HuggingFace
    from huggingface_hub import login
    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        login(token=hf_token)
        print("Logged in to HuggingFace")

    # CONFIG - Full panoramic with DINOv3's native non-square support
    CONFIG = {
        "seed": 42,
        "n_folds": 5,
        "epochs": 15,
        "batch_size": 2,  # Larger image = smaller batch
        "backbone_lr": 5e-6,  # Conservative for DINOv3
        "head_lr": 1e-3,
        "weight_decay": 1e-5,
        # Full panoramic: 1280×640 (2:1 aspect ratio, divisible by 16)
        # 80×40 = 3200 patches (similar to 3-stream's ~3888)
        "img_width": 1280,
        "img_height": 640,
        "patience": 10,
        "n_targets": 3,
        "hidden_dim": 512,
        "proj_dim": 256,
        "patch_hidden": 128,
        "dropout": 0.1,
        "token_dropout": 0.3,
        "unfreeze_layers": 2,  # Conservative fine-tuning
        "sigma_penalty": 0.01,
        "num_register_tokens": 4,
    }

    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(DATA_DIR)

    print("=" * 60)
    print("DINOv3 ViT-L FULL PANORAMIC (Native Non-Square)")
    print("=" * 60)
    print("Key insight:")
    print("  - DINOv3 uses RoPE which natively supports non-square inputs!")
    print("  - No cropping needed - feed the FULL panoramic image")
    print(f"  - Input: {CONFIG['img_width']}×{CONFIG['img_height']} (2:1 ratio)")
    patches_w = CONFIG['img_width'] // 16
    patches_h = CONFIG['img_height'] // 16
    print(f"  - Patches: {patches_w}×{patches_h} = {patches_w * patches_h}")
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

    class DINOv3Panoramic(nn.Module):
        """DINOv3 ViT-L with full panoramic input (native non-square via RoPE)."""

        def __init__(self, n_targets=3, hidden_dim=512, proj_dim=256,
                     patch_hidden=128, dropout=0.1, unfreeze_layers=2,
                     num_register_tokens=4):
            super().__init__()

            self.n_targets = n_targets
            self.num_register_tokens = num_register_tokens
            self.tokens_to_skip = 1 + num_register_tokens  # CLS + registers

            # Load DINOv3 ViT-L backbone
            print("Loading DINOv3 ViT-L backbone...")
            self.backbone = AutoModel.from_pretrained(
                "facebook/dinov3-vitl16-pretrain-lvd1689m",
                torch_dtype=torch.float32
            )
            self.embed_dim = self.backbone.config.hidden_size
            print(f"  Embed dim: {self.embed_dim}")
            print(f"  Register tokens: {num_register_tokens}")

            # Freeze all layers first
            for param in self.backbone.parameters():
                param.requires_grad = False

            # Find and unfreeze last N layers
            # DINOv3 structure: backbone.encoder.layers[i]
            import re
            if hasattr(self.backbone, 'encoder') and hasattr(self.backbone.encoder, 'layers'):
                num_layers = len(self.backbone.encoder.layers)
                layers_to_unfreeze = list(range(num_layers - unfreeze_layers, num_layers))
                print(f"  Unfreezing encoder layers: {layers_to_unfreeze} (of {num_layers} total)")
                for layer_idx in layers_to_unfreeze:
                    for param in self.backbone.encoder.layers[layer_idx].parameters():
                        param.requires_grad = True
            else:
                # Fallback: unfreeze by parameter name pattern
                print(f"  Using fallback unfreezing (last {unfreeze_layers} layers by name)")
                layer_indices = set()
                for name, _ in self.backbone.named_parameters():
                    match = re.search(r'layers?\.(\d+)', name)
                    if match:
                        layer_indices.add(int(match.group(1)))
                if layer_indices:
                    max_layer = max(layer_indices)
                    layers_to_unfreeze = list(range(max_layer - unfreeze_layers + 1, max_layer + 1))
                    print(f"  Found layers: {sorted(layer_indices)}, unfreezing: {layers_to_unfreeze}")
                    for name, param in self.backbone.named_parameters():
                        for layer_idx in layers_to_unfreeze:
                            if f'layers.{layer_idx}' in name or f'layer.{layer_idx}' in name:
                                param.requires_grad = True
                                break

            # Unfreeze final layernorm
            for name, param in self.backbone.named_parameters():
                if 'norm' in name.lower() and 'layers' not in name.lower() and 'encoder' not in name.lower():
                    param.requires_grad = True
                    print(f"  Unfreezing: {name}")

            # Also unfreeze encoder's final norm if it exists
            for name, param in self.backbone.named_parameters():
                if 'layernorm' in name.lower() or 'norm' in name.lower():
                    if 'encoder' in name.lower() and 'layers' not in name.lower():
                        param.requires_grad = True
                        print(f"  Unfreezing: {name}")

            # Projection layer
            self.proj_layer = nn.Sequential(
                nn.LayerNorm(self.embed_dim),
                nn.Linear(self.embed_dim, proj_dim)
            )

            # Per-patch density head
            self.density_head = nn.Sequential(
                nn.Linear(proj_dim, patch_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(patch_hidden, n_targets),
                nn.Softplus()  # Ensure non-negative
            )

            # Pooled features: CLS + avg + saliency = 3 * proj_dim
            pooled_dim = proj_dim * 3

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

        def forward(self, pixel_values):
            """Forward pass with full panoramic image."""
            # DINOv3 backbone - handles non-square input natively via RoPE!
            outputs = self.backbone(pixel_values=pixel_values)
            hidden_states = outputs.last_hidden_state

            # Extract CLS token and patch tokens (skip register tokens)
            cls_token = hidden_states[:, 0]
            patch_tokens = hidden_states[:, self.tokens_to_skip:]

            # Norm-based saliency
            patch_norms = patch_tokens.norm(dim=-1)
            patch_norms = patch_norms.clamp_min(1e-9)
            saliency_weights = patch_norms / patch_norms.sum(dim=-1, keepdim=True)

            # Project
            patch_proj = self.proj_layer(patch_tokens)
            cls_proj = self.proj_layer(cls_token)

            # Per-patch density prediction
            density = self.density_head(patch_proj)

            # Saliency-weighted patch prediction
            patch_pred = torch.einsum('bn,bnt->bt', saliency_weights, density)

            # Pooling for heteroscedastic head
            avg_pool = patch_proj.mean(dim=1)
            saliency_pool = torch.einsum('bn,bnd->bd', saliency_weights, patch_proj)
            pooled = torch.cat([cls_proj, avg_pool, saliency_pool], dim=1)

            # Heteroscedastic prediction
            mu = self.mean_head(pooled)
            logvar = torch.clamp(self.logvar_head(pooled), -6, 3)

            # Final prediction
            pred = (mu + patch_pred) / 2

            return pred, mu, logvar, patch_pred

    class BiomassDatasetPanoramic(Dataset):
        """Dataset for full panoramic images (no cropping!)."""

        def __init__(self, df, data_path, img_width, img_height, augment=False):
            self.df = df.reset_index(drop=True)
            self.data_path = Path(data_path)
            self.img_width = img_width
            self.img_height = img_height
            self.augment = augment

            if augment:
                self.transform = A.Compose([
                    A.HorizontalFlip(p=0.5),
                    A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05, p=0.5),
                    A.GaussianBlur(blur_limit=(3, 5), p=0.1),
                ])
            else:
                self.transform = None

        def __len__(self):
            return len(self.df)

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            img_path = self.data_path / row["image_path"]

            # Load image
            img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
            H, W = img.shape[:2]

            # Handle non-panoramic images (W < 2*H)
            # For these, we'll resize to maintain aspect ratio and pad if needed
            if W >= 2 * H:
                # Panoramic - just resize to target
                img_resized = cv2.resize(img, (self.img_width, self.img_height))
            else:
                # Non-panoramic - center in panoramic frame with padding
                # Scale to fit height, then pad width
                scale = self.img_height / H
                new_w = int(W * scale)
                new_h = self.img_height

                if new_w > self.img_width:
                    # Too wide, scale by width instead
                    scale = self.img_width / W
                    new_w = self.img_width
                    new_h = int(H * scale)

                img_scaled = cv2.resize(img, (new_w, new_h))

                # Create panoramic canvas and center the image
                img_resized = np.zeros((self.img_height, self.img_width, 3), dtype=np.uint8)
                pad_top = (self.img_height - new_h) // 2
                pad_left = (self.img_width - new_w) // 2
                img_resized[pad_top:pad_top + new_h, pad_left:pad_left + new_w] = img_scaled

            # Augmentation
            if self.transform:
                transformed = self.transform(image=img_resized)
                img_resized = transformed["image"]

            # Normalize (ImageNet stats)
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            img_norm = (img_resized.astype(np.float32) / 255.0 - mean) / std

            # To tensor (C, H, W)
            img_t = torch.from_numpy(img_norm.transpose(2, 0, 1)).float()

            # Targets
            targets = torch.tensor([
                row["Dry_Clover_g"],
                row["Dry_Dead_g"],
                row["Dry_Green_g"]
            ], dtype=torch.float32)

            return img_t, targets

    def heteroscedastic_loss(mu, logvar, targets, sigma_penalty=0.01):
        """Heteroscedastic loss with uncertainty."""
        precision = torch.exp(-logvar)
        loss = 0.5 * precision * (mu - targets) ** 2 + 0.5 * logvar
        loss = loss.mean()

        # Sigma penalty
        sigma = torch.exp(0.5 * logvar)
        loss = loss + sigma_penalty * sigma.mean()

        return loss

    def train_epoch(model, loader, optimizer, scaler, device, sigma_penalty):
        model.train()
        total_loss = 0

        for batch in tqdm(loader, desc="Training"):
            imgs, targets = batch
            imgs = imgs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()

            with autocast():
                pred, mu, logvar, patch_pred = model(imgs)
                loss = heteroscedastic_loss(mu, logvar, targets, sigma_penalty)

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
            imgs, targets = batch
            imgs = imgs.to(device)

            with autocast():
                pred, _, _, _ = model(imgs)

            all_preds.append(pred.cpu())
            all_targets.append(targets)

        preds = torch.cat(all_preds).numpy()
        targets = torch.cat(all_targets).numpy()

        # Clip to non-negative
        preds = np.clip(preds, 0, None)

        # Per-target R²
        r2_scores = {}
        target_names = ["Clover", "Dead", "Green"]
        for i, name in enumerate(target_names):
            r2_scores[name] = r2_score(targets[:, i], preds[:, i])

        overall_r2 = r2_score(targets.flatten(), preds.flatten())

        return overall_r2, r2_scores

    # Training loop
    kfold = KFold(n_splits=CONFIG["n_folds"], shuffle=True, random_state=CONFIG["seed"])
    fold_results = []
    md5_manifest = {}

    for fold, (train_idx, val_idx) in enumerate(kfold.split(train_df)):
        print(f"\n{'='*60}\nFOLD {fold}\n{'='*60}")
        train_fold = train_df.iloc[train_idx]
        val_fold = train_df.iloc[val_idx]

        train_loader = DataLoader(
            BiomassDatasetPanoramic(train_fold, data_path, CONFIG["img_width"], CONFIG["img_height"], True),
            CONFIG["batch_size"], shuffle=True, num_workers=4, pin_memory=True
        )
        val_loader = DataLoader(
            BiomassDatasetPanoramic(val_fold, data_path, CONFIG["img_width"], CONFIG["img_height"], False),
            CONFIG["batch_size"], shuffle=False, num_workers=4, pin_memory=True
        )

        model = DINOv3Panoramic(
            n_targets=CONFIG["n_targets"],
            hidden_dim=CONFIG["hidden_dim"],
            proj_dim=CONFIG["proj_dim"],
            patch_hidden=CONFIG["patch_hidden"],
            dropout=CONFIG["dropout"],
            unfreeze_layers=CONFIG["unfreeze_layers"],
            num_register_tokens=CONFIG["num_register_tokens"]
        ).to(device)

        optimizer = torch.optim.AdamW(
            model.get_param_groups(CONFIG["backbone_lr"], CONFIG["head_lr"]),
            weight_decay=CONFIG["weight_decay"]
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, CONFIG["epochs"], eta_min=1e-7)
        scaler = GradScaler()

        best_r2, best_state, patience_counter = -float("inf"), None, 0

        for epoch in range(CONFIG["epochs"]):
            print(f"\nEpoch {epoch+1}/{CONFIG['epochs']}")
            train_loss = train_epoch(model, train_loader, optimizer, scaler, device,
                                     CONFIG["sigma_penalty"])
            val_r2, val_details = validate(model, val_loader, device)
            scheduler.step()

            print(f"Train Loss: {train_loss:.4f}, Val R²: {val_r2:.4f}")
            print(f"  Details: {val_details}")

            if val_r2 > best_r2:
                best_r2 = val_r2
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
                print(f"  -> New best R²: {best_r2:.4f}")
            else:
                patience_counter += 1
                if patience_counter >= CONFIG["patience"]:
                    print(f"Early stopping at epoch {epoch+1}")
                    break

        if best_state:
            save_path = data_path / f"dinov3_vitl_panoramic_fold{fold}.pth"
            try:
                md5_hash = save_weights_verified(best_state, save_path, vol)
                md5_manifest[f"fold{fold}"] = {
                    "file": f"dinov3_vitl_panoramic_fold{fold}.pth",
                    "md5": md5_hash,
                    "r2": float(best_r2)
                }
                print(f"Fold {fold}: R²={best_r2:.4f}, MD5={md5_hash}")
                fold_results.append(best_r2)
            except Exception as e:
                print(f"Fold {fold} save FAILED: {e}")
                fold_results.append(-999)

        del model, optimizer, scheduler
        gc.collect()
        torch.cuda.empty_cache()

    # Save manifest
    manifest_path = data_path / "dinov3_vitl_panoramic_manifest.json"
    manifest_data = {
        "model": "DINOv3 ViT-L Full Panoramic",
        "config": CONFIG,
        "fold_results": fold_results,
        "mean_r2": float(np.mean([r for r in fold_results if r > -100])),
        "files": md5_manifest
    }
    with open(manifest_path, "w") as f:
        json.dump(manifest_data, f, indent=2)
    vol.commit()

    print("\n" + "=" * 60 + "\nTRAINING COMPLETE\n" + "=" * 60)
    print(f"Fold R²: {fold_results}")
    print(f"Mean R²: {manifest_data['mean_r2']:.4f}")

    return manifest_data


@app.local_entrypoint()
def main():
    result = train_dinov3_vitl_panoramic.remote()
    print(f"\nResults: {result}")
