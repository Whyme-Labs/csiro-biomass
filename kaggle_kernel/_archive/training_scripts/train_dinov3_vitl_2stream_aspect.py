"""
DINOv3 ViT-L 2-Stream with Native Aspect Ratio
===============================================
Key insight: Use DINOv3's RoPE to handle non-square crops that preserve
the original aspect ratio of each region.

Architecture:
- 2 streams: left (0-1100) and right (900-2000) with 200px overlap
- Each stream: 1100×1000 crop → 704×640 (1.1:1 aspect ratio preserved)
- 44×40 = 1760 patches per stream, 3520 total (similar to 3-stream)
- Variance-weighted fusion like V17

Advantages over 3-stream squares:
- Preserves aspect ratio (no squashing)
- Overlapping region captures transition zone
- RoPE handles non-square naturally

References:
- DINOv3: https://huggingface.co/docs/transformers/main/model_doc/dinov3
"""

import modal
import os

app = modal.App("dinov3-vitl-2stream-aspect")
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
    timeout=21600,
    volumes={DATA_DIR: vol},
    secrets=[hf_secret]
)
def train_dinov3_2stream_aspect():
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
    import re
    import warnings
    import os
    warnings.filterwarnings("ignore")

    from huggingface_hub import login
    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        login(token=hf_token)
        print("Logged in to HuggingFace")

    # CONFIG - 2-stream with native aspect ratio
    CONFIG = {
        "seed": 42,
        "n_folds": 5,
        "epochs": 15,
        "batch_size": 3,  # Can fit slightly more with 2 streams
        "backbone_lr": 5e-6,
        "head_lr": 1e-3,
        "weight_decay": 1e-5,
        # Non-square crops: 704×640 (44×40 patches each)
        "img_width": 704,   # 44 * 16 = 704
        "img_height": 640,  # 40 * 16 = 640
        # Crop regions (with overlap)
        "left_crop_end": 1100,    # Left: 0-1100
        "right_crop_start": 900,  # Right: 900-2000
        "patience": 10,
        "n_targets": 3,
        "hidden_dim": 512,
        "proj_dim": 256,
        "patch_hidden": 128,
        "dropout": 0.1,
        "token_dropout": 0.3,
        "unfreeze_layers": 2,
        "sigma_penalty": 0.01,
        "num_register_tokens": 4,
    }

    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(DATA_DIR)

    print("=" * 60)
    print("DINOv3 ViT-L 2-STREAM NATIVE ASPECT RATIO")
    print("=" * 60)
    print("Key insight:")
    print("  - Use DINOv3 RoPE for non-square crops")
    print("  - Preserve ~1.1:1 aspect ratio (not squashed to squares)")
    print(f"  - Each stream: {CONFIG['img_width']}×{CONFIG['img_height']}")
    patches_w = CONFIG['img_width'] // 16
    patches_h = CONFIG['img_height'] // 16
    print(f"  - Patches per stream: {patches_w}×{patches_h} = {patches_w * patches_h}")
    print(f"  - Total patches: {2 * patches_w * patches_h}")
    print(f"  - Left crop: 0-{CONFIG['left_crop_end']}")
    print(f"  - Right crop: {CONFIG['right_crop_start']}-2000")
    print(f"  - Overlap: {CONFIG['left_crop_end'] - CONFIG['right_crop_start']}px")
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

    class DINOv3TwoStreamAspect(nn.Module):
        """DINOv3 ViT-L 2-stream with native aspect ratio support."""

        def __init__(self, n_targets=3, hidden_dim=512, proj_dim=256,
                     patch_hidden=128, dropout=0.1, unfreeze_layers=2,
                     num_register_tokens=4):
            super().__init__()

            self.n_targets = n_targets
            self.num_register_tokens = num_register_tokens
            self.tokens_to_skip = 1 + num_register_tokens

            print("Loading DINOv3 ViT-L backbone...")
            self.backbone = AutoModel.from_pretrained(
                "facebook/dinov3-vitl16-pretrain-lvd1689m",
                torch_dtype=torch.float32,
            )
            self.embed_dim = self.backbone.config.hidden_size
            print(f"  Embed dim: {self.embed_dim}")

            # Freeze all layers first
            for param in self.backbone.parameters():
                param.requires_grad = False

            # Unfreeze last N layers
            layer_indices = set()
            for name, _ in self.backbone.named_parameters():
                match = re.search(r'layers?\.(\d+)', name)
                if match:
                    layer_indices.add(int(match.group(1)))

            if layer_indices:
                max_layer = max(layer_indices)
                layers_to_unfreeze = list(range(max_layer - unfreeze_layers + 1, max_layer + 1))
                print(f"  Unfreezing layers: {layers_to_unfreeze} (of {max_layer + 1} total)")
                for name, param in self.backbone.named_parameters():
                    for layer_idx in layers_to_unfreeze:
                        if f'layers.{layer_idx}' in name or f'layer.{layer_idx}' in name:
                            param.requires_grad = True
                            break

            # Unfreeze final norms
            for name, param in self.backbone.named_parameters():
                if 'norm' in name.lower() and 'layers' not in name.lower():
                    param.requires_grad = True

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

        def _extract_features(self, pixel_values):
            """Extract features for one stream."""
            outputs = self.backbone(pixel_values=pixel_values)
            hidden_states = outputs.last_hidden_state

            cls_token = hidden_states[:, 0]
            patch_tokens = hidden_states[:, self.tokens_to_skip:]

            # Norm-based saliency
            patch_norms = patch_tokens.norm(dim=-1).clamp_min(1e-9)
            saliency_weights = patch_norms / patch_norms.sum(dim=-1, keepdim=True)

            # Project
            patch_proj = self.proj_layer(patch_tokens)
            cls_proj = self.proj_layer(cls_token)

            # Pooling
            avg_pool = patch_proj.mean(dim=1)
            saliency_pool = torch.einsum('bn,bnd->bd', saliency_weights, patch_proj)
            pooled = torch.cat([cls_proj, avg_pool, saliency_pool], dim=1)

            return pooled, patch_proj, saliency_weights

        def forward(self, left_img, right_img):
            """Forward pass for left and right streams."""
            # Extract features
            pooled_left, patches_left, saliency_left = self._extract_features(left_img)
            pooled_right, patches_right, saliency_right = self._extract_features(right_img)

            # Per-patch density
            density_left = self.density_head(patches_left)
            density_right = self.density_head(patches_right)

            # Saliency-weighted patch predictions
            patch_pred_left = torch.einsum('bn,bnt->bt', saliency_left, density_left)
            patch_pred_right = torch.einsum('bn,bnt->bt', saliency_right, density_right)

            # Heteroscedastic predictions
            mu_left = self.mean_head(pooled_left)
            mu_right = self.mean_head(pooled_right)

            logvar_left = torch.clamp(self.logvar_head(pooled_left), -6, 3)
            logvar_right = torch.clamp(self.logvar_head(pooled_right), -6, 3)

            # Variance-weighted fusion
            w_left = torch.exp(-logvar_left)
            w_right = torch.exp(-logvar_right)
            w_sum = w_left + w_right + 1e-6

            mu_fused = (w_left * mu_left + w_right * mu_right) / w_sum
            patch_fused = (w_left * patch_pred_left + w_right * patch_pred_right) / w_sum

            # Final prediction
            pred = (mu_fused + patch_fused) / 2

            return pred, mu_fused, logvar_left, logvar_right, patch_fused

    class BiomassDataset2StreamAspect(Dataset):
        """Dataset for 2-stream with preserved aspect ratio."""

        def __init__(self, df, data_path, img_width, img_height,
                     left_crop_end, right_crop_start, augment=False):
            self.df = df.reset_index(drop=True)
            self.data_path = Path(data_path)
            self.img_width = img_width
            self.img_height = img_height
            self.left_crop_end = left_crop_end
            self.right_crop_start = right_crop_start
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

            img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
            H, W = img.shape[:2]

            if W >= 2 * H:  # Panoramic
                # Left crop: 0 to left_crop_end
                left_end = min(self.left_crop_end, W)
                left_crop = img[:, :left_end, :]

                # Right crop: right_crop_start to end
                right_start = max(0, W - (W - self.right_crop_start))
                right_crop = img[:, right_start:, :]
            else:
                # Non-panoramic: use same image for both
                left_crop = img
                right_crop = img

            # Resize preserving aspect ratio to target size
            left_resized = cv2.resize(left_crop, (self.img_width, self.img_height))
            right_resized = cv2.resize(right_crop, (self.img_width, self.img_height))

            # Augmentation (same for both to maintain consistency)
            if self.transform:
                seed = np.random.randint(0, 2**32)
                np.random.seed(seed)
                left_resized = self.transform(image=left_resized)["image"]
                np.random.seed(seed)
                right_resized = self.transform(image=right_resized)["image"]

            # Normalize
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])

            left_norm = (left_resized.astype(np.float32) / 255.0 - mean) / std
            right_norm = (right_resized.astype(np.float32) / 255.0 - mean) / std

            # To tensor
            left_t = torch.from_numpy(left_norm.transpose(2, 0, 1)).float()
            right_t = torch.from_numpy(right_norm.transpose(2, 0, 1)).float()

            targets = torch.tensor([
                row["Dry_Clover_g"],
                row["Dry_Dead_g"],
                row["Dry_Green_g"]
            ], dtype=torch.float32)

            return left_t, right_t, targets

    def collate_fn(batch):
        left_imgs = torch.stack([x[0] for x in batch])
        right_imgs = torch.stack([x[1] for x in batch])
        targets = torch.stack([x[2] for x in batch])
        return left_imgs, right_imgs, targets

    def heteroscedastic_loss(mu, logvar_left, logvar_right, targets, sigma_penalty=0.01):
        """Combined heteroscedastic loss."""
        # Use average logvar for loss
        logvar = (logvar_left + logvar_right) / 2
        precision = torch.exp(-logvar)
        loss = 0.5 * precision * (mu - targets) ** 2 + 0.5 * logvar
        loss = loss.mean()

        sigma = torch.exp(0.5 * logvar)
        loss = loss + sigma_penalty * sigma.mean()

        return loss

    def train_epoch(model, loader, optimizer, scaler, device, sigma_penalty):
        model.train()
        total_loss = 0

        for batch in tqdm(loader, desc="Training"):
            left_imgs, right_imgs, targets = batch
            left_imgs = left_imgs.to(device)
            right_imgs = right_imgs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()

            with autocast():
                pred, mu, logvar_l, logvar_r, _ = model(left_imgs, right_imgs)
                loss = heteroscedastic_loss(mu, logvar_l, logvar_r, targets, sigma_penalty)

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
            left_imgs, right_imgs, targets = batch
            left_imgs = left_imgs.to(device)
            right_imgs = right_imgs.to(device)

            with autocast():
                pred, _, _, _, _ = model(left_imgs, right_imgs)

            all_preds.append(pred.cpu())
            all_targets.append(targets)

        preds = torch.cat(all_preds).numpy()
        targets = torch.cat(all_targets).numpy()
        preds = np.clip(preds, 0, None)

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
            BiomassDataset2StreamAspect(
                train_fold, data_path, CONFIG["img_width"], CONFIG["img_height"],
                CONFIG["left_crop_end"], CONFIG["right_crop_start"], True
            ),
            CONFIG["batch_size"], shuffle=True, num_workers=4, pin_memory=True,
            collate_fn=collate_fn
        )
        val_loader = DataLoader(
            BiomassDataset2StreamAspect(
                val_fold, data_path, CONFIG["img_width"], CONFIG["img_height"],
                CONFIG["left_crop_end"], CONFIG["right_crop_start"], False
            ),
            CONFIG["batch_size"], shuffle=False, num_workers=4, pin_memory=True,
            collate_fn=collate_fn
        )

        model = DINOv3TwoStreamAspect(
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
            save_path = data_path / f"dinov3_vitl_2stream_aspect_fold{fold}.pth"
            try:
                md5_hash = save_weights_verified(best_state, save_path, vol)
                md5_manifest[f"fold{fold}"] = {
                    "file": f"dinov3_vitl_2stream_aspect_fold{fold}.pth",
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
    manifest_path = data_path / "dinov3_vitl_2stream_aspect_manifest.json"
    manifest_data = {
        "model": "DINOv3 ViT-L 2-Stream Aspect Ratio",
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
    result = train_dinov3_2stream_aspect.remote()
    print(f"\nResults: {result}")
