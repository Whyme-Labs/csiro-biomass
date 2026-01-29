"""
DINOv3 2-Stream V14e - Manual Preprocessing
============================================
Fixes from V14d:
- BYPASS AutoImageProcessor (was resizing to 224x224!)
- Manual normalization with ImageNet mean/std
- Proper 512x512 input (32x32 = 1024 patches)

The AutoImageProcessor default size is 224x224, which was silently
downscaling our images and giving us only 14x14=196 patches!
"""

import modal
import os

app = modal.App("dinov3-v14e-manual")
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
def train_dinov3_v14e_manual():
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

    # FIXED CONFIG - Manual preprocessing, no AutoImageProcessor
    CONFIG = {
        "seed": 42,
        "n_folds": 5,
        "epochs": 15,
        "batch_size": 4,
        "backbone_lr": 5e-6,  # Conservative for 840M model
        "head_lr": 1e-3,
        "weight_decay": 1e-6,
        "img_size": 512,  # Divisible by 16 (patch size)
        "patience": 10,
        "n_targets": 3,
        "hidden_dim": 512,
        "dropout": 0.1,
        "unfreeze_layers": 2,  # Conservative for 840M model
        "model_name": "facebook/dinov3-vith16plus-pretrain-lvd1689m",
    }

    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(DATA_DIR)

    print("=" * 60)
    print("DINOv3 2-STREAM V14e - MANUAL PREPROCESSING")
    print("=" * 60)
    print("KEY FIX: Bypass AutoImageProcessor (was resizing to 224x224!)")
    print("Now using manual normalization at 512x512")
    print(f"Config: {CONFIG}")
    print(f"Device: {device}")

    # Verify patch count
    img_size = CONFIG["img_size"]
    patch_size = 16
    num_patches = (img_size // patch_size) ** 2
    print(f"Patch grid: {img_size // patch_size}x{img_size // patch_size} = {num_patches} patches")
    print(f"Compare: DINOv2-L @ 518 has 37x37 = 1369 patches")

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

    class DINOv3SimpleRegressor(nn.Module):
        """DINOv3 with simple head - NO view gating."""
        def __init__(self, model_name, n_targets=3, hidden_dim=512, dropout=0.1, unfreeze_layers=2):
            super().__init__()
            print(f"Loading DINOv3 from {model_name}...")

            self.backbone = AutoModel.from_pretrained(
                model_name,
                torch_dtype=torch.float32,
            )
            self.embed_dim = self.backbone.config.hidden_size
            print(f"DINOv3 embed_dim: {self.embed_dim}")

            # Freeze all layers first
            for param in self.backbone.parameters():
                param.requires_grad = False

            # Unfreeze last N layers
            if hasattr(self.backbone, 'layers'):
                num_layers = len(self.backbone.layers)
                layers_to_unfreeze = list(range(num_layers - unfreeze_layers, num_layers))
                print(f"Unfreezing layers: {layers_to_unfreeze} (of {num_layers} total)")
                for layer_idx in layers_to_unfreeze:
                    for param in self.backbone.layers[layer_idx].parameters():
                        param.requires_grad = True
            else:
                # Fallback: unfreeze by parameter name
                print(f"Using fallback unfreezing (last {unfreeze_layers} blocks)")
                import re
                layer_indices = set()
                for name, _ in self.backbone.named_parameters():
                    match = re.search(r'layers?\.(\d+)', name)
                    if match:
                        layer_indices.add(int(match.group(1)))
                if layer_indices:
                    max_layer = max(layer_indices)
                    layers_to_unfreeze = list(range(max_layer - unfreeze_layers + 1, max_layer + 1))
                    print(f"Unfreezing layers: {layers_to_unfreeze}")
                    for name, param in self.backbone.named_parameters():
                        for layer_idx in layers_to_unfreeze:
                            if f'layers.{layer_idx}' in name or f'layer.{layer_idx}' in name:
                                param.requires_grad = True
                                break

            # Unfreeze final layernorm
            for name, param in self.backbone.named_parameters():
                if 'norm' in name.lower() and 'layers' not in name.lower():
                    param.requires_grad = True

            # Count trainable params
            trainable = sum(p.numel() for p in self.backbone.parameters() if p.requires_grad)
            total = sum(p.numel() for p in self.backbone.parameters())
            print(f"Trainable backbone params: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")

            # Pooled dim: CLS + avg + max = 3 * embed_dim (per stream)
            # Combined: 2 streams = 6 * embed_dim
            pooled_dim = self.embed_dim * 3
            combined_dim = pooled_dim * 2

            # Simple head (matching V7 - NO view gating)
            self.head = nn.Sequential(
                nn.Linear(combined_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_targets),
            )

        def get_param_groups(self, backbone_lr, head_lr):
            backbone_params = [p for n, p in self.named_parameters() if p.requires_grad and "backbone" in n]
            head_params = [p for n, p in self.named_parameters() if p.requires_grad and "backbone" not in n]
            return [
                {"params": backbone_params, "lr": backbone_lr},
                {"params": head_params, "lr": head_lr}
            ]

        def _pool_tokens(self, pixel_values):
            """Extract and pool features from DINOv3."""
            outputs = self.backbone(pixel_values=pixel_values)
            hidden_states = outputs.last_hidden_state

            cls_token = hidden_states[:, 0]
            patch_tokens = hidden_states[:, 5:]  # Skip CLS + 4 register tokens

            avg_pool = patch_tokens.mean(dim=1)
            max_pool = patch_tokens.max(dim=1)[0]

            return torch.cat([cls_token, avg_pool, max_pool], dim=1)

        def forward(self, x_left, x_right):
            emb_left = self._pool_tokens(x_left)
            emb_right = self._pool_tokens(x_right)

            combined = torch.cat([emb_left, emb_right], dim=1)
            return self.head(combined)

    class BiomassDatasetManual(Dataset):
        """Dataset with MANUAL preprocessing - no AutoImageProcessor!"""
        def __init__(self, df, data_dir, img_size=512, is_train=True):
            self.df = df.reset_index(drop=True)
            self.data_dir = Path(data_dir)
            self.img_size = img_size
            self.target_cols = ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]

            # ImageNet normalization (same as DINOv2)
            self.mean = np.array([0.485, 0.456, 0.406])
            self.std = np.array([0.229, 0.224, 0.225])

            self.transforms = A.Compose([
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5)
            ]) if is_train else None

        def __len__(self):
            return len(self.df)

        def split_into_two_squares(self, img):
            H, W = img.shape[:2]
            return (img[:, :H, :], img[:, W-H:, :]) if W >= H else (img[:W, :, :], img[H-W:, :, :])

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            img = cv2.cvtColor(cv2.imread(str(self.data_dir / row["image_path"])), cv2.COLOR_BGR2RGB)

            if self.transforms:
                img = self.transforms(image=img)["image"]

            x_left, x_right = self.split_into_two_squares(img)

            # Resize to img_size (divisible by 16)
            x_left = cv2.resize(x_left, (self.img_size, self.img_size))
            x_right = cv2.resize(x_right, (self.img_size, self.img_size))

            # MANUAL normalization (no AutoImageProcessor!)
            x_left = (x_left.astype(np.float32) / 255.0 - self.mean) / self.std
            x_right = (x_right.astype(np.float32) / 255.0 - self.mean) / self.std

            # Convert to tensor (C, H, W)
            x_left = torch.from_numpy(x_left).permute(2, 0, 1).float()
            x_right = torch.from_numpy(x_right).permute(2, 0, 1).float()

            targets = torch.tensor([row[col] for col in self.target_cols], dtype=torch.float32)

            return {
                "left": x_left,
                "right": x_right,
                "targets": targets
            }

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

    def train_epoch(model, loader, optimizer, criterion, scaler, device):
        model.train()
        total_loss = 0

        for batch in tqdm(loader, desc="Training"):
            left = batch["left"].to(device)
            right = batch["right"].to(device)
            targets = batch["targets"].to(device)

            optimizer.zero_grad()

            with autocast():
                preds = model(left, right)
                loss = criterion(preds, targets)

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
            with autocast():
                preds = model(batch["left"].to(device), batch["right"].to(device))
            all_preds.append(preds.cpu().numpy())
            all_targets.append(batch["targets"].numpy())
        return weighted_r2_score(np.vstack(all_targets), np.vstack(all_preds))

    # NO AutoImageProcessor - using manual preprocessing
    print("Using MANUAL preprocessing (no AutoImageProcessor)")
    print(f"  - Resize to {CONFIG['img_size']}x{CONFIG['img_size']}")
    print(f"  - Normalize with ImageNet mean/std")

    kfold = KFold(n_splits=CONFIG["n_folds"], shuffle=True, random_state=CONFIG["seed"])
    fold_results = []
    md5_manifest = {}

    for fold, (train_idx, val_idx) in enumerate(kfold.split(train_df)):
        print(f"\n{'='*60}\nFOLD {fold}\n{'='*60}")
        train_fold, val_fold = train_df.iloc[train_idx], train_df.iloc[val_idx]

        train_loader = DataLoader(
            BiomassDatasetManual(train_fold, data_path, CONFIG["img_size"], True),
            CONFIG["batch_size"], shuffle=True, num_workers=4, pin_memory=True
        )
        val_loader = DataLoader(
            BiomassDatasetManual(val_fold, data_path, CONFIG["img_size"], False),
            CONFIG["batch_size"], shuffle=False, num_workers=4, pin_memory=True
        )

        model = DINOv3SimpleRegressor(
            CONFIG["model_name"],
            n_targets=CONFIG["n_targets"],
            hidden_dim=CONFIG["hidden_dim"],
            dropout=CONFIG["dropout"],
            unfreeze_layers=CONFIG["unfreeze_layers"]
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
            train_loss = train_epoch(model, train_loader, optimizer, nn.MSELoss(), scaler, device)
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
            save_path = data_path / f"dinov3_v14e_manual_fold{fold}.pth"
            try:
                md5_hash = save_weights_verified(best_state, save_path, vol)
                md5_manifest[f"fold{fold}"] = {
                    "file": f"dinov3_v14e_manual_fold{fold}.pth",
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
    manifest_path = data_path / "dinov3_v14e_manual_manifest.json"
    manifest_data = {
        "model": "dinov3_v14e_manual",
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
    result = train_dinov3_v14e_manual.remote()
    print(f"\nResults: {result}")
