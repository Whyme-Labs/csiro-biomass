"""
DINOv2 2-Stream Model v7c - Self-Attention Head with Residual Connections
==========================================================================
VERIFIED VERSION - Includes MD5 verification and proper weight saving

Key improvements:
- Saves weights to a temp file first, then verifies before committing
- Computes and stores MD5 hash for each weight file
- Verifies saved weights can be loaded back correctly
- Commits volume after each successful fold (not just at the end)
- Creates a manifest file with all MD5 hashes
"""

import modal
import os

app = modal.App("dinov2-2stream-v7c-verified")
vol = modal.Volume.from_name("biomass-data", create_if_missing=True)
DATA_DIR = "/data"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1-mesa-glx", "libglib2.0-0", "git")
    .pip_install(
        "torch==2.5.0", "torchvision",
        extra_options="--index-url https://download.pytorch.org/whl/cu121"
    )
    .pip_install(
        "accelerate", "timm", "opencv-python-headless", "pandas", "numpy<2",
        "tqdm", "scikit-learn", "albumentations", "safetensors"
    )
    .run_commands(
        "pip install git+https://github.com/huggingface/transformers.git"
    )
)


def compute_md5(filepath):
    """Compute MD5 hash of a file."""
    import hashlib
    hash_md5 = hashlib.md5()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()


def save_weights_verified(state_dict, save_path, vol):
    """
    Save weights with verification:
    1. Save to temp file
    2. Compute MD5
    3. Verify by loading back
    4. Move to final location
    5. Commit volume
    6. Return MD5 hash
    """
    import torch
    import tempfile
    import shutil
    from pathlib import Path

    save_path = Path(save_path)
    temp_path = save_path.with_suffix('.pth.tmp')

    print(f"  Saving weights to {save_path}...")

    # Step 1: Save to temp file
    torch.save(state_dict, temp_path)
    print(f"    Saved to temp file")

    # Step 2: Compute MD5
    md5_hash = compute_md5(temp_path)
    print(f"    MD5: {md5_hash}")

    # Step 3: Verify by loading back
    print(f"    Verifying by loading...")
    try:
        loaded = torch.load(temp_path, map_location="cpu")
        # Check key counts match
        if len(loaded) != len(state_dict):
            raise ValueError(f"Key count mismatch: saved {len(state_dict)}, loaded {len(loaded)}")
        # Check a few random keys
        for key in list(state_dict.keys())[:5]:
            if key not in loaded:
                raise ValueError(f"Missing key after reload: {key}")
            if not torch.equal(state_dict[key].cpu(), loaded[key].cpu()):
                raise ValueError(f"Value mismatch for key: {key}")
        del loaded
        print(f"    Verification passed!")
    except Exception as e:
        print(f"    VERIFICATION FAILED: {e}")
        if temp_path.exists():
            temp_path.unlink()
        raise

    # Step 4: Move to final location
    if save_path.exists():
        save_path.unlink()
    shutil.move(str(temp_path), str(save_path))
    print(f"    Moved to final location")

    # Step 5: Compute final MD5 to double-check
    final_md5 = compute_md5(save_path)
    if final_md5 != md5_hash:
        raise ValueError(f"MD5 changed after move! {md5_hash} -> {final_md5}")

    # Step 6: Commit volume immediately
    vol.commit()
    print(f"    Volume committed")

    # Step 7: Verify MD5 after commit by re-reading
    post_commit_md5 = compute_md5(save_path)
    if post_commit_md5 != md5_hash:
        raise ValueError(f"MD5 changed after commit! {md5_hash} -> {post_commit_md5}")
    print(f"    Post-commit verification passed!")

    return md5_hash


@app.function(
    image=image,
    gpu="A100",
    timeout=21600,
    volumes={DATA_DIR: vol}
)
def train_dinov2_2stream_v7c():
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
    from transformers import Dinov2Model
    import albumentations as A
    import gc
    import json
    import warnings
    warnings.filterwarnings("ignore")

    # =========================================
    # Configuration - V7c: Self-Attention Head
    # =========================================
    CONFIG = {
        "seed": 42,
        "n_folds": 5,
        "epochs": 20,
        "batch_size": 4,
        "backbone_lr": 1e-5,
        "head_lr": 1e-3,
        "weight_decay": 1e-6,
        "img_size": 518,
        "patience": 10,
        "n_targets": 3,
        "hidden_dim": 768,
        "dropout": 0.15,
        "unfreeze_layers": 4,
        "gem_p": 3.0,
        "num_attn_heads": 8,
    }

    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(DATA_DIR)

    print("=" * 60)
    print("DINOv2 2-STREAM v7c VERIFIED (Self-Attention Head + Residual)")
    print("=" * 60)
    print(f"Config: {CONFIG}")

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

    # GeM Pooling
    class GeM(nn.Module):
        def __init__(self, p=3.0, eps=1e-6):
            super().__init__()
            self.p = nn.Parameter(torch.ones(1) * p)
            self.eps = eps

        def forward(self, x):
            return x.clamp(min=self.eps).pow(self.p).mean(dim=1).pow(1.0 / self.p)

    # Self-Attention Head with Residual
    class SelfAttentionHead(nn.Module):
        def __init__(self, embed_dim, num_heads=8, hidden_dim=768, n_targets=3, dropout=0.15):
            super().__init__()
            self.embed_dim = embed_dim
            self.input_proj = nn.Linear(embed_dim, hidden_dim)
            self.pos_embed = nn.Parameter(torch.zeros(1, 4, hidden_dim))
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
            self.norm1 = nn.LayerNorm(hidden_dim)
            self.self_attn = nn.MultiheadAttention(
                embed_dim=hidden_dim, num_heads=num_heads, dropout=dropout, batch_first=True
            )
            self.norm2 = nn.LayerNorm(hidden_dim)
            self.ffn = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.Dropout(dropout),
            )
            self.norm3 = nn.LayerNorm(hidden_dim)
            self.output_proj = nn.Sequential(
                nn.Linear(hidden_dim * 4, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout / 2),
                nn.Linear(hidden_dim, n_targets),
            )

        def forward(self, left_cls, left_gem, right_cls, right_gem):
            x = torch.stack([left_cls, left_gem, right_cls, right_gem], dim=1)
            x = self.input_proj(x)
            x = x + self.pos_embed
            normed = self.norm1(x)
            attn_out, _ = self.self_attn(normed, normed, normed)
            x = x + attn_out
            x = x + self.ffn(self.norm2(x))
            x = self.norm3(x)
            x = x.flatten(1)
            return self.output_proj(x)

    # Model
    class DINOv2TwoStreamV7c(nn.Module):
        def __init__(self, n_targets=3, model_name="facebook/dinov2-large",
                     hidden_dim=768, dropout=0.15, unfreeze_layers=4,
                     gem_p=3.0, num_attn_heads=8):
            super().__init__()
            self.backbone = Dinov2Model.from_pretrained(model_name)
            self.embed_dim = self.backbone.config.hidden_size
            self.unfreeze_layers = unfreeze_layers

            for param in self.backbone.parameters():
                param.requires_grad = False

            num_layers = len(self.backbone.encoder.layer)
            layers_to_unfreeze = list(range(num_layers - unfreeze_layers, num_layers))
            print(f"Unfreezing encoder layers: {layers_to_unfreeze}")

            for layer_idx in layers_to_unfreeze:
                for param in self.backbone.encoder.layer[layer_idx].parameters():
                    param.requires_grad = True

            self.gem_pool = GeM(p=gem_p)
            self.head = SelfAttentionHead(
                embed_dim=self.embed_dim, num_heads=num_attn_heads,
                hidden_dim=hidden_dim, n_targets=n_targets, dropout=dropout
            )

        def get_param_groups(self, backbone_lr, head_lr):
            backbone_params = []
            head_params = []
            for name, param in self.named_parameters():
                if not param.requires_grad:
                    continue
                if "backbone" in name:
                    backbone_params.append(param)
                else:
                    head_params.append(param)
            return [
                {"params": backbone_params, "lr": backbone_lr},
                {"params": head_params, "lr": head_lr},
            ]

        def forward(self, x_left, x_right):
            out_left = self.backbone(pixel_values=x_left)
            out_right = self.backbone(pixel_values=x_right)
            left_tokens = out_left.last_hidden_state
            right_tokens = out_right.last_hidden_state
            left_cls = left_tokens[:, 0]
            left_patches = left_tokens[:, 1:]
            right_cls = right_tokens[:, 0]
            right_patches = right_tokens[:, 1:]
            left_gem = self.gem_pool(left_patches)
            right_gem = self.gem_pool(right_patches)
            return self.head(left_cls, left_gem, right_cls, right_gem)

    # Dataset
    class BiomassDataset(Dataset):
        def __init__(self, df, data_dir, img_size=518, is_train=True):
            self.df = df.reset_index(drop=True)
            self.data_dir = Path(data_dir)
            self.img_size = img_size
            self.target_cols = ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]
            self.transforms = A.Compose([
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
            ]) if is_train else None
            self.mean = np.array([0.485, 0.456, 0.406])
            self.std = np.array([0.229, 0.224, 0.225])

        def __len__(self):
            return len(self.df)

        def split_into_two_squares(self, img):
            H, W = img.shape[:2]
            if W >= H:
                return img[:, :H, :], img[:, W-H:, :]
            return img[:W, :, :], img[H-W:, :, :]

        def to_tensor(self, img):
            img = img.astype(np.float32) / 255.0
            img = (img - self.mean) / self.std
            return torch.tensor(img.transpose(2, 0, 1), dtype=torch.float32)

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            img = cv2.imread(str(self.data_dir / row["image_path"]))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            if self.transforms:
                img = self.transforms(image=img)["image"]
            x_left, x_right = self.split_into_two_squares(img)
            x_left = cv2.resize(x_left, (self.img_size, self.img_size))
            x_right = cv2.resize(x_right, (self.img_size, self.img_size))
            targets = torch.tensor([row[col] for col in self.target_cols], dtype=torch.float32)
            return {"left": self.to_tensor(x_left), "right": self.to_tensor(x_right), "targets": targets}

    # Metrics
    def weighted_r2_score(y_true, y_pred):
        if np.isnan(y_pred).any() or np.isinf(y_pred).any():
            return -999.0, {"clover": -999, "dead": -999, "green": -999, "gdm": -999, "total": -999}
        pred_clover = np.clip(y_pred[:, 0], 0, None)
        pred_dead = np.clip(y_pred[:, 1], 0, None)
        pred_green = np.clip(y_pred[:, 2], 0, None)
        pred_gdm = pred_green + pred_clover
        pred_total = pred_green + pred_dead + pred_clover
        true_clover, true_dead, true_green = y_true[:, 0], y_true[:, 1], y_true[:, 2]
        true_gdm = true_green + true_clover
        true_total = true_green + true_dead + true_clover
        weights = {"clover": 0.1, "dead": 0.1, "green": 0.1, "gdm": 0.2, "total": 0.5}
        r2_clover = r2_score(np.log1p(true_clover), np.log1p(pred_clover))
        r2_dead = r2_score(np.log1p(true_dead), np.log1p(pred_dead))
        r2_green = r2_score(np.log1p(true_green), np.log1p(pred_green))
        r2_gdm = r2_score(np.log1p(true_gdm), np.log1p(pred_gdm))
        r2_total = r2_score(np.log1p(true_total), np.log1p(pred_total))
        weighted = (weights["clover"] * r2_clover + weights["dead"] * r2_dead +
                    weights["green"] * r2_green + weights["gdm"] * r2_gdm + weights["total"] * r2_total)
        return weighted, {"clover": r2_clover, "dead": r2_dead, "green": r2_green, "gdm": r2_gdm, "total": r2_total}

    def train_epoch(model, loader, optimizer, criterion, scaler, device):
        model.train()
        total_loss = 0
        for batch in tqdm(loader, desc="Training"):
            left, right = batch["left"].to(device), batch["right"].to(device)
            targets = batch["targets"].to(device)
            optimizer.zero_grad()
            with autocast():
                preds = model(left, right)
                if torch.isnan(preds).any():
                    continue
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
            left, right = batch["left"].to(device), batch["right"].to(device)
            with autocast():
                preds = model(left, right)
            all_preds.append(preds.cpu().numpy())
            all_targets.append(batch["targets"].numpy())
        return weighted_r2_score(np.vstack(all_targets), np.vstack(all_preds))

    # Training with verified saving
    kfold = KFold(n_splits=CONFIG["n_folds"], shuffle=True, random_state=CONFIG["seed"])
    fold_results = []
    md5_manifest = {}

    for fold, (train_idx, val_idx) in enumerate(kfold.split(train_df)):
        print(f"\n{'='*60}\nFOLD {fold}\n{'='*60}")
        train_fold, val_fold = train_df.iloc[train_idx], train_df.iloc[val_idx]
        print(f"Train: {len(train_fold)}, Val: {len(val_fold)}")

        train_dataset = BiomassDataset(train_fold, data_path, CONFIG["img_size"], True)
        val_dataset = BiomassDataset(val_fold, data_path, CONFIG["img_size"], False)
        train_loader = DataLoader(train_dataset, CONFIG["batch_size"], shuffle=True, num_workers=4)
        val_loader = DataLoader(val_dataset, CONFIG["batch_size"], shuffle=False, num_workers=4)

        model = DINOv2TwoStreamV7c(
            CONFIG["n_targets"],
            hidden_dim=CONFIG["hidden_dim"],
            dropout=CONFIG["dropout"],
            unfreeze_layers=CONFIG["unfreeze_layers"],
            gem_p=CONFIG["gem_p"],
            num_attn_heads=CONFIG["num_attn_heads"]
        ).to(device)

        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in model.parameters())
        print(f"Parameters: {trainable:,} trainable / {total_params:,} total")

        param_groups = model.get_param_groups(CONFIG["backbone_lr"], CONFIG["head_lr"])
        optimizer = torch.optim.AdamW(param_groups, weight_decay=CONFIG["weight_decay"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, CONFIG["epochs"], eta_min=1e-6)
        criterion = nn.MSELoss()
        scaler = GradScaler()

        best_r2, best_state, patience_counter = -float("inf"), None, 0

        for epoch in range(CONFIG["epochs"]):
            print(f"\nEpoch {epoch+1}/{CONFIG['epochs']}")
            train_loss = train_epoch(model, train_loader, optimizer, criterion, scaler, device)
            val_r2, val_details = validate(model, val_loader, device)
            scheduler.step()

            print(f"Train Loss: {train_loss:.4f}, Val R²: {val_r2:.4f}")
            print(f"  C={val_details['clover']:.3f}, D={val_details['dead']:.3f}, G={val_details['green']:.3f}, "
                  f"GDM={val_details['gdm']:.3f}, T={val_details['total']:.3f}")

            if val_r2 < -100:
                print("ERROR: Model diverged. Stopping fold.")
                break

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

        # Save with verification
        if best_state is not None:
            save_path = data_path / f"dinov2_2stream_v7c_fold{fold}.pth"
            try:
                md5_hash = save_weights_verified(best_state, save_path, vol)
                md5_manifest[f"fold{fold}"] = {
                    "file": f"dinov2_2stream_v7c_fold{fold}.pth",
                    "md5": md5_hash,
                    "r2": float(best_r2)
                }
                print(f"✓ Fold {fold} saved and verified: R²={best_r2:.4f}, MD5={md5_hash}")
                fold_results.append(best_r2)
            except Exception as e:
                print(f"✗ Fold {fold} save FAILED: {e}")
                fold_results.append(-999)
        else:
            print(f"Fold {fold} failed to produce valid results")
            fold_results.append(-999)

        del model, optimizer, scheduler
        gc.collect()
        torch.cuda.empty_cache()

    # Save manifest
    manifest_path = data_path / "dinov2_2stream_v7c_manifest.json"
    manifest_data = {
        "model": "dinov2_2stream_v7c",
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
    print(f"\nMD5 Manifest:")
    for fold_key, info in md5_manifest.items():
        print(f"  {fold_key}: {info['md5']}")

    return manifest_data


@app.local_entrypoint()
def main():
    result = train_dinov2_2stream_v7c.remote()
    print(f"\nResults: {result}")
