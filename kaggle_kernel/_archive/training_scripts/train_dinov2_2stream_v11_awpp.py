"""
DINOv2 2-Stream V11 - Attention-Weighted Patch Pooling (AWPP)
==============================================================
Uses DINO's last-layer CLS→patch attention as soft mask over patch tokens.
Weight patch contributions by attention scores instead of uniform averaging.
No new learnable parameters - just smarter pooling.
"""

import modal
import os

app = modal.App("dinov2-2stream-v11-awpp")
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

    post_commit_md5 = compute_md5(save_path)
    if post_commit_md5 != md5_hash:
        raise ValueError(f"MD5 changed after commit!")

    return md5_hash


@app.function(
    image=image,
    gpu="A100",
    timeout=21600,
    volumes={DATA_DIR: vol}
)
def train_dinov2_v11_awpp():
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    from torch.cuda.amp import GradScaler, autocast
    import cv2
    import pandas as pd
    import numpy as np
    from pathlib import Path
    from tqdm import tqdm
    from sklearn.model_selection import KFold
    from sklearn.metrics import r2_score
    import timm
    import albumentations as A
    import gc
    import json
    import warnings
    warnings.filterwarnings("ignore")

    CONFIG = {
        "seed": 42,
        "n_folds": 5,
        "epochs": 15,
        "batch_size": 4,
        "backbone_lr": 1e-5,
        "head_lr": 1e-3,
        "weight_decay": 1e-6,
        "img_size": 518,
        "patience": 10,
        "n_targets": 3,
        "hidden_dim": 512,
        "dropout": 0.1,
        "unfreeze_layers": 2,  # Match V7d
        "model_name": "vit_large_patch14_dinov2.lvd142m",
    }

    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(DATA_DIR)

    print("=" * 60)
    print("DINOv2 2-STREAM V11 - AWPP (Attention-Weighted Patch Pooling)")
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

    class DINOv2AWPPRegressor(nn.Module):
        """
        DINOv2 with Attention-Weighted Patch Pooling.
        Uses the CLS→patch attention weights from the last layer to create
        a weighted average of patch tokens instead of uniform averaging.
        """
        def __init__(self, n_targets=3, model_name="vit_large_patch14_dinov2.lvd142m",
                     hidden_dim=512, dropout=0.1, unfreeze_layers=2):
            super().__init__()
            print(f"Loading DINOv2 from {model_name}...")
            self.backbone = timm.create_model(model_name, pretrained=True, num_classes=0)
            self.embed_dim = self.backbone.num_features
            self.num_heads = self.backbone.blocks[-1].attn.num_heads
            print(f"DINOv2 embed_dim: {self.embed_dim}, num_heads: {self.num_heads}")

            # Freeze all layers first
            for param in self.backbone.parameters():
                param.requires_grad = False

            # Unfreeze last N blocks
            num_blocks = len(self.backbone.blocks)
            blocks_to_unfreeze = list(range(num_blocks - unfreeze_layers, num_blocks))
            print(f"Unfreezing blocks: {blocks_to_unfreeze}")
            for block_idx in blocks_to_unfreeze:
                for param in self.backbone.blocks[block_idx].parameters():
                    param.requires_grad = True

            # Unfreeze norm
            if hasattr(self.backbone, 'norm'):
                for param in self.backbone.norm.parameters():
                    param.requires_grad = True

            # Pooled dim: CLS + attention-weighted avg + max = 3 * embed_dim
            pooled_dim = self.embed_dim * 3
            self.regressor = nn.Sequential(
                nn.Linear(pooled_dim * 2, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_targets),
            )

        def get_param_groups(self, backbone_lr, head_lr):
            backbone_params = [p for n, p in self.named_parameters() if p.requires_grad and "backbone" in n]
            head_params = [p for n, p in self.named_parameters() if p.requires_grad and "backbone" not in n]
            return [{"params": backbone_params, "lr": backbone_lr}, {"params": head_params, "lr": head_lr}]

        def forward_with_attention(self, x):
            """Forward pass that also returns attention weights from last layer."""
            # Get patch embeddings
            x = self.backbone.patch_embed(x)
            x = self.backbone._pos_embed(x)
            x = self.backbone.patch_drop(x)
            x = self.backbone.norm_pre(x)

            # Forward through all blocks, capture attention from last block
            for i, block in enumerate(self.backbone.blocks):
                if i == len(self.backbone.blocks) - 1:
                    # Last block - get attention weights
                    # We need to manually compute attention
                    B, N, C = x.shape
                    qkv = block.attn.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
                    q, k, v = qkv.unbind(0)

                    # Compute attention
                    attn = (q @ k.transpose(-2, -1)) * (C // self.num_heads) ** -0.5
                    attn = attn.softmax(dim=-1)

                    # Get CLS token attention to all patches (average across heads)
                    # attn shape: [B, num_heads, N, N]
                    # CLS is token 0, patches are tokens 1:
                    cls_attn = attn[:, :, 0, 1:].mean(dim=1)  # [B, num_patches]

                    # Continue with normal attention computation
                    attn = block.attn.attn_drop(attn)
                    x_attn = (attn @ v).transpose(1, 2).reshape(B, N, C)
                    x_attn = block.attn.proj(x_attn)
                    x_attn = block.attn.proj_drop(x_attn)

                    # Residual and MLP
                    x = x + block.drop_path1(block.ls1(x_attn))
                    x = x + block.drop_path2(block.ls2(block.mlp(block.norm2(x))))
                else:
                    x = block(x)

            x = self.backbone.norm(x)
            return x, cls_attn

        def _pool_tokens_awpp(self, x, cls_attn):
            """
            Attention-Weighted Patch Pooling.
            Instead of uniform averaging, weight patches by their attention to CLS.
            """
            cls = x[:, 0]  # CLS token
            patches = x[:, 1:]  # Patch tokens

            # Attention-weighted average (AWPP)
            # cls_attn: [B, num_patches], already softmaxed
            attn_weighted = (patches * cls_attn.unsqueeze(-1)).sum(dim=1)  # [B, embed_dim]

            # Also keep max pooling for diversity
            max_pool = patches.max(dim=1)[0]

            return torch.cat([cls, attn_weighted, max_pool], dim=1)

        def forward(self, x_left, x_right):
            # Get features with attention weights
            feat_left, attn_left = self.forward_with_attention(x_left)
            feat_right, attn_right = self.forward_with_attention(x_right)

            # Pool with attention weighting
            emb_left = self._pool_tokens_awpp(feat_left, attn_left)
            emb_right = self._pool_tokens_awpp(feat_right, attn_right)

            return self.regressor(torch.cat([emb_left, emb_right], dim=1))

    class BiomassDataset(Dataset):
        def __init__(self, df, data_dir, img_size=518, is_train=True):
            self.df = df.reset_index(drop=True)
            self.data_dir = Path(data_dir)
            self.img_size = img_size
            self.target_cols = ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]
            self.transforms = A.Compose([A.HorizontalFlip(p=0.5), A.VerticalFlip(p=0.5), A.RandomRotate90(p=0.5)]) if is_train else None
            self.mean = np.array([0.485, 0.456, 0.406])
            self.std = np.array([0.229, 0.224, 0.225])

        def __len__(self):
            return len(self.df)

        def split_into_two_squares(self, img):
            H, W = img.shape[:2]
            return (img[:, :H, :], img[:, W-H:, :]) if W >= H else (img[:W, :, :], img[H-W:, :, :])

        def to_tensor(self, img):
            img = img.astype(np.float32) / 255.0
            img = (img - self.mean) / self.std
            return torch.tensor(img.transpose(2, 0, 1), dtype=torch.float32)

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            img = cv2.cvtColor(cv2.imread(str(self.data_dir / row["image_path"])), cv2.COLOR_BGR2RGB)
            if self.transforms:
                img = self.transforms(image=img)["image"]
            x_left, x_right = self.split_into_two_squares(img)
            x_left = cv2.resize(x_left, (self.img_size, self.img_size))
            x_right = cv2.resize(x_right, (self.img_size, self.img_size))
            targets = torch.tensor([row[col] for col in self.target_cols], dtype=torch.float32)
            return {"left": self.to_tensor(x_left), "right": self.to_tensor(x_right), "targets": targets}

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
        r2_total = r2_score(np.log1p(true_green + true_dead + true_clover), np.log1p(pred_green + pred_dead + pred_clover))
        weighted = sum(weights[k] * v for k, v in zip(["clover", "dead", "green", "gdm", "total"], [r2_clover, r2_dead, r2_green, r2_gdm, r2_total]))
        return weighted, {"clover": r2_clover, "dead": r2_dead, "green": r2_green, "gdm": r2_gdm, "total": r2_total}

    def train_epoch(model, loader, optimizer, criterion, scaler, device):
        model.train()
        total_loss = 0
        for batch in tqdm(loader, desc="Training"):
            left, right, targets = batch["left"].to(device), batch["right"].to(device), batch["targets"].to(device)
            optimizer.zero_grad()
            with autocast():
                loss = criterion(model(left, right), targets)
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

    kfold = KFold(n_splits=CONFIG["n_folds"], shuffle=True, random_state=CONFIG["seed"])
    fold_results = []
    md5_manifest = {}

    for fold, (train_idx, val_idx) in enumerate(kfold.split(train_df)):
        print(f"\n{'='*60}\nFOLD {fold}\n{'='*60}")
        train_fold, val_fold = train_df.iloc[train_idx], train_df.iloc[val_idx]
        train_loader = DataLoader(BiomassDataset(train_fold, data_path, CONFIG["img_size"], True), CONFIG["batch_size"], shuffle=True, num_workers=4)
        val_loader = DataLoader(BiomassDataset(val_fold, data_path, CONFIG["img_size"], False), CONFIG["batch_size"], shuffle=False, num_workers=4)

        model = DINOv2AWPPRegressor(
            CONFIG["n_targets"],
            model_name=CONFIG["model_name"],
            hidden_dim=CONFIG["hidden_dim"],
            dropout=CONFIG["dropout"],
            unfreeze_layers=CONFIG["unfreeze_layers"]
        ).to(device)
        optimizer = torch.optim.AdamW(model.get_param_groups(CONFIG["backbone_lr"], CONFIG["head_lr"]), weight_decay=CONFIG["weight_decay"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, CONFIG["epochs"], eta_min=1e-6)
        scaler = GradScaler()

        best_r2, best_state, patience_counter = -float("inf"), None, 0

        for epoch in range(CONFIG["epochs"]):
            print(f"\nEpoch {epoch+1}/{CONFIG['epochs']}")
            train_loss = train_epoch(model, train_loader, optimizer, nn.MSELoss(), scaler, device)
            val_r2, val_details = validate(model, val_loader, device)
            scheduler.step()
            print(f"Train Loss: {train_loss:.4f}, Val R²: {val_r2:.4f}")

            if val_r2 > best_r2:
                best_r2 = val_r2
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
                print(f"  -> New best R²: {best_r2:.4f}")
            else:
                patience_counter += 1
                if patience_counter >= CONFIG["patience"]:
                    print(f"Early stopping")
                    break

        if best_state:
            save_path = data_path / f"dinov2_v11_awpp_fold{fold}.pth"
            try:
                md5_hash = save_weights_verified(best_state, save_path, vol)
                md5_manifest[f"fold{fold}"] = {"file": f"dinov2_v11_awpp_fold{fold}.pth", "md5": md5_hash, "r2": float(best_r2)}
                print(f"✓ Fold {fold}: R²={best_r2:.4f}, MD5={md5_hash}")
                fold_results.append(best_r2)
            except Exception as e:
                print(f"✗ Fold {fold} save FAILED: {e}")
                fold_results.append(-999)

        del model, optimizer, scheduler
        gc.collect()
        torch.cuda.empty_cache()

    # Save manifest
    manifest_path = data_path / "dinov2_v11_awpp_manifest.json"
    manifest_data = {"model": "dinov2_v11_awpp", "config": CONFIG, "fold_results": fold_results,
                     "mean_r2": float(np.mean([r for r in fold_results if r > -100])), "files": md5_manifest}
    with open(manifest_path, "w") as f:
        json.dump(manifest_data, f, indent=2)
    vol.commit()

    print("\n" + "=" * 60 + "\nTRAINING COMPLETE\n" + "=" * 60)
    print(f"Fold R²: {fold_results}")
    print(f"Mean R²: {manifest_data['mean_r2']:.4f}")

    return manifest_data


@app.local_entrypoint()
def main():
    result = train_dinov2_v11_awpp.remote()
    print(f"\nResults: {result}")
