"""
DINOv3 ViT-L V5 Full Data Training
==================================
Train on ALL data (no validation split) for maximum generalization.
Single model instead of 5-fold ensemble.

For use with Test-Time Training (TTT) submission.
"""

import modal
import os

app = modal.App("dinov3-v5-fulldata")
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
def train_dinov3_v5_fulldata():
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

    # CONFIG - Full data training
    CONFIG = {
        "seed": 42,
        "epochs": 25,  # Fewer epochs since no early stopping
        "batch_size": 6,
        "backbone_lr": 5e-6,
        "head_lr": 1e-3,
        "weight_decay": 1e-4,
        "img_size": 576,
        "n_targets": 3,
        "hidden_dim": 512,
        "proj_dim": 256,
        "dropout": 0.1,
        "model_name": "facebook/dinov3-vitl16-pretrain-lvd1689m",
        "num_register_tokens": 4,
        "num_query_tokens": 4,
        "num_attn_heads": 4,
        "attn_dropout": 0.1,
        "gate_temp": 1.0,
    }

    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(DATA_DIR)

    print("=" * 60)
    print("DINOv3 ViT-L V5 FULL DATA TRAINING")
    print("=" * 60)
    print("Training on ALL data (no validation split)")
    print(f"Device: {device}")

    # Load ALL data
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

    class DINOv3NativeHeadFineTuned(nn.Module):
        """DINOv3 V5 with native aggregation."""
        def __init__(self, model_name, n_targets=3, hidden_dim=512, proj_dim=256,
                     dropout=0.1, num_register_tokens=4, num_query_tokens=4,
                     num_attn_heads=4, attn_dropout=0.1, gate_temp=1.0):
            super().__init__()

            print(f"Loading DINOv3 from {model_name}...")
            self.backbone = AutoModel.from_pretrained(
                model_name,
                torch_dtype=torch.float32,
                output_hidden_states=True,
            )
            self.embed_dim = self.backbone.config.hidden_size
            self.n_targets = n_targets
            self.num_register_tokens = num_register_tokens
            self.gate_temp = gate_temp

            print(f"DINOv3 embed_dim: {self.embed_dim}")

            self.proj = nn.Sequential(
                nn.LayerNorm(self.embed_dim),
                nn.Linear(self.embed_dim, proj_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )

            self.patch_gate = nn.Sequential(
                nn.Linear(proj_dim, proj_dim // 4),
                nn.GELU(),
                nn.Linear(proj_dim // 4, 1),
            )

            self.query_tokens = nn.Parameter(torch.randn(1, num_query_tokens, proj_dim) * 0.02)
            self.cross_attn = nn.MultiheadAttention(
                embed_dim=proj_dim,
                num_heads=num_attn_heads,
                dropout=attn_dropout,
                batch_first=True
            )
            self.cross_attn_norm = nn.LayerNorm(proj_dim)

            pooled_dim = proj_dim * 4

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

            trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
            total = sum(p.numel() for p in self.parameters())
            print(f"Trainable params: {trainable:,} / {total:,}")

        def get_param_groups(self, backbone_lr, head_lr):
            backbone_params = list(self.backbone.parameters())
            head_params = [p for n, p in self.named_parameters() if not n.startswith("backbone")]
            return [
                {"params": backbone_params, "lr": backbone_lr},
                {"params": head_params, "lr": head_lr}
            ]

        def _extract_features(self, pixel_values):
            outputs = self.backbone(pixel_values=pixel_values, output_hidden_states=True)
            hidden = outputs.last_hidden_state
            B = hidden.shape[0]
            R = self.num_register_tokens

            cls_token = hidden[:, 0]
            reg_tokens = hidden[:, 1:1+R]
            patch_tokens = hidden[:, 1+R:]

            cls_proj = self.proj(cls_token)
            reg_proj = self.proj(reg_tokens)
            patch_proj = self.proj(patch_tokens)

            reg_mean = reg_proj.mean(dim=1)

            gate_logits = self.patch_gate(patch_proj)
            gate_weights = F.softmax(gate_logits / self.gate_temp, dim=1)
            patch_attn = (gate_weights * patch_proj).sum(dim=1)

            kv_tokens = torch.cat([reg_proj, patch_proj], dim=1)
            queries = self.query_tokens.expand(B, -1, -1)
            attn_out, _ = self.cross_attn(queries, kv_tokens, kv_tokens)
            attn_out = self.cross_attn_norm(queries + attn_out)
            query_mean = attn_out.mean(dim=1)

            pooled = torch.cat([cls_proj, reg_mean, patch_attn, query_mean], dim=1)
            return pooled

        def forward(self, left_img, center_img, right_img, training=True):
            pooled_left = self._extract_features(left_img)
            pooled_center = self._extract_features(center_img)
            pooled_right = self._extract_features(right_img)

            mu_left = self.mean_head(pooled_left)
            mu_center = self.mean_head(pooled_center)
            mu_right = self.mean_head(pooled_right)

            logvar_left = torch.clamp(self.logvar_head(pooled_left), -6, 3)
            logvar_center = torch.clamp(self.logvar_head(pooled_center), -6, 3)
            logvar_right = torch.clamp(self.logvar_head(pooled_right), -6, 3)

            w_left = torch.exp(-logvar_left)
            w_center = torch.exp(-logvar_center)
            w_right = torch.exp(-logvar_right)
            w_sum = w_left + w_center + w_right + 1e-6

            mu_fused = (w_left * mu_left + w_center * mu_center + w_right * mu_right) / w_sum

            return {
                'pred': mu_fused,
                'mu_left': mu_left,
                'mu_center': mu_center,
                'mu_right': mu_right,
                'logvar_left': logvar_left,
                'logvar_center': logvar_center,
                'logvar_right': logvar_right,
            }

    class BiomassDataset3Stream(Dataset):
        def __init__(self, df, data_dir, img_size=576, is_train=True):
            self.df = df.reset_index(drop=True)
            self.data_dir = Path(data_dir)
            self.img_size = img_size
            self.target_cols = ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]

            self.mean = np.array([0.485, 0.456, 0.406])
            self.std = np.array([0.229, 0.224, 0.225])

            self.spatial_transforms = A.Compose([
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
            ]) if is_train else None

            self.do_hflip = is_train

        def __len__(self):
            return len(self.df)

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            img = cv2.cvtColor(cv2.imread(str(self.data_dir / row["image_path"])), cv2.COLOR_BGR2RGB)

            H, W = img.shape[:2]

            if W >= 2 * H:
                crop_size = H
                left_crop = img[:, :crop_size, :]
                center_start = (W - crop_size) // 2
                center_crop = img[:, center_start:center_start + crop_size, :]
                right_crop = img[:, W - crop_size:, :]
            else:
                left_crop = img
                center_crop = img
                right_crop = img

            if self.do_hflip and np.random.random() < 0.5:
                left_crop, center_crop, right_crop = (
                    right_crop[:, ::-1, :].copy(),
                    center_crop[:, ::-1, :].copy(),
                    left_crop[:, ::-1, :].copy()
                )

            if self.spatial_transforms:
                seed = np.random.randint(0, 2**32)
                np.random.seed(seed)
                left_crop = self.spatial_transforms(image=left_crop)["image"]
                np.random.seed(seed)
                center_crop = self.spatial_transforms(image=center_crop)["image"]
                np.random.seed(seed)
                right_crop = self.spatial_transforms(image=right_crop)["image"]

            def process_crop(crop):
                crop = cv2.resize(crop, (self.img_size, self.img_size))
                crop = (crop.astype(np.float32) / 255.0 - self.mean) / self.std
                crop = torch.from_numpy(crop).permute(2, 0, 1).float()
                return crop

            left_tensor = process_crop(left_crop)
            center_tensor = process_crop(center_crop)
            right_tensor = process_crop(right_crop)

            targets = torch.tensor([row[col] for col in self.target_cols], dtype=torch.float32)

            return {
                "left": left_tensor,
                "center": center_tensor,
                "right": right_tensor,
                "targets": targets
            }

    def collate_fn(batch):
        left = torch.stack([b["left"] for b in batch])
        center = torch.stack([b["center"] for b in batch])
        right = torch.stack([b["right"] for b in batch])
        targets = torch.stack([b["targets"] for b in batch])
        return {"left": left, "center": center, "right": right, "targets": targets}

    def gaussian_nll_loss(mu, logvar, target, reduction='mean'):
        var = torch.exp(logvar)
        loss = 0.5 * (logvar + (target - mu) ** 2 / (var + 1e-6))
        if reduction == 'mean':
            return loss.mean()
        return loss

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
                outputs = model(left, center, right, training=True)

                nll_left = gaussian_nll_loss(outputs['mu_left'], outputs['logvar_left'], targets)
                nll_center = gaussian_nll_loss(outputs['mu_center'], outputs['logvar_center'], targets)
                nll_right = gaussian_nll_loss(outputs['mu_right'], outputs['logvar_right'], targets)

                mse_fused = F.mse_loss(outputs['pred'], targets)

                sigma_reg = (outputs['logvar_left'].mean() + outputs['logvar_center'].mean() +
                            outputs['logvar_right'].mean()) / 3 * sigma_penalty

                loss = (nll_left + nll_center + nll_right) / 3 + mse_fused + sigma_reg

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()

        return total_loss / len(loader)

    # Create dataloader for ALL data
    train_loader = DataLoader(
        BiomassDataset3Stream(train_df, data_path, CONFIG["img_size"], True),
        CONFIG["batch_size"], shuffle=True, num_workers=4, pin_memory=True,
        collate_fn=collate_fn
    )

    # Create model
    model = DINOv3NativeHeadFineTuned(
        CONFIG["model_name"],
        n_targets=CONFIG["n_targets"],
        hidden_dim=CONFIG["hidden_dim"],
        proj_dim=CONFIG["proj_dim"],
        dropout=CONFIG["dropout"],
        num_register_tokens=CONFIG["num_register_tokens"],
        num_query_tokens=CONFIG["num_query_tokens"],
        num_attn_heads=CONFIG["num_attn_heads"],
        attn_dropout=CONFIG["attn_dropout"],
        gate_temp=CONFIG["gate_temp"],
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.get_param_groups(CONFIG["backbone_lr"], CONFIG["head_lr"]),
        weight_decay=CONFIG["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, CONFIG["epochs"], eta_min=1e-6)
    scaler = GradScaler()

    # Training loop (no validation, just train)
    print("\n" + "=" * 60)
    print("TRAINING ON FULL DATA")
    print("=" * 60)

    for epoch in range(CONFIG["epochs"]):
        print(f"\nEpoch {epoch+1}/{CONFIG['epochs']}")
        train_loss = train_epoch(model, train_loader, optimizer, scaler, device)
        scheduler.step()
        print(f"Train Loss: {train_loss:.4f}")

    # Save final model
    final_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
    save_path = data_path / "dinov3_v5_fulldata.pth"
    md5_hash = save_weights_verified(final_state, save_path, vol)

    # Save manifest
    manifest_path = data_path / "dinov3_v5_fulldata_manifest.json"
    manifest_data = {
        "model": "dinov3_v5_fulldata",
        "config": CONFIG,
        "training_images": len(train_df),
        "epochs_trained": CONFIG["epochs"],
        "file": "dinov3_v5_fulldata.pth",
        "md5": md5_hash
    }
    with open(manifest_path, "w") as f:
        json.dump(manifest_data, f, indent=2)
    vol.commit()

    print("\n" + "=" * 60 + "\nTRAINING COMPLETE\n" + "=" * 60)
    print(f"Model saved: {save_path}")
    print(f"MD5: {md5_hash}")

    return manifest_data


@app.local_entrypoint()
def main():
    result = train_dinov3_v5_fulldata.remote()
    print(f"\nResults: {result}")
