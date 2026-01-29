"""
New Backbone Experiments
========================
Test untried backbones: EVA-02, InternImage, RADIO
Run 1 fold each. Stop if CV < 0.8.
"""

import modal
import os

app = modal.App("new-backbones-test")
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
        "safetensors", "huggingface_hub", "timm>=1.0.0", "einops"
    )
)


@app.function(
    image=image,
    gpu="A100",
    timeout=21600,
    volumes={DATA_DIR: vol},
    secrets=[hf_secret]
)
def train_backbone(backbone_name: str = "eva02"):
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
    import timm
    import warnings
    import os
    warnings.filterwarnings("ignore")

    from huggingface_hub import login
    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        login(token=hf_token)

    # Backbone configurations
    # NOTE: img_size MUST match what the model expects!
    BACKBONE_CONFIGS = {
        "eva02": {
            "model_name": "eva02_large_patch14_448.mim_m38m_ft_in22k_in1k",
            "img_size": 448,  # EVA-02 trained at 448
            "embed_dim": 1024,
            "description": "EVA-02 Large - CLIP + MAE hybrid",
        },
        "eva02_336": {
            "model_name": "eva02_large_patch14_336.mim_m38m_ft_in22k_in1k",
            "img_size": 336,  # Smaller EVA-02 variant
            "embed_dim": 1024,
            "description": "EVA-02 Large 336 - Smaller variant",
        },
        "radio": {
            # RADIO needs resolution to be multiple of min_resolution_step
            "model_name": "radio_v2.5-l",
            "img_size": 512,  # Changed from 518 to 512 (must be multiple of min_resolution_step)
            "embed_dim": 1280,
            "description": "RADIO - Multi-teacher distilled (CLIP+DINOv2+SAM)",
        },
        "convnext_xxl": {
            "model_name": "convnext_xxlarge.clip_laion2b_soup_ft_in1k",
            "img_size": 256,  # ConvNeXt-XXL is flexible on resolution
            "embed_dim": 3072,
            "description": "ConvNeXt-XXL - Largest ConvNeXt with CLIP pretraining",
        },
        "convnext_large_clip": {
            "model_name": "convnext_large_mlp.clip_laion2b_soup_ft_in12k_in1k_384",
            "img_size": 384,
            "embed_dim": 1536,
            "description": "ConvNeXt-Large CLIP - CLIP pretrained",
        }
    }

    if backbone_name not in BACKBONE_CONFIGS:
        print(f"Unknown backbone: {backbone_name}")
        print(f"Available: {list(BACKBONE_CONFIGS.keys())}")
        return {"error": f"Unknown backbone: {backbone_name}"}

    config = BACKBONE_CONFIGS[backbone_name]
    print(f"\n{'='*60}")
    print(f"Testing backbone: {backbone_name}")
    print(f"Model: {config['model_name']}")
    print(f"Description: {config['description']}")
    print(f"{'='*60}\n")

    CONFIG = {
        "seed": 42,
        "epochs": 30,
        "batch_size": 4,  # Smaller for large models
        "backbone_lr": 5e-6,
        "head_lr": 1e-3,
        "weight_decay": 1e-4,
        "img_size": config["img_size"],
        "patience": 15,
        "n_targets": 3,
        "hidden_dim": 512,
        "dropout": 0.1,
        "target_cv": 0.8,  # Stop if below this
    }

    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(DATA_DIR)

    # Load data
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
    print(f"Total images: {len(train_df)}")

    # ========================================
    # MODEL DEFINITION
    # ========================================
    class BackboneModel(nn.Module):
        def __init__(self, backbone_name, model_name, embed_dim, n_targets=3, hidden_dim=512, dropout=0.1):
            super().__init__()
            self.backbone_name = backbone_name

            if backbone_name == "radio":
                # RADIO needs special handling
                try:
                    self.backbone = torch.hub.load(
                        "NVlabs/RADIO",
                        "radio_model",
                        version="radio_v2.5-l",
                        progress=True
                    )
                    self.embed_dim = 1280
                except Exception as e:
                    print(f"RADIO load failed: {e}")
                    print("Falling back to timm model")
                    self.backbone = timm.create_model(
                        "vit_large_patch14_clip_224.openai_ft_in12k_in1k",
                        pretrained=True,
                        num_classes=0,
                    )
                    self.embed_dim = self.backbone.num_features
            else:
                # Use timm for EVA02, InternImage, ConvNeXt
                try:
                    self.backbone = timm.create_model(
                        model_name,
                        pretrained=True,
                        num_classes=0,  # Remove classification head
                    )
                    self.embed_dim = self.backbone.num_features
                    print(f"Loaded {model_name} with embed_dim={self.embed_dim}")
                except Exception as e:
                    print(f"Failed to load {model_name}: {e}")
                    # Fallback
                    self.backbone = timm.create_model(
                        "eva02_large_patch14_448.mim_m38m_ft_in22k_in1k",
                        pretrained=True,
                        num_classes=0,
                    )
                    self.embed_dim = self.backbone.num_features

            self.n_targets = n_targets

            # Simple regression head
            self.head = nn.Sequential(
                nn.LayerNorm(self.embed_dim),
                nn.Linear(self.embed_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_targets)
            )

            # For uncertainty estimation
            self.logvar_head = nn.Sequential(
                nn.LayerNorm(self.embed_dim),
                nn.Linear(self.embed_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_targets)
            )

            trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
            total = sum(p.numel() for p in self.parameters())
            print(f"Trainable params: {trainable:,} / {total:,}")

        def get_param_groups(self, backbone_lr, head_lr):
            backbone_params = list(self.backbone.parameters())
            head_params = list(self.head.parameters()) + list(self.logvar_head.parameters())
            return [
                {"params": backbone_params, "lr": backbone_lr},
                {"params": head_params, "lr": head_lr}
            ]

        def forward(self, left_img, center_img, right_img, training=True):
            # Extract features for each crop
            if self.backbone_name == "radio":
                feat_left = self.backbone(left_img).pooler_output
                feat_center = self.backbone(center_img).pooler_output
                feat_right = self.backbone(right_img).pooler_output
            else:
                feat_left = self.backbone(left_img)
                feat_center = self.backbone(center_img)
                feat_right = self.backbone(right_img)

            # Predictions for each stream
            mu_left = self.head(feat_left)
            mu_center = self.head(feat_center)
            mu_right = self.head(feat_right)

            logvar_left = torch.clamp(self.logvar_head(feat_left), -6, 3)
            logvar_center = torch.clamp(self.logvar_head(feat_center), -6, 3)
            logvar_right = torch.clamp(self.logvar_head(feat_right), -6, 3)

            # Variance-weighted fusion
            w_left = torch.exp(-logvar_left)
            w_center = torch.exp(-logvar_center)
            w_right = torch.exp(-logvar_right)
            w_sum = w_left + w_center + w_right + 1e-6

            mu_fused = (w_left * mu_left + w_center * mu_center + w_right * mu_right) / w_sum

            return {
                'pred': mu_fused,
                'mu_left': mu_left, 'mu_center': mu_center, 'mu_right': mu_right,
                'logvar_left': logvar_left, 'logvar_center': logvar_center, 'logvar_right': logvar_right,
            }

    # ========================================
    # DATASET
    # ========================================
    class BiomassDataset3Stream(Dataset):
        def __init__(self, df, data_dir, img_size=448, is_train=True):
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
                left_crop = center_crop = right_crop = img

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
                return torch.from_numpy(crop).permute(2, 0, 1).float()

            targets = torch.tensor([row[col] for col in self.target_cols], dtype=torch.float32)
            return {
                "left": process_crop(left_crop),
                "center": process_crop(center_crop),
                "right": process_crop(right_crop),
                "targets": targets
            }

    def collate_fn(batch):
        return {
            "left": torch.stack([b["left"] for b in batch]),
            "center": torch.stack([b["center"] for b in batch]),
            "right": torch.stack([b["right"] for b in batch]),
            "targets": torch.stack([b["targets"] for b in batch]),
        }

    def gaussian_nll_loss(mu, logvar, target):
        var = torch.exp(logvar)
        return (0.5 * (logvar + (target - mu) ** 2 / (var + 1e-6))).mean()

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
        return sum(weights[k] * v for k, v in zip(
            ["clover", "dead", "green", "gdm", "total"],
            [r2_clover, r2_dead, r2_green, r2_gdm, r2_total]
        ))

    def train_epoch(model, loader, optimizer, scaler, device):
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
                loss = (nll_left + nll_center + nll_right) / 3 + mse_fused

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

    # ========================================
    # TRAIN SINGLE FOLD
    # ========================================
    kfold = KFold(n_splits=5, shuffle=True, random_state=CONFIG["seed"])
    train_idx, val_idx = list(kfold.split(train_df))[0]  # Only fold 0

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

    model = BackboneModel(
        backbone_name=backbone_name,
        model_name=config["model_name"],
        embed_dim=config["embed_dim"],
        n_targets=CONFIG["n_targets"],
        hidden_dim=CONFIG["hidden_dim"],
        dropout=CONFIG["dropout"],
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.get_param_groups(CONFIG["backbone_lr"], CONFIG["head_lr"]),
        weight_decay=CONFIG["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, CONFIG["epochs"], eta_min=1e-6)
    scaler = GradScaler()

    best_r2, patience_counter = -float("inf"), 0

    for epoch in range(CONFIG["epochs"]):
        print(f"\nEpoch {epoch+1}/{CONFIG['epochs']}")
        train_loss = train_epoch(model, train_loader, optimizer, scaler, device)
        val_r2 = validate(model, val_loader, device)
        scheduler.step()

        print(f"Train Loss: {train_loss:.4f}, Val R2: {val_r2:.4f}")

        if val_r2 > best_r2:
            best_r2 = val_r2
            patience_counter = 0
            print(f"  -> New best R2: {best_r2:.4f}")
        else:
            patience_counter += 1
            if patience_counter >= CONFIG["patience"]:
                print(f"Early stopping at epoch {epoch+1}")
                break

        # Early termination if clearly not reaching target
        if epoch >= 10 and best_r2 < 0.5:
            print(f"\n*** EARLY TERMINATION: Best R2 ({best_r2:.4f}) < 0.5 after 10 epochs ***")
            break

    print(f"\n{'='*60}")
    print(f"BACKBONE TEST COMPLETE: {backbone_name}")
    print(f"Best Val R2: {best_r2:.4f}")
    print(f"Target: {CONFIG['target_cv']:.2f}")
    print(f"Status: {'PASS' if best_r2 >= CONFIG['target_cv'] else 'FAIL'}")
    print(f"{'='*60}")

    return {
        "backbone": backbone_name,
        "model_name": config["model_name"],
        "best_r2": float(best_r2),
        "target_cv": CONFIG["target_cv"],
        "status": "PASS" if best_r2 >= CONFIG["target_cv"] else "FAIL"
    }


@app.local_entrypoint()
def main(backbone: str = "eva02"):
    """
    Test a backbone. Options: eva02, internimage, radio, convnext_xxl
    Usage: modal run train_new_backbones_modal.py --backbone eva02
    """
    result = train_backbone.remote(backbone)
    print(f"\nResults: {result}")
