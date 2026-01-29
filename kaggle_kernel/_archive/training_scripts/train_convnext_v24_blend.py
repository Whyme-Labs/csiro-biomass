"""
ConvNeXt V24 - Improved Panorama Construction + Zoom Jitter
============================================================
Building on V23's GAP + GeM (0.7685 CV), adding:

1. SEAM BLENDING: Linear ramp blending at crop boundaries
   - Reduces hard seam artifacts that CNNs can overfit
   - 16-32px blend width at crop resolution

2. ZOOM JITTER: Scale jitter during training
   - crop = base_crop * u, where u ∈ [0.85, 1.0]
   - Helps CNN learn scale robustness (where ViTs excel)

3. EXTENDED PROGRESSIVE RESIZE: 20@384 + 15@448
   - More high-res training epochs
   - More conservative LR drop: backbone ÷3, head ÷2

4. TRY ConvNeXtV2 FCMAE: Better pretrained weights
   - convnextv2_large.fcmae_ft_in22k_in1k if available

Goal: Push CV closer to 0.8 to match DINOv3 V5's 0.82
"""

import modal
import os

app = modal.App("convnext-large-v24-blend")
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
        "timm", "opencv-python-headless",
        "pandas", "numpy<2", "tqdm", "scikit-learn", "albumentations",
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
    timeout=14400,
    volumes={DATA_DIR: vol},
)
def train_convnext_v24():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    from torch.cuda.amp import GradScaler, autocast
    import timm
    import cv2
    import pandas as pd
    import numpy as np
    from pathlib import Path
    from tqdm import tqdm
    from sklearn.model_selection import KFold
    from sklearn.metrics import r2_score
    import gc
    import json
    import warnings
    warnings.filterwarnings("ignore")

    # Check available ConvNeXtV2 models
    print("Checking ConvNeXtV2 models available in timm...")
    convnextv2_models = [x for x in timm.list_models() if 'convnextv2' in x and 'large' in x]
    print(f"Available ConvNeXtV2 Large models: {convnextv2_models}")

    # Prefer FCMAE pretrained if available
    preferred_model = "convnextv2_large.fcmae_ft_in22k_in1k"
    fallback_model = "convnext_large.fb_in22k_ft_in1k"

    if preferred_model in timm.list_models():
        model_name = preferred_model
        print(f"Using ConvNeXtV2 FCMAE: {model_name}")
    else:
        model_name = fallback_model
        print(f"ConvNeXtV2 not available, using: {model_name}")

    # CONFIG - V24: Improved panorama + zoom jitter + ConvNeXtV2
    CONFIG = {
        "seed": 42,
        "n_folds": 1,
        "epochs": 35,  # 20@384 + 15@448 (extended high-res)
        "batch_size": 12,
        "backbone_lr": 5e-5,
        "head_lr": 1e-3,
        "weight_decay": 1e-4,
        # Progressive resize (EXTENDED high-res phase)
        "crop_size": 384,
        "crop_size_finetune": 448,
        "finetune_epochs": 15,  # Extended from 10 to 15
        # Crop jitter
        "vertical_jitter_ratio": 0.08,
        # NEW: Zoom jitter
        "zoom_jitter_range": (0.85, 1.0),  # Scale uniformly in [0.85, 1.0]
        # NEW: Seam blending
        "blend_width": 24,  # Pixels to blend at each seam (at crop resolution)
        # GeM pooling (from V23)
        "gem_p": 3.0,
        "gem_trainable": True,
        # Other
        "patience": 30,  # Increased for longer training
        "n_targets": 3,
        "hidden_dim": 512,
        "dropout": 0.1,
        "model_name": model_name,
        "drop_path_rate": 0.05,
        "backbone_warmup_epochs": 0,
        "ema_decay": 0.995,
        "ema_start_epoch": 3,
    }

    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(DATA_DIR)

    print("=" * 60)
    print("ConvNeXt V24 - Improved Panorama + Zoom Jitter")
    print("=" * 60)
    print(f"Model: {CONFIG['model_name']}")
    print("IMPROVEMENTS over V23:")
    print(f"  1. Seam blending: {CONFIG['blend_width']}px linear ramp at crop boundaries")
    print(f"  2. Zoom jitter: scale ∈ [{CONFIG['zoom_jitter_range'][0]}, {CONFIG['zoom_jitter_range'][1]}]")
    print(f"  3. Extended high-res: {CONFIG['epochs']-CONFIG['finetune_epochs']}@{CONFIG['crop_size']} + {CONFIG['finetune_epochs']}@{CONFIG['crop_size_finetune']}")
    print(f"  4. More conservative LR drop at resize: backbone ÷3, head ÷2")
    print(f"GAP + GeM pooling (from V23)")
    print(f"drop_path_rate: {CONFIG['drop_path_rate']}")
    print(f"Training {CONFIG['n_folds']} fold, {CONFIG['epochs']} epochs")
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

    class GeM(nn.Module):
        """Generalized Mean Pooling."""
        def __init__(self, p=3.0, eps=1e-6, trainable=True):
            super().__init__()
            self.eps = eps
            if trainable:
                self.p = nn.Parameter(torch.tensor(p))
            else:
                self.register_buffer('p', torch.tensor(p))

        def forward(self, x):
            x = x.clamp(min=self.eps)
            return x.pow(self.p).mean(dim=(2, 3)).pow(1.0 / self.p)

    class ConvNeXtV24(nn.Module):
        """ConvNeXt V24 with GAP + GeM pooling (same as V23)."""
        def __init__(self, model_name, n_targets=3, hidden_dim=512, dropout=0.1,
                     drop_path_rate=0.0, gem_p=3.0, gem_trainable=True):
            super().__init__()

            print(f"Loading ConvNeXt from timm: {model_name}...")
            print(f"  drop_path_rate: {drop_path_rate}")
            self.backbone = timm.create_model(
                model_name,
                pretrained=True,
                num_classes=0,
                global_pool="",
                drop_path_rate=drop_path_rate,
            )
            self.embed_dim = self.backbone.num_features
            self.n_targets = n_targets

            print(f"Backbone embed_dim: {self.embed_dim}")
            print(f"Pooling: GAP + GeM (concat) → {self.embed_dim * 2} dim")

            self.gem = GeM(p=gem_p, trainable=gem_trainable)
            print(f"GeM: p={gem_p}, trainable={gem_trainable}")

            self.head = nn.Sequential(
                nn.LayerNorm(self.embed_dim * 2),
                nn.Linear(self.embed_dim * 2, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, n_targets)
            )

            trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
            total = sum(p.numel() for p in self.parameters())
            print(f"Trainable params: {trainable:,} / {total:,}")

        def forward(self, panorama):
            feat = self.backbone(panorama)
            gap = feat.mean(dim=(2, 3))
            gem = self.gem(F.relu(feat))
            emb = torch.cat([gap, gem], dim=1)
            raw = self.head(emb)
            pred_log = F.softplus(raw)
            return {'pred_log': pred_log, 'emb': emb, 'gem_p': self.gem.p.item()}

    class EMA:
        def __init__(self, model, decay=0.995, decay_start=0.90, warmup_updates=200):
            self.decay = decay
            self.decay_start = decay_start
            self.warmup_updates = warmup_updates
            self.num_updates = 0

            self.shadow = {}
            for name, p in model.named_parameters():
                if p.data.is_floating_point():
                    self.shadow[name] = p.data.detach().clone()

        @torch.no_grad()
        def update(self, model):
            self.num_updates += 1

            if self.warmup_updates > 0 and self.num_updates < self.warmup_updates:
                t = self.num_updates / self.warmup_updates
                d = self.decay_start + t * (self.decay - self.decay_start)
            else:
                d = self.decay

            for name, p in model.named_parameters():
                if not p.data.is_floating_point():
                    continue
                if name not in self.shadow:
                    self.shadow[name] = p.data.detach().clone()
                self.shadow[name].mul_(d).add_(p.data, alpha=(1.0 - d))

        def apply_shadow(self, model):
            self.backup = {}
            for name, p in model.named_parameters():
                if not p.data.is_floating_point():
                    continue
                if name in self.shadow:
                    self.backup[name] = p.data.detach().clone()
                    p.data.copy_(self.shadow[name])

        def restore(self, model):
            for name, p in model.named_parameters():
                if name in self.backup:
                    p.data.copy_(self.backup[name])
            self.backup = {}

        def get_state_dict(self):
            return {k: v.clone() for k, v in self.shadow.items()}

    def blend_seams(panorama, blend_width):
        """
        Blend the two seams in the panorama using linear ramp.

        panorama: (H, W, 3) where W = 3 * crop_size
        blend_width: number of pixels to blend on each side of seam

        Returns: blended panorama
        """
        H, W, C = panorama.shape
        crop_w = W // 3

        # Seam 1: between left and center (at x = crop_w)
        seam1_center = crop_w
        # Seam 2: between center and right (at x = 2 * crop_w)
        seam2_center = 2 * crop_w

        # Create blend weights: linear ramp from 0 to 1
        # At seam boundary, left side has weight 1, right side has weight 0
        # Moving right, left weight decreases, right weight increases
        result = panorama.copy().astype(np.float32)

        for seam_center in [seam1_center, seam2_center]:
            x_start = max(0, seam_center - blend_width)
            x_end = min(W, seam_center + blend_width)

            for x in range(x_start, x_end):
                # Alpha: 0 at x_start, 1 at x_end
                alpha = (x - x_start) / (x_end - x_start)
                # Get the two source columns
                left_col = max(0, x_start - 1)
                right_col = min(W - 1, x_end)
                # Blend
                result[:, x, :] = (1 - alpha) * panorama[:, left_col, :] + alpha * panorama[:, right_col, :]

        return result.astype(np.uint8)

    class BiomassDatasetV24(Dataset):
        """Dataset with zoom jitter + seam blending."""
        def __init__(self, df, data_dir, crop_size=384, is_train=True,
                     vertical_jitter_ratio=0.08, zoom_jitter_range=(0.85, 1.0),
                     blend_width=24):
            self.df = df.reset_index(drop=True)
            self.data_dir = Path(data_dir)
            self.crop_size = crop_size
            self.target_cols = ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]
            self.is_train = is_train
            self.vertical_jitter_ratio = vertical_jitter_ratio
            self.zoom_jitter_range = zoom_jitter_range
            self.blend_width = blend_width

            self.mean = np.array([0.485, 0.456, 0.406])
            self.std = np.array([0.229, 0.224, 0.225])

        def __len__(self):
            return len(self.df)

        def set_crop_size(self, crop_size):
            self.crop_size = crop_size

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            img = cv2.cvtColor(cv2.imread(str(self.data_dir / row["image_path"])), cv2.COLOR_BGR2RGB)

            H, W = img.shape[:2]
            base_crop = min(H, W)

            # ZOOM JITTER: Scale the crop size
            if self.is_train:
                zoom_scale = np.random.uniform(*self.zoom_jitter_range)
                crop = int(base_crop * zoom_scale)
            else:
                crop = base_crop

            # Vertical position with jitter
            y0_base = max((H - crop) // 2, 0)
            if self.is_train:
                jitter = int(self.vertical_jitter_ratio * crop)
                y0 = np.clip(y0_base + np.random.randint(-jitter, jitter + 1), 0, max(0, H - crop))
            else:
                y0 = y0_base
            y1 = min(y0 + crop, H)

            # Horizontal positions with jitter
            if W >= 3 * crop:
                extra = W - 3 * crop
                if self.is_train:
                    s = np.random.randint(0, extra + 1)
                else:
                    s = extra // 2
                left_start = s
                center_start = s + crop
                right_start = s + 2 * crop
            else:
                left_start = 0
                center_start = max((W - crop) // 2, 0)
                right_start = max(W - crop, 0)

            # Extract and resize crops
            left_crop = cv2.resize(img[y0:y1, left_start:left_start + crop, :], (self.crop_size, self.crop_size))
            center_crop = cv2.resize(img[y0:y1, center_start:center_start + crop, :], (self.crop_size, self.crop_size))
            right_crop = cv2.resize(img[y0:y1, right_start:right_start + crop, :], (self.crop_size, self.crop_size))

            # Stitch panorama (hard concat first)
            panorama = np.concatenate([left_crop, center_crop, right_crop], axis=1)

            # SEAM BLENDING: Smooth transitions between crops
            if self.blend_width > 0:
                panorama = blend_seams(panorama, self.blend_width)

            # Augmentation: HFlip + VFlip (no Rot90)
            if self.is_train:
                if np.random.random() < 0.5:
                    panorama = np.fliplr(panorama).copy()
                if np.random.random() < 0.5:
                    panorama = np.flipud(panorama).copy()

            # Normalize
            panorama = panorama.astype(np.float32) / 255.0
            panorama = (panorama - self.mean) / self.std
            panorama = torch.from_numpy(panorama).permute(2, 0, 1).float()

            targets = torch.tensor([row[col] for col in self.target_cols], dtype=torch.float32)
            targets_log = torch.log1p(targets)
            total_log = torch.log1p(targets.sum())

            return {
                "panorama": panorama,
                "targets": targets,
                "targets_log": targets_log,
                "total_log": total_log,
            }

    def collate_fn(batch):
        panorama = torch.stack([b["panorama"] for b in batch])
        targets = torch.stack([b["targets"] for b in batch])
        targets_log = torch.stack([b["targets_log"] for b in batch])
        total_log = torch.stack([b["total_log"] for b in batch])
        return {"panorama": panorama, "targets": targets,
                "targets_log": targets_log, "total_log": total_log}

    def log_space_loss(pred_log, targets_log, total_log):
        comp_loss = F.mse_loss(pred_log, targets_log)
        pred_total_log = torch.log1p(torch.expm1(pred_log).sum(dim=1))
        total_aux = F.mse_loss(pred_total_log, total_log)
        pred_gdm_log = torch.log1p(
            torch.expm1(pred_log[:, 0]) + torch.expm1(pred_log[:, 2])
        )
        true_gdm_log = torch.log1p(
            torch.expm1(targets_log[:, 0]) + torch.expm1(targets_log[:, 2])
        )
        gdm_aux = F.mse_loss(pred_gdm_log, true_gdm_log)
        loss = 0.3 * comp_loss + 0.2 * gdm_aux + 0.5 * total_aux
        return loss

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

    def get_lr(optimizer):
        return optimizer.param_groups[0]['lr']

    def train_epoch(model, loader, optimizer, scaler, device, ema=None):
        model.train()
        total_loss = 0

        for batch in tqdm(loader, desc="Training"):
            panorama = batch["panorama"].to(device)
            targets_log = batch["targets_log"].to(device)
            total_log = batch["total_log"].to(device)

            optimizer.zero_grad()

            with autocast():
                outputs = model(panorama)
                loss = log_space_loss(outputs['pred_log'], targets_log, total_log)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            if ema is not None:
                ema.update(model)

            total_loss += loss.item()

        return {"loss": total_loss / len(loader)}

    @torch.no_grad()
    def validate(model, loader, device):
        model.eval()
        all_preds, all_targets = [], []

        for batch in tqdm(loader, desc="Validating"):
            panorama = batch["panorama"].to(device)

            with autocast():
                out = model(panorama)
                pred = torch.expm1(out['pred_log']).clamp_min(0)

            all_preds.append(pred.cpu().numpy())
            all_targets.append(batch["targets"].numpy())

        return weighted_r2_score(np.vstack(all_targets), np.vstack(all_preds))

    # Training loop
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
            BiomassDatasetV24(train_fold, data_path, CONFIG["crop_size"], True,
                             CONFIG["vertical_jitter_ratio"], CONFIG["zoom_jitter_range"],
                             CONFIG["blend_width"]),
            CONFIG["batch_size"], shuffle=True, num_workers=4, pin_memory=True,
            collate_fn=collate_fn
        )
        val_loader = DataLoader(
            BiomassDatasetV24(val_fold, data_path, CONFIG["crop_size"], False,
                             CONFIG["vertical_jitter_ratio"], CONFIG["zoom_jitter_range"],
                             blend_width=0),  # No blending for validation (consistent)
            CONFIG["batch_size"], shuffle=False, num_workers=4, pin_memory=True,
            collate_fn=collate_fn
        )

        model = ConvNeXtV24(
            CONFIG["model_name"],
            n_targets=CONFIG["n_targets"],
            hidden_dim=CONFIG["hidden_dim"],
            dropout=CONFIG["dropout"],
            drop_path_rate=CONFIG["drop_path_rate"],
            gem_p=CONFIG["gem_p"],
            gem_trainable=CONFIG["gem_trainable"],
        ).to(device)

        # Parameter groups
        backbone_params = list(model.backbone.parameters())
        head_params = [p for n, p in model.named_parameters() if not n.startswith("backbone")]

        print(f"Backbone params: {sum(p.numel() for p in backbone_params):,}")
        print(f"Head+GeM params: {sum(p.numel() for p in head_params):,}")
        print(f"Backbone LR: {CONFIG['backbone_lr']:.2e}")
        print(f"Head LR: {CONFIG['head_lr']:.2e}")

        optimizer = torch.optim.AdamW([
            {"params": backbone_params, "lr": CONFIG["backbone_lr"]},
            {"params": head_params, "lr": CONFIG["head_lr"]},
        ], weight_decay=CONFIG["weight_decay"])

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=CONFIG["epochs"], eta_min=1e-6
        )
        scaler = GradScaler()

        ema = EMA(model, decay=CONFIG["ema_decay"], decay_start=0.90, warmup_updates=200)
        print(f"EMA created (decay={CONFIG['ema_decay']}, warmup=200 updates)")

        best_r2, best_state, patience_counter = -float("inf"), None, 0
        finetune_start_epoch = CONFIG["epochs"] - CONFIG["finetune_epochs"]

        for epoch in range(CONFIG["epochs"]):
            # Progressive resize with MORE CONSERVATIVE LR drop
            if epoch == finetune_start_epoch:
                new_size = CONFIG["crop_size_finetune"]
                print(f"\n*** Progressive resize: {CONFIG['crop_size']} -> {new_size} ***")
                train_loader.dataset.set_crop_size(new_size)
                val_loader.dataset.set_crop_size(new_size)
                # MORE CONSERVATIVE: backbone ÷3, head ÷2 (not ÷4 and ÷3)
                for pg in optimizer.param_groups:
                    old_lr = pg["lr"]
                    if pg["lr"] > 1e-4:  # Head LR
                        pg["lr"] = pg["lr"] / 2
                    else:  # Backbone LR
                        pg["lr"] = pg["lr"] / 3
                    print(f"  LR: {old_lr:.2e} -> {pg['lr']:.2e}")
                print(f"  LR reduced (backbone ÷3, head ÷2) - keeping learning alive!")

            use_ema = epoch >= CONFIG["ema_start_epoch"]

            print(f"\nEpoch {epoch+1}/{CONFIG['epochs']} (LR: {get_lr(optimizer):.2e}, EMA={use_ema})")
            train_metrics = train_epoch(model, train_loader, optimizer, scaler, device, ema)

            if use_ema:
                ema.apply_shadow(model)
                val_r2, val_details = validate(model, val_loader, device)
                ema.restore(model)
            else:
                val_r2, val_details = validate(model, val_loader, device)
            scheduler.step()

            print(f"Train Loss: {train_metrics['loss']:.4f}")
            print(f"Val R2: {val_r2:.4f} {'(EMA)' if use_ema else ''}")
            print(f"  Details: {val_details}")
            print(f"  GeM p: {model.gem.p.item():.3f}")

            if val_r2 > best_r2:
                best_r2 = val_r2
                if use_ema:
                    best_state = {k: v.cpu().clone() for k, v in ema.get_state_dict().items()}
                else:
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
                print(f"  -> New best R2: {best_r2:.4f}")
            else:
                patience_counter += 1
                if patience_counter >= CONFIG["patience"]:
                    print(f"Early stopping at epoch {epoch+1}")
                    break

        if best_state:
            save_path = data_path / f"convnext_large_v24_fold{fold}.pth"
            try:
                md5_hash = save_weights_verified(best_state, save_path, vol)
                md5_manifest[f"fold{fold}"] = {
                    "file": f"convnext_large_v24_fold{fold}.pth",
                    "md5": md5_hash,
                    "r2": float(best_r2)
                }
                print(f"Fold {fold}: R2={best_r2:.4f}, MD5={md5_hash}")
                fold_results.append(best_r2)
            except Exception as e:
                print(f"Fold {fold} save FAILED: {e}")
                fold_results.append(-999)

        del model, optimizer, scheduler
        gc.collect()
        torch.cuda.empty_cache()

    # Save manifest
    manifest_path = data_path / "convnext_large_v24_manifest.json"
    manifest_data = {
        "model": "convnext_large_v24",
        "config": CONFIG,
        "fold_results": fold_results,
        "mean_r2": float(np.mean([r for r in fold_results if r > -100])),
        "files": md5_manifest
    }
    with open(manifest_path, "w") as f:
        json.dump(manifest_data, f, indent=2)
    vol.commit()

    print("\n" + "=" * 60 + "\nTRAINING COMPLETE\n" + "=" * 60)
    print(f"Fold R2: {fold_results}")
    print(f"Best R2: {manifest_data['mean_r2']:.4f}")

    return manifest_data


@app.local_entrypoint()
def main():
    result = train_convnext_v24.remote()
    print(f"\nResults: {result}")
