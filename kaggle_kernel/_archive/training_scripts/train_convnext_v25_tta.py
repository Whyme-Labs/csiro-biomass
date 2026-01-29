"""
ConvNeXt V25 - TTA + Fixed Blending + GMP + State Embedding + LLRD
===================================================================
Building on V24's 0.7735 CV, adding:

1. HORIZONTAL-OFFSET TTA: K=5 offsets averaged in log space
   - Reduces "crop position variance"
   - Expected: +0.005 to +0.02 CV

2. FIXED SEAM BLENDING: Overlap + feather at crop construction
   - Extract crops with overlap, blend during construction
   - Same blending in train/val (no distribution mismatch)

3. GAP || GeM || GMP: Add global max pooling
   - emb = concat([GAP, GeM, GMP]) → 3C dims
   - Adds another "peak-sensitive" statistic

4. STATE EMBEDDING: 16-dim embedding for State
   - Concatenated to pooled features
   - Can capture state-specific biomass patterns

5. LAYER-WISE LR DECAY (LLRD):
   - Stage4 LR = backbone_lr
   - Stage3 LR = backbone_lr * 0.7
   - Stage2 LR = backbone_lr * 0.5
   - Stem/Stage1 LR = backbone_lr * 0.3

Goal: Push CV toward 0.8 to match DINOv3 V5's 0.82
"""

import modal
import os

app = modal.App("convnext-large-v25-tta")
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
def train_convnext_v25():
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

    # CONFIG - V25: TTA + Fixed Blending + GMP + State + LLRD
    CONFIG = {
        "seed": 42,
        "n_folds": 1,
        "epochs": 35,  # 20@384 + 15@448
        "batch_size": 12,
        "backbone_lr": 5e-5,
        "head_lr": 1e-3,
        "weight_decay": 1e-4,
        # Progressive resize
        "crop_size": 384,
        "crop_size_finetune": 448,
        "finetune_epochs": 15,
        # Crop jitter
        "vertical_jitter_ratio": 0.08,
        "zoom_jitter_range": (0.85, 1.0),
        # NEW: Overlap + feather blending
        "overlap_width": 24,  # Pixels of overlap between crops
        # NEW: TTA
        "tta_offsets": 5,  # K=5 horizontal offsets
        # Pooling
        "gem_p": 3.0,
        "gem_trainable": True,
        # NEW: State embedding
        "state_embed_dim": 16,
        # NEW: Layer-wise LR decay
        "llrd_decay": 0.7,  # Each earlier stage gets LR * decay
        # Other
        "patience": 30,
        "n_targets": 3,
        "hidden_dim": 512,
        "dropout": 0.1,
        "model_name": "convnext_large.fb_in22k_ft_in1k",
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
    print("ConvNeXt V25 - TTA + Fixed Blending + GMP + State + LLRD")
    print("=" * 60)
    print(f"Model: {CONFIG['model_name']}")
    print("IMPROVEMENTS over V24:")
    print(f"  1. Horizontal-offset TTA: K={CONFIG['tta_offsets']} offsets, avg in log space")
    print(f"  2. Fixed seam blending: {CONFIG['overlap_width']}px overlap + feather")
    print(f"  3. GAP || GeM || GMP pooling (3C dims)")
    print(f"  4. State embedding: {CONFIG['state_embed_dim']}-dim")
    print(f"  5. Layer-wise LR decay: {CONFIG['llrd_decay']}")
    print(f"Progressive resize: {CONFIG['epochs']-CONFIG['finetune_epochs']}@{CONFIG['crop_size']} + {CONFIG['finetune_epochs']}@{CONFIG['crop_size_finetune']}")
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

    # Create state mapping
    states = sorted(train_df["State"].unique())
    state_to_id = {s: i for i, s in enumerate(states)}
    n_states = len(states)
    print(f"Total training images: {len(train_df)}")
    print(f"States ({n_states}): {states}")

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

    class ConvNeXtV25(nn.Module):
        """ConvNeXt V25 with GAP + GeM + GMP pooling and State embedding."""
        def __init__(self, model_name, n_targets=3, hidden_dim=512, dropout=0.1,
                     drop_path_rate=0.0, gem_p=3.0, gem_trainable=True,
                     n_states=4, state_embed_dim=16):
            super().__init__()

            print(f"Loading ConvNeXt from timm: {model_name}...")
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
            print(f"Pooling: GAP + GeM + GMP (concat) → {self.embed_dim * 3} dim")

            self.gem = GeM(p=gem_p, trainable=gem_trainable)

            # State embedding
            self.state_embed = nn.Embedding(n_states, state_embed_dim)
            print(f"State embedding: {n_states} states → {state_embed_dim} dim")

            # MLP head - takes GAP + GeM + GMP (3C) + state_embed
            head_input_dim = self.embed_dim * 3 + state_embed_dim
            print(f"Head input: {head_input_dim} dim")

            self.head = nn.Sequential(
                nn.LayerNorm(head_input_dim),
                nn.Linear(head_input_dim, hidden_dim),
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

        def forward(self, panorama, state_ids):
            # Get spatial features
            feat = self.backbone(panorama)

            # Triple pooling: GAP + GeM + GMP
            gap = feat.mean(dim=(2, 3))  # Global Average Pool
            gem = self.gem(F.relu(feat))  # Generalized Mean Pool (needs non-negative)
            gmp = feat.amax(dim=(2, 3))   # Global Max Pool

            # State embedding
            state_emb = self.state_embed(state_ids)

            # Concatenate all
            emb = torch.cat([gap, gem, gmp, state_emb], dim=1)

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

    def build_panorama_with_overlap(img, crop_size, h_offset, v_offset, overlap_width, is_train=True):
        """
        Build panorama with overlap + feather blending.

        Args:
            img: (H, W, 3) RGB image
            crop_size: output size for each crop
            h_offset: horizontal offset ratio (0-1) for training jitter
            v_offset: vertical offset in pixels
            overlap_width: pixels of overlap between crops
            is_train: whether to apply training augmentation

        Returns:
            panorama: (crop_size, 3*crop_size, 3) stitched panorama
        """
        H, W = img.shape[:2]
        crop = min(H, W)

        # Zoom jitter for training
        if is_train:
            zoom_scale = np.random.uniform(0.85, 1.0)
            crop = int(crop * zoom_scale)

        # Vertical position
        y0_base = max((H - crop) // 2, 0)
        y0 = np.clip(y0_base + v_offset, 0, max(0, H - crop))
        y1 = min(y0 + crop, H)

        # Horizontal positions with overlap
        ov = overlap_width
        if W >= 3 * crop - 2 * ov:
            # Enough width for overlapping crops
            extra = W - (3 * crop - 2 * ov)
            s = int(h_offset * extra)

            left_start = s
            center_start = s + crop - ov
            right_start = center_start + crop - ov
        else:
            # Not enough width, fall back to non-overlapping
            left_start = 0
            center_start = max((W - crop) // 2, 0)
            right_start = max(W - crop, 0)
            ov = 0  # No overlap in this case

        # Extract crops
        left_crop = cv2.resize(img[y0:y1, left_start:left_start + crop, :], (crop_size, crop_size))
        center_crop = cv2.resize(img[y0:y1, center_start:center_start + crop, :], (crop_size, crop_size))
        right_crop = cv2.resize(img[y0:y1, right_start:right_start + crop, :], (crop_size, crop_size))

        # Convert to float for blending
        left_crop = left_crop.astype(np.float32)
        center_crop = center_crop.astype(np.float32)
        right_crop = right_crop.astype(np.float32)

        # Calculate blend width in output resolution
        if ov > 0:
            blend_w = int(ov * crop_size / crop)
        else:
            blend_w = 0

        # Create panorama with feather blending
        panorama = np.zeros((crop_size, crop_size * 3, 3), dtype=np.float32)

        if blend_w > 0:
            # Left crop (full)
            panorama[:, :crop_size, :] = left_crop

            # Center crop with left blend
            for x in range(blend_w):
                alpha = x / blend_w
                panorama[:, crop_size + x, :] = (1 - alpha) * left_crop[:, crop_size - blend_w + x, :] + alpha * center_crop[:, x, :]
            panorama[:, crop_size + blend_w:crop_size * 2 - blend_w, :] = center_crop[:, blend_w:crop_size - blend_w, :]

            # Right crop with center blend
            for x in range(blend_w):
                alpha = x / blend_w
                panorama[:, crop_size * 2 - blend_w + x, :] = (1 - alpha) * center_crop[:, crop_size - blend_w + x, :] + alpha * right_crop[:, x, :]
            panorama[:, crop_size * 2:, :] = right_crop[:, blend_w:, :]
            panorama[:, crop_size * 3 - blend_w:, :] = right_crop[:, crop_size - blend_w:, :]
        else:
            # Simple concatenation (no overlap)
            panorama[:, :crop_size, :] = left_crop
            panorama[:, crop_size:crop_size*2, :] = center_crop
            panorama[:, crop_size*2:, :] = right_crop

        return panorama.astype(np.uint8)

    class BiomassDatasetV25(Dataset):
        """Dataset with overlap + feather blending and state IDs."""
        def __init__(self, df, data_dir, crop_size=384, is_train=True,
                     vertical_jitter_ratio=0.08, overlap_width=24, state_to_id=None):
            self.df = df.reset_index(drop=True)
            self.data_dir = Path(data_dir)
            self.crop_size = crop_size
            self.target_cols = ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]
            self.is_train = is_train
            self.vertical_jitter_ratio = vertical_jitter_ratio
            self.overlap_width = overlap_width
            self.state_to_id = state_to_id or {}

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
            crop = min(H, W)

            # Random offsets for training
            if self.is_train:
                h_offset = np.random.random()
                jitter = int(self.vertical_jitter_ratio * crop)
                v_offset = np.random.randint(-jitter, jitter + 1)
            else:
                h_offset = 0.5  # Center
                v_offset = 0

            # Build panorama with overlap blending
            panorama = build_panorama_with_overlap(
                img, self.crop_size, h_offset, v_offset,
                self.overlap_width, self.is_train
            )

            # Augmentation: HFlip + VFlip
            if self.is_train:
                if np.random.random() < 0.5:
                    panorama = np.fliplr(panorama).copy()
                if np.random.random() < 0.5:
                    panorama = np.flipud(panorama).copy()

            # Normalize
            panorama = panorama.astype(np.float32) / 255.0
            panorama = (panorama - self.mean) / self.std
            panorama = torch.from_numpy(panorama).permute(2, 0, 1).float()

            # State ID
            state_id = self.state_to_id.get(row["State"], 0)

            targets = torch.tensor([row[col] for col in self.target_cols], dtype=torch.float32)
            targets_log = torch.log1p(targets)
            total_log = torch.log1p(targets.sum())

            return {
                "panorama": panorama,
                "state_id": state_id,
                "targets": targets,
                "targets_log": targets_log,
                "total_log": total_log,
                "image_path": row["image_path"],
            }

    def collate_fn(batch):
        panorama = torch.stack([b["panorama"] for b in batch])
        state_ids = torch.tensor([b["state_id"] for b in batch], dtype=torch.long)
        targets = torch.stack([b["targets"] for b in batch])
        targets_log = torch.stack([b["targets_log"] for b in batch])
        total_log = torch.stack([b["total_log"] for b in batch])
        return {"panorama": panorama, "state_ids": state_ids, "targets": targets,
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

    def get_param_groups_with_llrd(model, backbone_lr, head_lr, llrd_decay, weight_decay):
        """Create parameter groups with layer-wise LR decay for ConvNeXt."""
        param_groups = []

        # ConvNeXt stages: stem, stages[0-3]
        # Stage4 (stages.3) = backbone_lr
        # Stage3 (stages.2) = backbone_lr * decay
        # Stage2 (stages.1) = backbone_lr * decay^2
        # Stage1 (stages.0) = backbone_lr * decay^3
        # Stem = backbone_lr * decay^4

        stage_lrs = {
            'stages.3': backbone_lr,
            'stages.2': backbone_lr * llrd_decay,
            'stages.1': backbone_lr * (llrd_decay ** 2),
            'stages.0': backbone_lr * (llrd_decay ** 3),
            'stem': backbone_lr * (llrd_decay ** 4),
            'downsample_layers': backbone_lr * (llrd_decay ** 3),  # Treat as early stages
        }

        # Group backbone parameters by stage
        backbone_params = {}
        for name, param in model.backbone.named_parameters():
            if not param.requires_grad:
                continue
            # Find which stage this param belongs to
            matched_stage = None
            for stage_key in stage_lrs:
                if stage_key in name:
                    matched_stage = stage_key
                    break
            if matched_stage is None:
                matched_stage = 'stages.3'  # Default to highest LR
            if matched_stage not in backbone_params:
                backbone_params[matched_stage] = []
            backbone_params[matched_stage].append(param)

        # Add backbone param groups
        for stage_key, params in backbone_params.items():
            if params:
                lr = stage_lrs.get(stage_key, backbone_lr)
                param_groups.append({
                    "params": params,
                    "lr": lr,
                    "weight_decay": weight_decay,
                    "name": f"backbone.{stage_key}"
                })
                print(f"  {stage_key}: {sum(p.numel() for p in params):,} params, LR={lr:.2e}")

        # Head parameters (gem, state_embed, head)
        head_params = []
        for name, param in model.named_parameters():
            if not name.startswith("backbone") and param.requires_grad:
                head_params.append(param)

        if head_params:
            param_groups.append({
                "params": head_params,
                "lr": head_lr,
                "weight_decay": weight_decay,
                "name": "head"
            })
            print(f"  head: {sum(p.numel() for p in head_params):,} params, LR={head_lr:.2e}")

        return param_groups

    def train_epoch(model, loader, optimizer, scaler, device, ema=None):
        model.train()
        total_loss = 0

        for batch in tqdm(loader, desc="Training"):
            panorama = batch["panorama"].to(device)
            state_ids = batch["state_ids"].to(device)
            targets_log = batch["targets_log"].to(device)
            total_log = batch["total_log"].to(device)

            optimizer.zero_grad()

            with autocast():
                outputs = model(panorama, state_ids)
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
    def validate_with_tta(model, val_df, data_path, device, crop_size, state_to_id,
                          overlap_width, n_offsets=5):
        """Validate with horizontal-offset TTA."""
        model.eval()

        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])

        all_preds = []
        all_targets = []

        for idx in tqdm(range(len(val_df)), desc=f"Validating (TTA K={n_offsets})"):
            row = val_df.iloc[idx]
            img = cv2.cvtColor(cv2.imread(str(data_path / row["image_path"])), cv2.COLOR_BGR2RGB)

            # Collect predictions from K offsets
            pred_logs = []
            for k in range(n_offsets):
                h_offset = k / (n_offsets - 1) if n_offsets > 1 else 0.5

                # Build panorama
                panorama = build_panorama_with_overlap(
                    img, crop_size, h_offset, v_offset=0,
                    overlap_width=overlap_width, is_train=False
                )

                # Normalize
                panorama = panorama.astype(np.float32) / 255.0
                panorama = (panorama - mean) / std
                panorama = torch.from_numpy(panorama).permute(2, 0, 1).float()
                panorama = panorama.unsqueeze(0).to(device)

                state_id = torch.tensor([state_to_id.get(row["State"], 0)], dtype=torch.long).to(device)

                with autocast():
                    out = model(panorama, state_id)
                    pred_logs.append(out['pred_log'].cpu())

            # Average in log space, then convert to linear
            avg_pred_log = torch.stack(pred_logs).mean(dim=0)
            pred = torch.expm1(avg_pred_log).clamp_min(0)

            all_preds.append(pred.numpy())

            targets = np.array([row["Dry_Clover_g"], row["Dry_Dead_g"], row["Dry_Green_g"]])
            all_targets.append(targets)

        return weighted_r2_score(np.vstack(all_targets), np.vstack(all_preds))

    @torch.no_grad()
    def validate_simple(model, loader, device):
        """Simple validation without TTA (for faster training loops)."""
        model.eval()
        all_preds, all_targets = [], []

        for batch in tqdm(loader, desc="Validating"):
            panorama = batch["panorama"].to(device)
            state_ids = batch["state_ids"].to(device)

            with autocast():
                out = model(panorama, state_ids)
                pred = torch.expm1(out['pred_log']).clamp_min(0)

            all_preds.append(pred.cpu().numpy())
            all_targets.append(batch["targets"].numpy())

        return weighted_r2_score(np.vstack(all_targets), np.vstack(all_preds))

    # Training loop
    kfold = KFold(n_splits=5, shuffle=True, random_state=CONFIG["seed"])
    fold_results = []
    fold_results_tta = []
    md5_manifest = {}

    for fold, (train_idx, val_idx) in enumerate(kfold.split(train_df)):
        if fold >= CONFIG["n_folds"]:
            break

        print(f"\n{'='*60}\nFOLD {fold}\n{'='*60}")
        train_fold = train_df.iloc[train_idx]
        val_fold = train_df.iloc[val_idx]

        train_loader = DataLoader(
            BiomassDatasetV25(train_fold, data_path, CONFIG["crop_size"], True,
                             CONFIG["vertical_jitter_ratio"], CONFIG["overlap_width"],
                             state_to_id),
            CONFIG["batch_size"], shuffle=True, num_workers=4, pin_memory=True,
            collate_fn=collate_fn
        )
        val_loader = DataLoader(
            BiomassDatasetV25(val_fold, data_path, CONFIG["crop_size"], False,
                             CONFIG["vertical_jitter_ratio"], CONFIG["overlap_width"],
                             state_to_id),
            CONFIG["batch_size"], shuffle=False, num_workers=4, pin_memory=True,
            collate_fn=collate_fn
        )

        model = ConvNeXtV25(
            CONFIG["model_name"],
            n_targets=CONFIG["n_targets"],
            hidden_dim=CONFIG["hidden_dim"],
            dropout=CONFIG["dropout"],
            drop_path_rate=CONFIG["drop_path_rate"],
            gem_p=CONFIG["gem_p"],
            gem_trainable=CONFIG["gem_trainable"],
            n_states=n_states,
            state_embed_dim=CONFIG["state_embed_dim"],
        ).to(device)

        # Create optimizer with layer-wise LR decay
        print("Parameter groups with LLRD:")
        param_groups = get_param_groups_with_llrd(
            model, CONFIG["backbone_lr"], CONFIG["head_lr"],
            CONFIG["llrd_decay"], CONFIG["weight_decay"]
        )
        optimizer = torch.optim.AdamW(param_groups)

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=CONFIG["epochs"], eta_min=1e-6
        )
        scaler = GradScaler()

        ema = EMA(model, decay=CONFIG["ema_decay"], decay_start=0.90, warmup_updates=200)
        print(f"EMA created (decay={CONFIG['ema_decay']}, warmup=200 updates)")

        best_r2, best_state, patience_counter = -float("inf"), None, 0
        finetune_start_epoch = CONFIG["epochs"] - CONFIG["finetune_epochs"]

        for epoch in range(CONFIG["epochs"]):
            # Progressive resize
            if epoch == finetune_start_epoch:
                new_size = CONFIG["crop_size_finetune"]
                print(f"\n*** Progressive resize: {CONFIG['crop_size']} -> {new_size} ***")
                train_loader.dataset.set_crop_size(new_size)
                val_loader.dataset.set_crop_size(new_size)
                for pg in optimizer.param_groups:
                    old_lr = pg["lr"]
                    if pg["lr"] > 1e-4:
                        pg["lr"] = pg["lr"] / 2
                    else:
                        pg["lr"] = pg["lr"] / 3
                print(f"  LR reduced (backbone ÷3, head ÷2)")

            use_ema = epoch >= CONFIG["ema_start_epoch"]

            print(f"\nEpoch {epoch+1}/{CONFIG['epochs']} (EMA={use_ema})")
            train_metrics = train_epoch(model, train_loader, optimizer, scaler, device, ema)

            if use_ema:
                ema.apply_shadow(model)
                val_r2, val_details = validate_simple(model, val_loader, device)
                ema.restore(model)
            else:
                val_r2, val_details = validate_simple(model, val_loader, device)
            scheduler.step()

            print(f"Train Loss: {train_metrics['loss']:.4f}")
            print(f"Val R2: {val_r2:.4f} {'(EMA)' if use_ema else ''}")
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

        # Final evaluation with TTA
        if best_state:
            model.load_state_dict(best_state)
            print(f"\nFinal evaluation with TTA (K={CONFIG['tta_offsets']})...")
            val_r2_tta, val_details_tta = validate_with_tta(
                model, val_fold, data_path, device,
                CONFIG["crop_size_finetune"], state_to_id,
                CONFIG["overlap_width"], CONFIG["tta_offsets"]
            )
            print(f"Val R2 (no TTA): {best_r2:.4f}")
            print(f"Val R2 (TTA K={CONFIG['tta_offsets']}): {val_r2_tta:.4f}")
            print(f"TTA improvement: {val_r2_tta - best_r2:+.4f}")

            save_path = data_path / f"convnext_large_v25_fold{fold}.pth"
            try:
                md5_hash = save_weights_verified(best_state, save_path, vol)
                md5_manifest[f"fold{fold}"] = {
                    "file": f"convnext_large_v25_fold{fold}.pth",
                    "md5": md5_hash,
                    "r2": float(best_r2),
                    "r2_tta": float(val_r2_tta)
                }
                print(f"Fold {fold}: R2={best_r2:.4f}, R2_TTA={val_r2_tta:.4f}")
                fold_results.append(best_r2)
                fold_results_tta.append(val_r2_tta)
            except Exception as e:
                print(f"Fold {fold} save FAILED: {e}")
                fold_results.append(-999)
                fold_results_tta.append(-999)

        del model, optimizer, scheduler
        gc.collect()
        torch.cuda.empty_cache()

    # Save manifest
    manifest_path = data_path / "convnext_large_v25_manifest.json"
    manifest_data = {
        "model": "convnext_large_v25",
        "config": CONFIG,
        "fold_results": fold_results,
        "fold_results_tta": fold_results_tta,
        "mean_r2": float(np.mean([r for r in fold_results if r > -100])),
        "mean_r2_tta": float(np.mean([r for r in fold_results_tta if r > -100])),
        "files": md5_manifest
    }
    with open(manifest_path, "w") as f:
        json.dump(manifest_data, f, indent=2)
    vol.commit()

    print("\n" + "=" * 60 + "\nTRAINING COMPLETE\n" + "=" * 60)
    print(f"Fold R2 (no TTA): {fold_results}")
    print(f"Fold R2 (TTA): {fold_results_tta}")
    print(f"Best R2: {manifest_data['mean_r2']:.4f}")
    print(f"Best R2 (TTA): {manifest_data['mean_r2_tta']:.4f}")

    return manifest_data


@app.local_entrypoint()
def main():
    result = train_convnext_v25.remote()
    print(f"\nResults: {result}")
