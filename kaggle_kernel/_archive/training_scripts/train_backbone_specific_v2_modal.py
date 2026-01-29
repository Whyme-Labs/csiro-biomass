"""
Backbone-Specific Architectures V2 - Fixed Version
===================================================
Fixes from V1:
1. Inline model definitions instead of exec() - avoids scope issues
2. Simpler ConvNeXt architecture - no FPN, just multi-stage pooling
3. Added einops dependency for RADIO
4. Better error handling

Test 1 fold each. Only train all folds if CV > 0.83 (beats DINOv3).
"""

import modal
import os

# Modal setup
vol = modal.Volume.from_name("biomass-data", create_if_missing=True)
DATA_DIR = "/data"

image = (
    modal.Image.debian_slim(python_version="3.10")
    .pip_install(
        "torch>=2.0.0",
        "torchvision",
        "timm>=1.0.0",
        "transformers>=4.40.0",
        "pandas",
        "numpy",
        "opencv-python-headless",
        "scikit-learn",
        "tqdm",
        "albumentations",
        "einops",  # Added for RADIO
    )
)

app = modal.App("backbone-specific-v2", image=image)


@app.function(
    gpu="A100",
    timeout=7200,
    volumes={DATA_DIR: vol},
)
def train_all_backbones():
    """Train all backbone-specific architectures."""

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    import timm
    import pandas as pd
    import numpy as np
    import cv2
    from pathlib import Path
    from sklearn.model_selection import KFold
    from tqdm import tqdm
    import json
    import gc

    device = torch.device("cuda")
    data_dir = Path(DATA_DIR)

    # Baseline to beat
    BASELINE_R2 = 0.8310  # DINOv3 Joint GrassClover

    # ========================================================================
    # Dataset
    # ========================================================================
    class BiomassDataset3Stream(Dataset):
        """Dataset that returns left, center, right crops."""

        def __init__(self, df, data_dir, img_size=448, augment=False):
            self.df = df.reset_index(drop=True)
            self.data_dir = Path(data_dir)
            self.img_size = img_size
            self.augment = augment
            self.mean = np.array([0.485, 0.456, 0.406])
            self.std = np.array([0.229, 0.224, 0.225])

        def __len__(self):
            return len(self.df)

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            img_path = self.data_dir / row["image_path"]

            img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
            H, W = img.shape[:2]

            # Extract 3 crops
            if W >= 2 * H:
                crop_size = H
                left = img[:, :crop_size, :]
                center_start = (W - crop_size) // 2
                center = img[:, center_start:center_start + crop_size, :]
                right = img[:, W - crop_size:, :]
            else:
                left = center = right = img

            def process(crop):
                crop = cv2.resize(crop, (self.img_size, self.img_size))
                if self.augment and np.random.random() > 0.5:
                    crop = np.fliplr(crop).copy()
                crop = crop.astype(np.float32) / 255.0
                crop = (crop - self.mean) / self.std
                return torch.from_numpy(crop.transpose(2, 0, 1)).float()

            targets = torch.tensor([
                row["Dry_Clover_g"],
                row["Dry_Dead_g"],
                row["Dry_Green_g"],
            ], dtype=torch.float32)

            return {
                "left": process(left),
                "center": process(center),
                "right": process(right),
                "targets": targets,
            }

    # ========================================================================
    # EVA-02 Architecture: Multi-Layer Feature Aggregation
    # ========================================================================
    class EVA02MultiLayerHead(nn.Module):
        """EVA-02 with multi-layer feature aggregation."""

        def __init__(self, n_targets=3, hidden_dim=512, dropout=0.1,
                     layer_indices=[-4, -3, -2, -1]):
            super().__init__()

            # Load EVA-02 Large
            self.backbone = timm.create_model(
                "eva02_large_patch14_448.mim_m38m_ft_in22k_in1k",
                pretrained=True,
                num_classes=0,
            )

            if self.backbone is None:
                raise RuntimeError("Failed to create EVA-02 model!")

            self.embed_dim = self.backbone.embed_dim  # 1024
            self.layer_indices = layer_indices
            self.num_layers = len(layer_indices)

            print(f"EVA-02 embed_dim: {self.embed_dim}")

            # Learned layer weights
            self.layer_weights = nn.Parameter(torch.ones(self.num_layers) / self.num_layers)

            # Project each layer's features
            self.layer_projs = nn.ModuleList([
                nn.Sequential(
                    nn.LayerNorm(self.embed_dim),
                    nn.Linear(self.embed_dim, hidden_dim),
                    nn.GELU(),
                ) for _ in range(self.num_layers)
            ])

            # Spatial attention for patch tokens
            self.spatial_attn = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 4),
                nn.GELU(),
                nn.Linear(hidden_dim // 4, 1),
            )

            # Final aggregation: CLS + weighted spatial = 2 * hidden_dim
            pooled_dim = hidden_dim * 2

            # Regression head
            self.head = nn.Sequential(
                nn.LayerNorm(pooled_dim),
                nn.Linear(pooled_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_targets),
            )

            # Freeze early layers
            self._setup_freezing()

        def _setup_freezing(self):
            for param in self.backbone.patch_embed.parameters():
                param.requires_grad = False

            num_blocks = len(self.backbone.blocks)
            for i, block in enumerate(self.backbone.blocks):
                if i < num_blocks - 6:
                    for param in block.parameters():
                        param.requires_grad = False

        def forward(self, x):
            # Get intermediate features - handle different timm API versions
            x = self.backbone.patch_embed(x)

            # Handle pos_embed (different methods in different versions)
            if hasattr(self.backbone, '_pos_embed') and callable(self.backbone._pos_embed):
                x = self.backbone._pos_embed(x)
            elif hasattr(self.backbone, 'pos_embed') and self.backbone.pos_embed is not None:
                x = x + self.backbone.pos_embed

            # patch_drop may not exist in all versions
            if hasattr(self.backbone, 'patch_drop') and self.backbone.patch_drop is not None:
                x = self.backbone.patch_drop(x)

            # norm_pre may not exist
            if hasattr(self.backbone, 'norm_pre') and self.backbone.norm_pre is not None:
                x = self.backbone.norm_pre(x)

            # Collect features from specified layers
            layer_features = []
            num_blocks = len(self.backbone.blocks)

            for i, block in enumerate(self.backbone.blocks):
                x = block(x)
                layer_idx = i - num_blocks
                if layer_idx in self.layer_indices:
                    layer_features.append(x)

            x = self.backbone.norm(x)

            while len(layer_features) < self.num_layers:
                layer_features.append(x)

            # Normalize layer weights
            weights = F.softmax(self.layer_weights, dim=0)

            # Process each layer
            cls_features = []
            spatial_features = []

            for i, (feat, proj) in enumerate(zip(layer_features, self.layer_projs)):
                proj_feat = proj(feat)
                cls_features.append(proj_feat[:, 0] * weights[i])
                spatial_features.append(proj_feat[:, 1:] * weights[i])

            cls_combined = sum(cls_features)
            spatial_combined = sum(spatial_features)

            attn_logits = self.spatial_attn(spatial_combined)
            attn_weights = F.softmax(attn_logits, dim=1)
            spatial_pooled = (attn_weights * spatial_combined).sum(dim=1)

            pooled = torch.cat([cls_combined, spatial_pooled], dim=1)

            return self.head(pooled)

    # ========================================================================
    # SigLIP Architecture: Simple but effective (Vision-Language Contrastive)
    # ========================================================================
    # NOTE: ConvNeXt removed - extensive testing shows huge CV-LB gap (0.21)
    # Self-supervised ViTs (DINOv3, EVA-02) have smaller gap (~0.10)
    class SigLIPHead(nn.Module):
        """SigLIP with simple CLS + spatial pooling."""

        def __init__(self, model_name="vit_so400m_patch14_siglip_384",
                     n_targets=3, hidden_dim=512, dropout=0.1):
            super().__init__()

            self.backbone = timm.create_model(
                model_name,
                pretrained=True,
                num_classes=0,
            )

            if self.backbone is None:
                raise RuntimeError("Failed to create SigLIP model!")

            self.embed_dim = self.backbone.embed_dim
            print(f"SigLIP embed_dim: {self.embed_dim}")

            # Simple head
            self.head = nn.Sequential(
                nn.LayerNorm(self.embed_dim),
                nn.Linear(self.embed_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, n_targets),
            )

            self._setup_freezing()

        def _setup_freezing(self):
            for param in self.backbone.patch_embed.parameters():
                param.requires_grad = False

            if hasattr(self.backbone, 'blocks'):
                num_blocks = len(self.backbone.blocks)
                for i, block in enumerate(self.backbone.blocks):
                    if i < num_blocks - 4:
                        for param in block.parameters():
                            param.requires_grad = False

        def forward(self, x):
            x = self.backbone.forward_features(x)
            # Use global pool
            if x.dim() == 3:
                x = x.mean(dim=1)
            return self.head(x)

    # ========================================================================
    # 3-Stream Wrapper
    # ========================================================================
    class ThreeStreamWrapper(nn.Module):
        """Wraps a single-view backbone for 3-stream inference."""

        def __init__(self, backbone, n_targets=3, img_size=384):
            super().__init__()
            self.backbone = backbone
            self.n_targets = n_targets

            # Get output dim from head using correct image size
            dummy = torch.randn(1, 3, img_size, img_size)
            with torch.no_grad():
                out = backbone(dummy)
            self.out_dim = out.shape[1]

            # Variance prediction
            self.logvar_head = nn.Linear(self.out_dim, n_targets)

        def forward(self, left, center, right):
            pred_left = self.backbone(left)
            pred_center = self.backbone(center)
            pred_right = self.backbone(right)

            # Variance-weighted fusion
            logvar_left = torch.clamp(self.logvar_head(pred_left), -6, 3)
            logvar_center = torch.clamp(self.logvar_head(pred_center), -6, 3)
            logvar_right = torch.clamp(self.logvar_head(pred_right), -6, 3)

            w_left = torch.exp(-logvar_left)
            w_center = torch.exp(-logvar_center)
            w_right = torch.exp(-logvar_right)
            w_sum = w_left + w_center + w_right + 1e-6

            pred_fused = (w_left * pred_left + w_center * pred_center + w_right * pred_right) / w_sum

            return pred_fused

    # ========================================================================
    # Training Functions
    # ========================================================================
    def train_epoch(model, loader, optimizer, device, scaler):
        model.train()
        total_loss = 0

        for batch in tqdm(loader, desc="Training"):
            left = batch["left"].to(device)
            center = batch["center"].to(device)
            right = batch["right"].to(device)
            targets = batch["targets"].to(device)

            optimizer.zero_grad()

            with torch.cuda.amp.autocast():
                preds = model(left, center, right)
                loss = F.mse_loss(preds, targets)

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
        all_preds = []
        all_targets = []

        for batch in tqdm(loader, desc="Validating"):
            left = batch["left"].to(device)
            center = batch["center"].to(device)
            right = batch["right"].to(device)
            targets = batch["targets"]

            with torch.cuda.amp.autocast():
                preds = model(left, center, right)

            all_preds.append(preds.cpu())
            all_targets.append(targets)

        preds = torch.cat(all_preds, dim=0).numpy()
        targets = torch.cat(all_targets, dim=0).numpy()

        preds = np.clip(preds, 0, None)

        ss_res = ((targets - preds) ** 2).sum()
        ss_tot = ((targets - targets.mean(axis=0)) ** 2).sum()
        r2 = 1 - ss_res / ss_tot

        return r2

    def train_backbone(backbone_name, backbone_fn, config, data_dir, device):
        """Train a backbone and return best R2 score."""
        print(f"\n{'='*60}")
        print(f"Training: {backbone_name}")
        print(f"{'='*60}")

        # Load data
        raw_df = pd.read_csv(data_dir / "train.csv")

        # Pivot long format to wide format
        data_list = []
        for img_path in raw_df["image_path"].unique():
            img_rows = raw_df[raw_df["image_path"] == img_path]
            row_data = {"image_path": img_path}
            for _, row in img_rows.iterrows():
                row_data[row["target_name"]] = row["target"]
            if all(t in row_data for t in ["Dry_Clover_g", "Dry_Dead_g", "Dry_Green_g"]):
                data_list.append(row_data)

        img_df = pd.DataFrame(data_list)
        print(f"Training images: {len(img_df)}")

        # Split
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        train_idx, val_idx = next(iter(kf.split(img_df)))

        train_df = img_df.iloc[train_idx]
        val_df = img_df.iloc[val_idx]
        print(f"Train: {len(train_df)}, Val: {len(val_df)}")

        # Create dataloaders
        train_ds = BiomassDataset3Stream(train_df, data_dir, config["img_size"], augment=True)
        val_ds = BiomassDataset3Stream(val_df, data_dir, config["img_size"], augment=False)

        train_loader = DataLoader(train_ds, batch_size=config["batch_size"], shuffle=True, num_workers=4)
        val_loader = DataLoader(val_ds, batch_size=config["batch_size"], shuffle=False, num_workers=4)

        # Create model
        backbone_kwargs = config.get("backbone_kwargs", {})
        backbone = backbone_fn(
            n_targets=config["n_targets"],
            hidden_dim=config["hidden_dim"],
            dropout=config["dropout"],
            **backbone_kwargs
        )

        model = ThreeStreamWrapper(backbone, config["n_targets"], img_size=config["img_size"])
        model = model.to(device)

        # Optimizer
        backbone_params = [p for n, p in model.named_parameters()
                         if "backbone" in n and p.requires_grad]
        head_params = [p for n, p in model.named_parameters()
                      if "backbone" not in n and p.requires_grad]

        print(f"Backbone params: {sum(p.numel() for p in backbone_params):,}")
        print(f"Head params: {sum(p.numel() for p in head_params):,}")

        optimizer = torch.optim.AdamW([
            {"params": backbone_params, "lr": config["backbone_lr"]},
            {"params": head_params, "lr": config["head_lr"]},
        ], weight_decay=config["weight_decay"])

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config["epochs"], eta_min=1e-7
        )

        scaler = torch.cuda.amp.GradScaler()

        best_r2 = -float("inf")
        best_state = None
        patience_counter = 0

        for epoch in range(config["epochs"]):
            print(f"\nEpoch {epoch + 1}/{config['epochs']}")

            train_loss = train_epoch(model, train_loader, optimizer, device, scaler)
            val_r2 = validate(model, val_loader, device)

            scheduler.step()

            print(f"  Train Loss: {train_loss:.4f}")
            print(f"  Val R2: {val_r2:.4f}")

            if val_r2 > best_r2:
                best_r2 = val_r2
                patience_counter = 0
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                print(f"  New best! R2 = {best_r2:.4f}")
            else:
                patience_counter += 1
                if patience_counter >= config["patience"]:
                    print(f"  Early stopping at epoch {epoch + 1}")
                    break

        return best_r2, best_state

    # ========================================================================
    # Run Training - ONLY Self-Supervised ViTs (no ConvNeXt - huge CV-LB gap!)
    # ========================================================================
    # Key insight from experiments:
    # - ConvNeXt: CV=0.77 → LB=0.56 (0.21 gap!) - Not worth trying
    # - DINOv3: CV=0.82 → LB=0.72 (0.10 gap) - Self-supervised ViTs generalize better!

    results = {}

    # 1. EVA-02 Multi-Layer (MIM pretrained - self-supervised)
    print("\n" + "="*60)
    print("1. EVA-02 Multi-Layer (MIM - Self-Supervised)")
    print("="*60)

    eva02_config = {
        "img_size": 448,
        "batch_size": 4,
        "epochs": 20,
        "patience": 7,
        "backbone_lr": 1e-5,
        "head_lr": 1e-3,
        "weight_decay": 1e-5,
        "n_targets": 3,
        "hidden_dim": 512,
        "dropout": 0.1,
        "backbone_kwargs": {
            "layer_indices": [-4, -3, -2, -1],
        }
    }

    try:
        eva02_r2, eva02_state = train_backbone(
            "EVA02-MultiLayer",
            EVA02MultiLayerHead,
            eva02_config,
            data_dir,
            device
        )
        results["eva02_multilayer"] = {
            "r2": float(eva02_r2),
            "config": {k: v for k, v in eva02_config.items() if k != "backbone_kwargs"},
            "beats_baseline": bool(eva02_r2 > BASELINE_R2)
        }

        if eva02_r2 > BASELINE_R2:
            save_path = data_dir / "eva02_multilayer_fold0.pth"
            torch.save(eva02_state, save_path)
            vol.commit()
            print(f"\n*** EVA02 BEATS BASELINE! R2={eva02_r2:.4f} > {BASELINE_R2:.4f} ***")
        else:
            print(f"\nEVA02 R2={eva02_r2:.4f} < baseline {BASELINE_R2:.4f}")

    except Exception as e:
        import traceback
        print(f"EVA02 failed: {e}")
        traceback.print_exc()
        results["eva02_multilayer"] = {"error": str(e)}

    # Clear memory
    gc.collect()
    torch.cuda.empty_cache()

    # 2. SigLIP (Vision-Language pretrained - Contrastive)
    print("\n" + "="*60)
    print("2. SigLIP (Vision-Language - Contrastive)")
    print("="*60)

    siglip_config = {
        "img_size": 384,
        "batch_size": 4,
        "epochs": 20,
        "patience": 7,
        "backbone_lr": 1e-5,
        "head_lr": 1e-3,
        "weight_decay": 1e-5,
        "n_targets": 3,
        "hidden_dim": 512,
        "dropout": 0.1,
        "backbone_kwargs": {
            "model_name": "vit_so400m_patch14_siglip_384",
        }
    }

    try:
        siglip_r2, siglip_state = train_backbone(
            "SigLIP",
            SigLIPHead,
            siglip_config,
            data_dir,
            device
        )
        results["siglip"] = {
            "r2": float(siglip_r2),
            "config": {k: v for k, v in siglip_config.items() if k != "backbone_kwargs"},
            "beats_baseline": bool(siglip_r2 > BASELINE_R2)
        }

        if siglip_r2 > BASELINE_R2:
            save_path = data_dir / "siglip_fold0.pth"
            torch.save(siglip_state, save_path)
            vol.commit()
            print(f"\n*** SigLIP BEATS BASELINE! R2={siglip_r2:.4f} > {BASELINE_R2:.4f} ***")
        else:
            print(f"\nSigLIP R2={siglip_r2:.4f} < baseline {BASELINE_R2:.4f}")

    except Exception as e:
        import traceback
        print(f"SigLIP failed: {e}")
        traceback.print_exc()
        results["siglip"] = {"error": str(e)}

    # ========================================================================
    # Summary
    # ========================================================================
    print("\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)
    print(f"Baseline (DINOv3 Joint): {BASELINE_R2:.4f}")
    print()

    for name, res in results.items():
        if "error" in res:
            print(f"  {name}: ERROR - {res['error']}")
        else:
            status = "✓ BEATS BASELINE" if res["beats_baseline"] else "✗ Below baseline"
            print(f"  {name}: R2 = {res['r2']:.4f} {status}")

    # Save results
    results_path = data_dir / "backbone_specific_v2_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    vol.commit()

    return results


@app.local_entrypoint()
def main():
    results = train_all_backbones.remote()
    print("\nResults:", results)
