"""
DINOv2 V17c - Learning Rate Search on Fold 0 Only

Tests different learning rates for the fused supervision architecture.
Once best LR is found, use it for full 5-fold training.

LRs to test:
- head_lr: 1e-3, 5e-4, 3e-4, 1e-4
- backbone_lr: head_lr / 100
"""

import modal

vol = modal.Volume.from_name("biomass-data", create_if_missing=True)
DATA_DIR = "/data"

app = modal.App("dinov2-v17c-lr-search")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install([
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "timm>=0.9.0",
        "pandas>=2.0.0",
        "numpy>=1.24.0",
        "scikit-learn>=1.3.0",
        "Pillow>=10.0.0",
        "tqdm>=4.65.0",
        "albumentations>=1.3.0",
        "opencv-python-headless>=4.8.0",
    ])
)


@app.function(
    image=image,
    gpu="A100",
    timeout=7200,  # 2 hours for LR search
    volumes={DATA_DIR: vol}
)
def lr_search_fold0():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    from torch.cuda.amp import autocast, GradScaler
    import timm
    import pandas as pd
    import numpy as np
    from pathlib import Path
    from PIL import Image
    from sklearn.model_selection import KFold
    from tqdm import tqdm
    import json
    import gc
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # LRs to test
    LR_CONFIGS = [
        {"name": "lr_1e3", "head_lr": 1e-3, "backbone_lr": 1e-5},
        {"name": "lr_5e4", "head_lr": 5e-4, "backbone_lr": 5e-6},
        {"name": "lr_3e4", "head_lr": 3e-4, "backbone_lr": 3e-6},
        {"name": "lr_1e4", "head_lr": 1e-4, "backbone_lr": 1e-6},
    ]

    # Base config (same as V17b)
    BASE_CONFIG = {
        "seed": 42,
        "epochs": 15,
        "batch_size": 4,
        "weight_decay": 1e-5,
        "img_size": 518,
        "patience": 10,
        "n_targets": 3,
        "hidden_dim": 512,
        "proj_dim": 256,
        "patch_hidden": 128,
        "dropout": 0.1,
        "token_dropout": 0.3,
        "unfreeze_layers": 4,
        "sigma_penalty": 0.01,
        "lambda_stream": 0.1,
        "lambda_patch_stream": 0.1,
        "entropy_reg": 0.001,
        "model_name": "vit_large_patch14_dinov2.lvd142m",
    }

    torch.manual_seed(BASE_CONFIG["seed"])
    np.random.seed(BASE_CONFIG["seed"])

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
    print(f"Total training images: {len(train_df)}")

    class DINOv2ThreeStream(nn.Module):
        """DINOv2 3-stream with fused supervision."""
        def __init__(self, model_name, n_targets=3, hidden_dim=512, proj_dim=256,
                     patch_hidden=128, dropout=0.1, token_dropout=0.3,
                     unfreeze_layers=4):
            super().__init__()

            print(f"Loading DINOv2 from timm: {model_name}...")
            self.backbone = timm.create_model(model_name, pretrained=True, num_classes=0)
            self.embed_dim = self.backbone.embed_dim
            self.n_targets = n_targets
            self.token_dropout = token_dropout

            # Freeze all layers first
            for param in self.backbone.parameters():
                param.requires_grad = False

            # Unfreeze last N blocks
            num_blocks = len(self.backbone.blocks)
            blocks_to_unfreeze = list(range(num_blocks - unfreeze_layers, num_blocks))
            print(f"Unfreezing blocks: {blocks_to_unfreeze} (of {num_blocks} total)")
            for block_idx in blocks_to_unfreeze:
                for param in self.backbone.blocks[block_idx].parameters():
                    param.requires_grad = True

            # Unfreeze final norm
            for param in self.backbone.norm.parameters():
                param.requires_grad = True

            trainable = sum(p.numel() for p in self.backbone.parameters() if p.requires_grad)
            total = sum(p.numel() for p in self.backbone.parameters())
            print(f"DINOv2 embed_dim: {self.embed_dim}")
            print(f"Trainable backbone params: {trainable:,} / {total:,} ({100*trainable/total:.1f}%)")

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

        def _extract_features(self, x):
            features = self.backbone.forward_features(x)
            if hasattr(self.backbone, 'num_prefix_tokens'):
                cls_token = features[:, 0]
                patch_tokens = features[:, self.backbone.num_prefix_tokens:]
            else:
                cls_token = features[:, 0]
                patch_tokens = features[:, 1:]

            patch_norms = patch_tokens.norm(dim=-1)
            patch_norms = patch_norms.clamp_min(1e-9)
            saliency_weights = patch_norms / patch_norms.sum(dim=-1, keepdim=True)

            patch_proj = self.proj_layer(patch_tokens)
            cls_proj = self.proj_layer(cls_token)

            avg_pool = patch_proj.mean(dim=1)
            saliency_pool = torch.einsum('bn,bnd->bd', saliency_weights, patch_proj)

            pooled = torch.cat([cls_proj, avg_pool, saliency_pool], dim=1)

            return pooled, patch_proj, saliency_weights

        def forward(self, left_img, center_img, right_img, training=True):
            pooled_left, patches_left, saliency_left = self._extract_features(left_img)
            pooled_center, patches_center, saliency_center = self._extract_features(center_img)
            pooled_right, patches_right, saliency_right = self._extract_features(right_img)

            density_left = self.density_head(patches_left)
            density_center = self.density_head(patches_center)
            density_right = self.density_head(patches_right)

            patch_pred_left = torch.einsum('bn,bnt->bt', saliency_left, density_left)
            patch_pred_center = torch.einsum('bn,bnt->bt', saliency_center, density_center)
            patch_pred_right = torch.einsum('bn,bnt->bt', saliency_right, density_right)

            mu_left = self.mean_head(pooled_left)
            mu_center = self.mean_head(pooled_center)
            mu_right = self.mean_head(pooled_right)

            logvar_left = self.logvar_head(pooled_left)
            logvar_center = self.logvar_head(pooled_center)
            logvar_right = self.logvar_head(pooled_right)

            w_left = torch.exp(-logvar_left)
            w_center = torch.exp(-logvar_center)
            w_right = torch.exp(-logvar_right)

            w_sum = w_left + w_center + w_right
            mu_fused = (w_left * mu_left + w_center * mu_center + w_right * mu_right) / (w_sum + 1e-6)

            patch_fused = (w_left * patch_pred_left + w_center * patch_pred_center + w_right * patch_pred_right) / (w_sum + 1e-6)

            pred = F.softplus(mu_fused + patch_fused)

            return {
                'pred': pred,
                'mu_fused': mu_fused,
                'patch_pred_fused': patch_fused,
                'mu_left': mu_left, 'mu_center': mu_center, 'mu_right': mu_right,
                'logvar_left': logvar_left, 'logvar_center': logvar_center, 'logvar_right': logvar_right,
                'patch_pred_left': patch_pred_left, 'patch_pred_center': patch_pred_center, 'patch_pred_right': patch_pred_right,
                'w_left': w_left, 'w_center': w_center, 'w_right': w_right,
                'w_sum': w_sum,
            }

        def get_param_groups(self, backbone_lr, head_lr):
            backbone_params = [p for p in self.backbone.parameters() if p.requires_grad]
            head_params = list(self.proj_layer.parameters()) + \
                         list(self.density_head.parameters()) + \
                         list(self.mean_head.parameters()) + \
                         list(self.logvar_head.parameters())
            return [
                {"params": backbone_params, "lr": backbone_lr},
                {"params": head_params, "lr": head_lr}
            ]

    class BiomassDataset3Stream(Dataset):
        def __init__(self, df, data_path, img_size=518, augment=False):
            self.df = df.reset_index(drop=True)
            self.data_path = Path(data_path)
            self.img_size = img_size
            self.augment = augment

            if augment:
                self.transform = A.Compose([
                    A.HorizontalFlip(p=0.5),
                    A.VerticalFlip(p=0.5),
                    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                    ToTensorV2()
                ])
            else:
                self.transform = A.Compose([
                    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                    ToTensorV2()
                ])

        def __len__(self):
            return len(self.df)

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            img_path = self.data_path / row["image_path"]
            img = np.array(Image.open(img_path).convert("RGB"))

            h, w = img.shape[:2]
            crop_w = h

            left_crop = img[:, 0:crop_w]
            center_start = (w - crop_w) // 2
            center_crop = img[:, center_start:center_start + crop_w]
            right_crop = img[:, w - crop_w:w]

            left_resized = np.array(Image.fromarray(left_crop).resize((self.img_size, self.img_size), Image.LANCZOS))
            center_resized = np.array(Image.fromarray(center_crop).resize((self.img_size, self.img_size), Image.LANCZOS))
            right_resized = np.array(Image.fromarray(right_crop).resize((self.img_size, self.img_size), Image.LANCZOS))

            if self.augment:
                seed = np.random.randint(0, 2**32)
                np.random.seed(seed)
                left_t = self.transform(image=left_resized)["image"]
                np.random.seed(seed)
                center_t = self.transform(image=center_resized)["image"]
                np.random.seed(seed)
                right_t = self.transform(image=right_resized)["image"]
            else:
                left_t = self.transform(image=left_resized)["image"]
                center_t = self.transform(image=center_resized)["image"]
                right_t = self.transform(image=right_resized)["image"]

            targets = np.array([
                np.log1p(row["Dry_Clover_g"]),
                np.log1p(row["Dry_Dead_g"]),
                np.log1p(row["Dry_Green_g"])
            ], dtype=np.float32)

            return {
                "left": left_t,
                "center": center_t,
                "right": right_t,
                "targets": targets
            }

    def collate_fn(batch):
        return {
            "left": torch.stack([b["left"] for b in batch]),
            "center": torch.stack([b["center"] for b in batch]),
            "right": torch.stack([b["right"] for b in batch]),
            "targets": torch.tensor(np.array([b["targets"] for b in batch]))
        }

    def gaussian_nll_loss(mu, logvar, target):
        return 0.5 * (logvar + (target - mu)**2 / (torch.exp(logvar) + 1e-6)).mean()

    def weighted_r2_score(y_true, y_pred):
        y_true_exp = np.expm1(y_true)
        y_pred_exp = np.expm1(y_pred)

        weights = np.array([1.0, 1.0, 1.0])
        total_r2 = 0
        details = {}
        names = ['clover', 'dead', 'green']

        for i, (w, name) in enumerate(zip(weights, names)):
            ss_res = np.sum((y_true_exp[:, i] - y_pred_exp[:, i])**2)
            ss_tot = np.sum((y_true_exp[:, i] - y_true_exp[:, i].mean())**2)
            r2 = 1 - ss_res / (ss_tot + 1e-8)
            total_r2 += w * r2
            details[name] = r2

        gdm = y_true_exp[:, 0] + y_true_exp[:, 2]
        gdm_pred = y_pred_exp[:, 0] + y_pred_exp[:, 2]
        ss_res = np.sum((gdm - gdm_pred)**2)
        ss_tot = np.sum((gdm - gdm.mean())**2)
        details['gdm'] = 1 - ss_res / (ss_tot + 1e-8)
        total_r2 += details['gdm']

        total_true = y_true_exp.sum(axis=1)
        total_pred = y_pred_exp.sum(axis=1)
        ss_res = np.sum((total_true - total_pred)**2)
        ss_tot = np.sum((total_true - total_true.mean())**2)
        details['total'] = 1 - ss_res / (ss_tot + 1e-8)
        total_r2 += details['total']

        return total_r2 / 5, details

    def train_epoch(model, loader, optimizer, scaler, device, config):
        model.train()
        total_loss = 0

        sigma_penalty = config["sigma_penalty"]
        lambda_stream = config["lambda_stream"]
        lambda_patch_stream = config["lambda_patch_stream"]
        entropy_reg = config["entropy_reg"]

        for batch in tqdm(loader, desc="Training"):
            left = batch["left"].to(device)
            center = batch["center"].to(device)
            right = batch["right"].to(device)
            targets = batch["targets"].to(device)

            optimizer.zero_grad()

            with autocast():
                outputs = model(left, center, right, training=True)

                logvar_fused = -torch.log(outputs['w_sum'] + 1e-6)
                nll_fused = gaussian_nll_loss(outputs['mu_fused'], logvar_fused, targets)
                mse_patch_fused = F.mse_loss(outputs['patch_pred_fused'], targets)
                mse_fused = F.mse_loss(outputs['pred'], targets)

                nll_left = gaussian_nll_loss(outputs['mu_left'], outputs['logvar_left'], targets)
                nll_center = gaussian_nll_loss(outputs['mu_center'], outputs['logvar_center'], targets)
                nll_right = gaussian_nll_loss(outputs['mu_right'], outputs['logvar_right'], targets)

                mse_patch_left = F.mse_loss(outputs['patch_pred_left'], targets)
                mse_patch_center = F.mse_loss(outputs['patch_pred_center'], targets)
                mse_patch_right = F.mse_loss(outputs['patch_pred_right'], targets)

                sigma_reg = sigma_penalty * (
                    outputs['logvar_left'].mean() +
                    outputs['logvar_center'].mean() +
                    outputs['logvar_right'].mean()
                )

                nll_stream = (nll_left + nll_center + nll_right) / 3
                mse_patch_stream = (mse_patch_left + mse_patch_center + mse_patch_right) / 3

                w_stack = torch.stack([outputs['w_left'], outputs['w_center'], outputs['w_right']], dim=1)
                w_mean = w_stack.mean(dim=2)
                w_norm = w_mean / (w_mean.sum(dim=1, keepdim=True) + 1e-6)
                entropy = -(w_norm * torch.log(w_norm + 1e-6)).sum(dim=1).mean()
                entropy_loss = -entropy * entropy_reg

                loss = (
                    nll_fused + mse_patch_fused + mse_fused
                    + lambda_stream * nll_stream
                    + lambda_patch_stream * mse_patch_stream
                    + sigma_reg + entropy_loss
                )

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

    # Get fold 0 split
    kfold = KFold(n_splits=5, shuffle=True, random_state=BASE_CONFIG["seed"])
    fold_splits = list(kfold.split(train_df))
    train_idx, val_idx = fold_splits[0]  # Only fold 0

    train_fold = train_df.iloc[train_idx]
    val_fold = train_df.iloc[val_idx]

    print(f"\n{'='*60}")
    print(f"LR SEARCH ON FOLD 0 ONLY")
    print(f"Train: {len(train_fold)}, Val: {len(val_fold)}")
    print(f"{'='*60}")

    results = []

    for lr_config in LR_CONFIGS:
        print(f"\n{'='*60}")
        print(f"Testing: {lr_config['name']}")
        print(f"  head_lr: {lr_config['head_lr']}, backbone_lr: {lr_config['backbone_lr']}")
        print(f"{'='*60}")

        train_loader = DataLoader(
            BiomassDataset3Stream(train_fold, data_path, BASE_CONFIG["img_size"], True),
            BASE_CONFIG["batch_size"], shuffle=True, num_workers=4, pin_memory=True,
            collate_fn=collate_fn
        )
        val_loader = DataLoader(
            BiomassDataset3Stream(val_fold, data_path, BASE_CONFIG["img_size"], False),
            BASE_CONFIG["batch_size"], shuffle=False, num_workers=4, pin_memory=True,
            collate_fn=collate_fn
        )

        model = DINOv2ThreeStream(
            BASE_CONFIG["model_name"],
            n_targets=BASE_CONFIG["n_targets"],
            hidden_dim=BASE_CONFIG["hidden_dim"],
            proj_dim=BASE_CONFIG["proj_dim"],
            patch_hidden=BASE_CONFIG["patch_hidden"],
            dropout=BASE_CONFIG["dropout"],
            token_dropout=BASE_CONFIG["token_dropout"],
            unfreeze_layers=BASE_CONFIG["unfreeze_layers"]
        ).to(device)

        optimizer = torch.optim.AdamW(
            model.get_param_groups(lr_config["backbone_lr"], lr_config["head_lr"]),
            weight_decay=BASE_CONFIG["weight_decay"]
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, BASE_CONFIG["epochs"], eta_min=1e-7)
        scaler = GradScaler()

        best_r2 = -float("inf")
        best_epoch = 0

        for epoch in range(BASE_CONFIG["epochs"]):
            print(f"\nEpoch {epoch+1}/{BASE_CONFIG['epochs']}")
            train_loss = train_epoch(model, train_loader, optimizer, scaler, device, BASE_CONFIG)
            val_r2, val_details = validate(model, val_loader, device)
            scheduler.step()

            print(f"Train Loss: {train_loss:.4f}, Val R²: {val_r2:.4f}")

            if val_r2 > best_r2:
                best_r2 = val_r2
                best_epoch = epoch + 1
                print(f"  -> New best R²: {best_r2:.4f}")

        results.append({
            "name": lr_config["name"],
            "head_lr": lr_config["head_lr"],
            "backbone_lr": lr_config["backbone_lr"],
            "best_r2": best_r2,
            "best_epoch": best_epoch
        })

        print(f"\n{lr_config['name']} DONE: Best R²={best_r2:.4f} at epoch {best_epoch}")

        del model, optimizer, scheduler
        gc.collect()
        torch.cuda.empty_cache()

    # Summary
    print("\n" + "="*60)
    print("LR SEARCH RESULTS (Fold 0)")
    print("="*60)

    results_sorted = sorted(results, key=lambda x: x["best_r2"], reverse=True)
    for r in results_sorted:
        print(f"{r['name']}: R²={r['best_r2']:.4f} (epoch {r['best_epoch']}) - head_lr={r['head_lr']}, backbone_lr={r['backbone_lr']}")

    best = results_sorted[0]
    print(f"\n*** BEST LR: {best['name']} with R²={best['best_r2']:.4f} ***")
    print(f"    head_lr={best['head_lr']}, backbone_lr={best['backbone_lr']}")

    # Save results
    with open(data_path / "v17c_lr_search_results.json", "w") as f:
        json.dump({"results": results, "best": best}, f, indent=2)
    vol.commit()

    return {"results": results, "best": best}


@app.local_entrypoint()
def main():
    result = lr_search_fold0.remote()
    print(f"\nResults: {result}")
