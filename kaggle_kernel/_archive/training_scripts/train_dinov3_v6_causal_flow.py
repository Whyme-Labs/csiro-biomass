"""
DINOv3 V6: Causal Flow Queries
==============================
Inspired by DeepSeek OCR V2 / DeepEncoder V2 architecture.

Key architectural changes from V5:
1. Causal flow queries - multi-layer cross-attn + causal self-attn
2. Global token fusion - concatenate all 3 views before query processing
3. Query diversity loss - prevent query collapse
4. Position-light query stage - reduce spatial biases
5. Target-specific final queries - interpretable prediction

Architecture:
- Backbone: DINOv3 ViT-L (frozen or light fine-tune)
- Local encoder: Project tokens to lower dim
- Causal query stack: K queries attend to all visual tokens with induced ordering
- Target heads: Final 3 queries → 3 biomass targets

Reference: DeepSeek's "causal flow queries" that reorder and distill visual tokens.
"""

import modal

HOURS = 6
GPU_TYPE = "a100-80gb"

vol = modal.Volume.from_name("biomass-data", create_if_missing=True)
DATA_DIR = "/data"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.0.0",
        "torchvision",
        "transformers>=4.40.0",
        "pandas",
        "numpy",
        "scikit-learn",
        "opencv-python-headless",
        "tqdm",
        "albumentations",
        "safetensors",
        "huggingface_hub",
        "accelerate",
    )
)

app = modal.App("dinov3-v6-causal-flow", image=image, secrets=[modal.Secret.from_name("huggingface-secret")])


@app.function(
    gpu=GPU_TYPE,
    volumes={DATA_DIR: vol},
    timeout=HOURS * 3600,
)
def train():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import numpy as np
    import pandas as pd
    import cv2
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
    import hashlib
    import shutil
    warnings.filterwarnings("ignore")

    # Login to HuggingFace
    from huggingface_hub import login
    hf_token = os.environ.get("HF_TOKEN")
    if hf_token:
        login(token=hf_token)
        print("Logged in to HuggingFace")

    # CONFIG - V6: Causal Flow Queries
    CONFIG = {
        "seed": 42,
        "n_folds": 5,
        "epochs": 30,
        "batch_size": 4,  # Smaller batch for bigger model
        # V6: Light fine-tune backbone, higher LR for queries
        "backbone_lr": 2e-6,
        "query_lr": 5e-4,
        "head_lr": 1e-3,
        "weight_decay": 1e-4,
        "img_size": 576,
        "patience": 15,
        "n_targets": 3,
        # Head dimensions
        "hidden_dim": 512,
        "proj_dim": 256,
        "dropout": 0.1,
        # DINOv3 specific
        "model_name": "facebook/dinov3-vitl16-pretrain-lvd1689m",
        "num_register_tokens": 4,
        # V6 NEW: Causal flow queries
        "num_queries": 32,  # More queries for richer representation
        "num_query_layers": 2,  # Depth of query processing
        "num_query_heads": 8,
        "query_dropout": 0.1,
        # Diversity loss weight
        "diversity_weight": 0.1,
    }

    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(DATA_DIR)

    print("=" * 60)
    print("DINOv3 V6: CAUSAL FLOW QUERIES")
    print("=" * 60)
    print("Inspired by DeepSeek OCR V2 / DeepEncoder V2:")
    print("  1. Multi-layer causal query stack")
    print("  2. Global 3-view token fusion before queries")
    print("  3. Query diversity regularization")
    print("  4. Target-specific final queries")
    print(f"  Queries: {CONFIG['num_queries']}, Layers: {CONFIG['num_query_layers']}")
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

    class CausalFlowQueryHead(nn.Module):
        """
        Causal Flow Query Head inspired by DeepEncoder V2.

        Key idea: Queries attend to visual tokens (cross-attn) and to
        previous queries (causal self-attn), creating an induced ordering
        that distills the most important visual evidence.
        """
        def __init__(self, embed_dim, proj_dim=256, num_queries=32,
                     num_layers=2, num_heads=8, dropout=0.1):
            super().__init__()
            self.num_queries = num_queries
            self.num_layers = num_layers
            self.proj_dim = proj_dim

            # Learnable queries (semantic slots)
            self.queries = nn.Parameter(torch.randn(1, num_queries, proj_dim) * 0.02)

            # Cross-attention layers (queries attend to visual tokens)
            self.cross_attn_layers = nn.ModuleList([
                nn.MultiheadAttention(proj_dim, num_heads, dropout=dropout, batch_first=True)
                for _ in range(num_layers)
            ])

            # Causal self-attention layers (queries attend to previous queries)
            self.self_attn_layers = nn.ModuleList([
                nn.MultiheadAttention(proj_dim, num_heads, dropout=dropout, batch_first=True)
                for _ in range(num_layers)
            ])

            # Layer norms
            self.cross_norms = nn.ModuleList([nn.LayerNorm(proj_dim) for _ in range(num_layers)])
            self.self_norms = nn.ModuleList([nn.LayerNorm(proj_dim) for _ in range(num_layers)])

            # FFN layers
            self.ffn_layers = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(proj_dim, proj_dim * 4),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(proj_dim * 4, proj_dim),
                    nn.Dropout(dropout)
                )
                for _ in range(num_layers)
            ])
            self.ffn_norms = nn.ModuleList([nn.LayerNorm(proj_dim) for _ in range(num_layers)])

            # Register causal mask (query i can only attend to queries < i)
            # Note: For nn.MultiheadAttention, True = masked out
            causal_mask = torch.triu(torch.ones(num_queries, num_queries), diagonal=1).bool()
            self.register_buffer("causal_mask", causal_mask)

        def forward(self, tokens):
            """
            Args:
                tokens: (B, N, proj_dim) - projected visual tokens from all views

            Returns:
                queries: (B, K, proj_dim) - processed query embeddings
            """
            B = tokens.shape[0]
            queries = self.queries.expand(B, -1, -1)

            for i in range(self.num_layers):
                # Cross-attention: queries attend to all visual tokens
                cross_out, _ = self.cross_attn_layers[i](queries, tokens, tokens)
                queries = self.cross_norms[i](queries + cross_out)

                # Causal self-attention: query j can only attend to queries 0..j-1
                # This creates an induced ordering
                self_out, _ = self.self_attn_layers[i](
                    queries, queries, queries,
                    attn_mask=self.causal_mask
                )
                queries = self.self_norms[i](queries + self_out)

                # FFN
                ffn_out = self.ffn_layers[i](queries)
                queries = self.ffn_norms[i](queries + ffn_out)

            return queries

        def diversity_loss(self, queries):
            """
            Encourage queries to be orthogonal/diverse.
            Penalizes high cosine similarity between different queries.

            Args:
                queries: (B, K, D) - query embeddings

            Returns:
                loss: scalar - diversity penalty
            """
            # Normalize queries
            queries_norm = F.normalize(queries, dim=-1)  # (B, K, D)

            # Compute pairwise cosine similarity
            sim = torch.bmm(queries_norm, queries_norm.transpose(1, 2))  # (B, K, K)

            # We want off-diagonal elements to be 0 (orthogonal)
            K = queries.shape[1]
            mask = ~torch.eye(K, dtype=torch.bool, device=queries.device)

            # Penalty for high similarity between different queries
            off_diag = sim[:, mask].reshape(sim.shape[0], -1)
            diversity_loss = (off_diag ** 2).mean()

            return diversity_loss

    class DINOv3CausalFlowModel(nn.Module):
        """
        DINOv3 V6 with Causal Flow Queries.

        Key changes from V5:
        1. Global token fusion - all 3 views processed together
        2. Causal flow queries with induced ordering
        3. Target-specific queries (last 3) for interpretability
        """
        def __init__(self, model_name, n_targets=3, hidden_dim=512, proj_dim=256,
                     dropout=0.1, num_register_tokens=4, num_queries=32,
                     num_query_layers=2, num_query_heads=8, query_dropout=0.1):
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
            self.num_queries = num_queries

            print(f"DINOv3 embed_dim: {self.embed_dim}")
            print(f"Register tokens: {num_register_tokens}")
            print(f"Causal flow queries: {num_queries}")

            # V6: Light fine-tuning
            print("Backbone TRAINABLE (light fine-tuning)")

            # ============================================
            # TOKEN PROJECTION (local encoder)
            # ============================================
            self.proj = nn.Sequential(
                nn.LayerNorm(self.embed_dim),
                nn.Linear(self.embed_dim, proj_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )

            # ============================================
            # CAUSAL FLOW QUERY HEAD
            # ============================================
            self.query_head = CausalFlowQueryHead(
                embed_dim=self.embed_dim,
                proj_dim=proj_dim,
                num_queries=num_queries,
                num_layers=num_query_layers,
                num_heads=num_query_heads,
                dropout=query_dropout
            )
            print(f"Causal query head: {num_query_layers} layers, {num_query_heads} heads")

            # ============================================
            # TARGET HEADS (use last 3 queries as target-specific)
            # Each target gets its own "specialist" query
            # ============================================
            self.target_heads = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(proj_dim, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, 1)
                )
                for _ in range(n_targets)
            ])

            # Also a global head using all queries (as backup/ensemble)
            self.global_head = nn.Sequential(
                nn.Linear(proj_dim * num_queries, hidden_dim * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim * 2, n_targets)
            )

            trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
            total = sum(p.numel() for p in self.parameters())
            print(f"Trainable params: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")

        def get_param_groups(self, backbone_lr, query_lr, head_lr):
            """Return parameter groups with different learning rates."""
            backbone_params = list(self.backbone.parameters())
            query_params = list(self.query_head.parameters())
            head_params = [p for n, p in self.named_parameters()
                          if not n.startswith("backbone") and not n.startswith("query_head")]
            return [
                {"params": backbone_params, "lr": backbone_lr},
                {"params": query_params, "lr": query_lr},
                {"params": head_params, "lr": head_lr}
            ]

        def _extract_tokens(self, pixel_values):
            """
            Extract and project visual tokens from a single view.
            Returns all tokens (CLS + registers + patches) projected.
            """
            outputs = self.backbone(pixel_values=pixel_values, output_hidden_states=True)
            hidden = outputs.last_hidden_state  # (B, 1+R+N, D)

            # Project all tokens to lower dimension
            tokens = self.proj(hidden)  # (B, 1+R+N, proj_dim)

            return tokens

        def forward(self, left_img, center_img, right_img, return_diversity=False):
            """
            Forward pass with global token fusion.

            V6 KEY CHANGE: Instead of processing views independently and fusing
            predictions, we concatenate all view tokens and let causal queries
            attend globally. This allows queries to discover cross-view patterns.
            """
            # Extract tokens from each view
            tokens_left = self._extract_tokens(left_img)    # (B, T, proj_dim)
            tokens_center = self._extract_tokens(center_img)
            tokens_right = self._extract_tokens(right_img)

            # GLOBAL FUSION: Concatenate all view tokens
            # (B, 3*T, proj_dim)
            all_tokens = torch.cat([tokens_left, tokens_center, tokens_right], dim=1)

            # Process with causal flow queries
            # (B, K, proj_dim)
            query_out = self.query_head(all_tokens)

            # Target-specific predictions using last 3 queries
            # Query[-3] → clover, Query[-2] → dead, Query[-1] → green
            target_preds = []
            for i in range(self.n_targets):
                target_query = query_out[:, -(self.n_targets - i)]  # (B, proj_dim)
                pred = self.target_heads[i](target_query)  # (B, 1)
                target_preds.append(pred)

            # Combine target predictions
            target_pred = torch.cat(target_preds, dim=1)  # (B, 3)

            # Global prediction using all queries (ensemble)
            global_feat = query_out.flatten(1)  # (B, K * proj_dim)
            global_pred = self.global_head(global_feat)  # (B, 3)

            # Final prediction: average of target-specific and global
            pred = 0.5 * target_pred + 0.5 * global_pred

            if return_diversity:
                div_loss = self.query_head.diversity_loss(query_out)
                return pred, div_loss

            return pred

    # ============================================
    # Dataset with correct H × H crop preprocessing
    # ============================================
    def get_transforms(img_size, training=True):
        """Get augmentation transforms."""
        if training:
            return A.Compose([
                A.HorizontalFlip(p=0.5),
                A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
                A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.15, rotate_limit=15,
                                   border_mode=cv2.BORDER_REFLECT_101, p=0.5),
            ])
        return None

    class BiomassDataset(torch.utils.data.Dataset):
        def __init__(self, df, data_path, img_size=576, augment=False, transform=None):
            self.df = df.reset_index(drop=True)
            self.data_path = Path(data_path)
            self.img_size = img_size
            self.augment = augment
            self.transform = transform

            self.mean = np.array([0.485, 0.456, 0.406])
            self.std = np.array([0.229, 0.224, 0.225])

        def __len__(self):
            return len(self.df)

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            img_path = self.data_path / row["image_path"]
            img = cv2.imread(str(img_path))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            H, W = img.shape[:2]

            # CRITICAL: H × H square crops with overlapping regions (V5 style)
            if W >= 2 * H:
                crop_size = H
                left = img[:, :crop_size, :]
                center_start = (W - crop_size) // 2
                center = img[:, center_start:center_start + crop_size, :]
                right = img[:, W - crop_size:, :]
            else:
                left = img.copy()
                center = img.copy()
                right = img.copy()

            # Augmentation with horizontal flip (swap left/right)
            if self.augment and np.random.random() > 0.5:
                left, center, right = (
                    right[:, ::-1, :].copy(),
                    center[:, ::-1, :].copy(),
                    left[:, ::-1, :].copy()
                )

            # Apply augmentations to each crop
            if self.transform is not None:
                left = self.transform(image=left)["image"]
                center = self.transform(image=center)["image"]
                right = self.transform(image=right)["image"]

            # Resize and normalize
            left = cv2.resize(left, (self.img_size, self.img_size))
            center = cv2.resize(center, (self.img_size, self.img_size))
            right = cv2.resize(right, (self.img_size, self.img_size))

            def to_tensor(view):
                view = view.astype(np.float32) / 255.0
                view = (view - self.mean) / self.std
                view = view.transpose(2, 0, 1)
                return torch.from_numpy(view).float()

            left = to_tensor(left)
            center = to_tensor(center)
            right = to_tensor(right)

            targets = torch.tensor([
                row["Dry_Clover_g"],
                row["Dry_Dead_g"],
                row["Dry_Green_g"]
            ]).float()

            return left, center, right, targets

    # ============================================
    # Training Functions
    # ============================================
    def compute_md5(filepath):
        """Compute MD5 hash of a file."""
        hash_md5 = hashlib.md5()
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()

    def save_weights_verified(state_dict, save_path, vol):
        """Save weights with verification to prevent corruption."""
        save_path = Path(save_path)
        temp_path = save_path.with_suffix('.pth.tmp')

        print(f"  Saving weights to {save_path}...")
        torch.save(state_dict, temp_path)
        md5_before = compute_md5(temp_path)
        print(f"    MD5: {md5_before}")

        try:
            loaded = torch.load(temp_path, map_location="cpu", weights_only=False)
            if len(loaded) != len(state_dict):
                raise ValueError(f"Key count mismatch: {len(loaded)} vs {len(state_dict)}")
            del loaded
            print(f"    Verification passed!")
        except Exception as e:
            print(f"    VERIFICATION FAILED: {e}")
            temp_path.unlink()
            raise

        if save_path.exists():
            save_path.unlink()
        shutil.move(str(temp_path), str(save_path))

        vol.commit()
        print(f"    Volume committed")

        md5_after = compute_md5(save_path)
        if md5_after != md5_before:
            raise ValueError(f"MD5 changed after commit! {md5_before} -> {md5_after}")

        return md5_before

    def train_epoch(model, loader, optimizer, scheduler, device, diversity_weight):
        model.train()
        total_loss = 0
        total_mse = 0
        total_div = 0
        pbar = tqdm(loader, desc="Training")

        for left, center, right, targets in pbar:
            left = left.to(device)
            center = center.to(device)
            right = right.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            pred, div_loss = model(left, center, right, return_diversity=True)

            mse_loss = F.mse_loss(pred, targets)
            loss = mse_loss + diversity_weight * div_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
            total_mse += mse_loss.item()
            total_div += div_loss.item()
            pbar.set_postfix({"loss": f"{loss.item():.4f}",
                            "mse": f"{mse_loss.item():.4f}",
                            "div": f"{div_loss.item():.4f}"})

        return total_loss / len(loader), total_mse / len(loader), total_div / len(loader)

    @torch.no_grad()
    def validate(model, loader, device):
        model.eval()
        all_preds = []
        all_targets = []

        for left, center, right, targets in tqdm(loader, desc="Validation"):
            left = left.to(device)
            center = center.to(device)
            right = right.to(device)

            pred = model(left, center, right)
            all_preds.append(pred.cpu())
            all_targets.append(targets)

        preds = torch.cat(all_preds, dim=0).numpy()
        targets = torch.cat(all_targets, dim=0).numpy()

        # Compute R² per target
        r2_clover = r2_score(targets[:, 0], preds[:, 0])
        r2_dead = r2_score(targets[:, 1], preds[:, 1])
        r2_green = r2_score(targets[:, 2], preds[:, 2])

        mse = ((preds - targets) ** 2).mean()

        return mse, r2_clover, r2_dead, r2_green, preds

    # ============================================
    # Main Training Loop
    # ============================================
    print("\nStarting 5-fold cross-validation...")
    kfold = KFold(n_splits=CONFIG["n_folds"], shuffle=True, random_state=CONFIG["seed"])

    fold_results = []
    md5_manifest = {}

    for fold, (train_idx, val_idx) in enumerate(kfold.split(train_df)):
        weights_path = Path(DATA_DIR) / f"dinov3_v6_cf_fold{fold}.pth"

        # Skip if weights already exist
        if weights_path.exists():
            print(f"\n{'='*60}")
            print(f"Fold {fold} weights already exist, skipping...")
            continue

        print(f"\n{'='*60}")
        print(f"FOLD {fold + 1}/{CONFIG['n_folds']}")
        print(f"{'='*60}")

        train_data = train_df.iloc[train_idx]
        val_data = train_df.iloc[val_idx]
        print(f"Train: {len(train_data)}, Val: {len(val_data)}")

        # Datasets
        train_transform = get_transforms(CONFIG["img_size"], training=True)
        train_dataset = BiomassDataset(
            train_data, DATA_DIR, CONFIG["img_size"],
            augment=True, transform=train_transform
        )
        val_dataset = BiomassDataset(
            val_data, DATA_DIR, CONFIG["img_size"],
            augment=False, transform=None
        )

        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=CONFIG["batch_size"],
            shuffle=True, num_workers=4, pin_memory=True
        )
        val_loader = torch.utils.data.DataLoader(
            val_dataset, batch_size=CONFIG["batch_size"],
            shuffle=False, num_workers=4, pin_memory=True
        )

        # Model
        model = DINOv3CausalFlowModel(
            model_name=CONFIG["model_name"],
            n_targets=CONFIG["n_targets"],
            hidden_dim=CONFIG["hidden_dim"],
            proj_dim=CONFIG["proj_dim"],
            dropout=CONFIG["dropout"],
            num_register_tokens=CONFIG["num_register_tokens"],
            num_queries=CONFIG["num_queries"],
            num_query_layers=CONFIG["num_query_layers"],
            num_query_heads=CONFIG["num_query_heads"],
            query_dropout=CONFIG["query_dropout"],
        ).to(device)

        # Optimizer with 3 learning rates
        param_groups = model.get_param_groups(
            CONFIG["backbone_lr"],
            CONFIG["query_lr"],
            CONFIG["head_lr"]
        )
        optimizer = torch.optim.AdamW(param_groups, weight_decay=CONFIG["weight_decay"])

        # Cosine scheduler
        total_steps = len(train_loader) * CONFIG["epochs"]
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=total_steps, eta_min=1e-7
        )

        # Training
        best_mse = float("inf")
        best_r2 = -float("inf")
        best_model_state = None
        patience_counter = 0

        for epoch in range(CONFIG["epochs"]):
            print(f"\nEpoch {epoch + 1}/{CONFIG['epochs']}")

            train_loss, train_mse, train_div = train_epoch(
                model, train_loader, optimizer, scheduler, device,
                CONFIG["diversity_weight"]
            )
            val_mse, r2_clover, r2_dead, r2_green, _ = validate(model, val_loader, device)

            mean_r2 = (r2_clover + r2_dead + r2_green) / 3

            print(f"  Train Loss: {train_loss:.4f} (MSE: {train_mse:.4f}, Div: {train_div:.4f})")
            print(f"  Val MSE: {val_mse:.4f}")
            print(f"  R² - Clover: {r2_clover:.4f}, Dead: {r2_dead:.4f}, Green: {r2_green:.4f}")
            print(f"  Mean R²: {mean_r2:.4f}")

            # Save best model (by mean R²)
            if mean_r2 > best_r2:
                best_r2 = mean_r2
                best_mse = val_mse
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
                print(f"  ★ New best! R² = {best_r2:.4f}")
            else:
                patience_counter += 1

            if patience_counter >= CONFIG["patience"]:
                print(f"Early stopping at epoch {epoch + 1}")
                break

        # Save fold weights
        print(f"\nFold {fold} complete. Best R²: {best_r2:.4f}")
        md5_hash = save_weights_verified(best_model_state, weights_path, vol)
        md5_manifest[f"fold{fold}"] = {"md5": md5_hash, "r2": float(best_r2)}

        fold_results.append({
            "fold": fold,
            "best_mse": float(best_mse),
            "best_r2": float(best_r2)
        })

        # Cleanup
        del model, optimizer, scheduler, train_loader, val_loader
        gc.collect()
        torch.cuda.empty_cache()

    # Save manifest
    manifest = {
        "model": "DINOv3 V6 Causal Flow",
        "config": {k: v for k, v in CONFIG.items() if k != "model_name"},
        "fold_results": fold_results,
        "files": md5_manifest
    }
    manifest_path = Path(DATA_DIR) / "dinov3_v6_cf_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    vol.commit()

    # Summary
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    mean_r2 = np.mean([r["best_r2"] for r in fold_results]) if fold_results else 0
    print(f"Mean CV R²: {mean_r2:.4f}")
    for r in fold_results:
        print(f"  Fold {r['fold']}: R² = {r['best_r2']:.4f}")
    print(f"\nWeights saved to: {DATA_DIR}/dinov3_v6_cf_fold*.pth")

    return manifest


@app.local_entrypoint()
def main():
    result = train.remote()
    print(result)
