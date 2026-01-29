"""
DINOv3 V10: SFT after MAE CPT (Reconstruction-based)
=====================================================
This script performs supervised fine-tuning AFTER the MAE CPT stage.

KEY CHANGE from DINO CPT (which failed with 0.739 CV):
- DINO CPT: Contrastive objective → learned view invariance → destroyed biomass cues
- MAE CPT: Reconstruction objective → preserves texture/color/scale → keeps biomass cues

Key design:
1. MAE CPT reconstructs masked patches (preserves all visual info)
2. LoRA + LayerNorm trainable (base model frozen)
3. 3-stream architecture (proven to work in V17)
4. Joint head+LoRA+LN training

Expected improvement:
- MAE preserves the exact features biomass needs (color, texture, scale)
- No view-invariance objective to destroy these cues
- Should get CV >= 0.80 if MAE CPT helps
"""

import modal
import os

app = modal.App("dinov3-v10-cpt-sft")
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
        "safetensors", "huggingface_hub", "peft>=0.7.0"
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
        loaded = torch.load(temp_path, map_location="cpu", weights_only=True)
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
def train_dinov3_v10_cpt_sft():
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
    from peft import LoraConfig, get_peft_model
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

    # =========================================
    # Configuration
    # =========================================
    CONFIG = {
        "seed": 42,
        "n_folds": 5,
        "epochs": 30,
        "batch_size": 6,
        # Learning rates (corrected for LoRA SFT)
        "head_lr": 5e-4,       # Head: moderate LR
        "lora_lr": 5e-5,       # LoRA: conservative for adapted weights
        "layernorm_lr": 2e-5,  # LayerNorm: very conservative
        "weight_decay": 1e-4,
        # Image
        "img_size": 576,
        "patience": 12,
        "n_targets": 3,
        # Head dimensions (from V5 which achieved 0.72 LB)
        "hidden_dim": 512,
        "proj_dim": 256,
        "dropout": 0.1,
        # DINOv3 specific
        "model_name": "facebook/dinov3-vitl16-pretrain-lvd1689m",
        "num_register_tokens": 4,
        # LoRA config (must match CPT)
        "lora_r": 8,
        "lora_alpha": 16,
        "lora_dropout": 0.05,
        "lora_layers": 8,
        # 3-stream settings (from V17)
        "stream_overlap": 0.15,  # 15% overlap between streams
        # Cross-attention probe (from V5)
        "num_query_tokens": 4,
        "num_attn_heads": 4,
        "attn_dropout": 0.1,
        "gate_temp": 1.0,
        # CPT checkpoint - MAE (reconstruction) instead of DINO (contrastive)
        "cpt_adapter_dir": "/data/dinov3_cpt_mae/peft_adapter",
        "cpt_extras_path": "/data/dinov3_cpt_mae/cpt_extras.pth",
        "use_cpt": True,  # Set to False to ablate CPT
    }

    np.random.seed(CONFIG["seed"])
    torch.manual_seed(CONFIG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = Path(DATA_DIR)

    print("=" * 60)
    print("DINOv3 V10: SFT after MAE CPT (Reconstruction-based)")
    print("=" * 60)
    print("KEY CHANGE from DINO CPT:")
    print("  - DINO: Contrastive → destroyed biomass cues (0.739 CV)")
    print("  - MAE: Reconstruction → preserves color/texture/scale")
    print("=" * 60)
    print(f"CPT adapter: {CONFIG['cpt_adapter_dir']}")
    print(f"CPT extras: {CONFIG['cpt_extras_path']}")
    print(f"Use CPT: {CONFIG['use_cpt']}")
    print(f"LoRA + LayerNorm trainable (base frozen)")
    print(f"3-stream architecture")
    print("=" * 60)

    # =========================================
    # Load Data
    # =========================================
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

    # =========================================
    # Dataset with 3-stream crops
    # =========================================
    class ThreeStreamDataset(Dataset):
        """Dataset that returns 3 overlapping crops from panoramic images."""
        def __init__(self, df, data_path, img_size=576, overlap=0.15, train=True):
            self.df = df.reset_index(drop=True)
            self.data_path = Path(data_path)
            self.img_size = img_size
            self.overlap = overlap
            self.train = train

            if train:
                self.transform = A.Compose([
                    A.RandomBrightnessContrast(p=0.3),
                    A.HueSaturationValue(p=0.2),
                    A.GaussNoise(var_limit=(5, 25), p=0.2),
                    A.HorizontalFlip(p=0.5),
                    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ])
            else:
                self.transform = A.Compose([
                    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ])

        def __len__(self):
            return len(self.df)

        def _extract_crops(self, img):
            """Extract 3 overlapping crops from panoramic image."""
            h, w = img.shape[:2]
            crop_w = w // 2  # Each crop is half the image width

            # Calculate positions with overlap
            overlap_px = int(crop_w * self.overlap)
            positions = [
                0,                              # Left crop
                w // 2 - crop_w // 2,           # Center crop
                w - crop_w                      # Right crop
            ]

            crops = []
            for x in positions:
                crop = img[:, x:x+crop_w]
                crop = cv2.resize(crop, (self.img_size, self.img_size))
                crops.append(crop)

            return crops

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            img_path = self.data_path / row["image_path"]

            img = cv2.imread(str(img_path))
            if img is None:
                # Return zeros if image fails to load
                dummy = torch.zeros(3, 3, self.img_size, self.img_size)
                targets = torch.zeros(3)
                return dummy, targets

            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            # Extract 3 crops
            crops = self._extract_crops(img)

            # Apply transforms to each crop
            processed_crops = []
            for crop in crops:
                if self.train:
                    # Apply augmentation independently to each crop
                    transformed = self.transform(image=crop)
                else:
                    transformed = self.transform(image=crop)
                crop_tensor = torch.from_numpy(transformed["image"].transpose(2, 0, 1)).float()
                processed_crops.append(crop_tensor)

            crops_tensor = torch.stack(processed_crops, dim=0)  # (3, 3, H, W)

            # Targets
            targets = torch.tensor([
                row["Dry_Green_g"],
                row["Dry_Dead_g"],
                row["Dry_Clover_g"]
            ], dtype=torch.float32)

            return crops_tensor, targets

    # =========================================
    # Model Architecture
    # =========================================
    class DINOv3ThreeStreamCPT(nn.Module):
        """
        DINOv3 with 3-stream architecture, LoRA, and CPT initialization.

        Key design from V5 (0.72 LB):
        - 3 overlapping crops processed independently
        - Register tokens included
        - Learned patch weighting
        - Cross-attention probe
        - Variance-weighted fusion (from V17)

        FIXED: Does NOT merge LoRA - keeps PEFT model for proper training!
        """
        def __init__(self, model_name, n_targets=3, hidden_dim=512, proj_dim=256,
                     dropout=0.1, num_register_tokens=4, num_query_tokens=4,
                     num_attn_heads=4, attn_dropout=0.1, gate_temp=1.0,
                     lora_r=8, lora_alpha=16, lora_dropout=0.05, lora_layers=8,
                     cpt_adapter_dir=None, cpt_extras_path=None):
            super().__init__()
            from peft import PeftModel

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

            # Load CPT weights using PEFT's proper load method (NO MERGE!)
            if cpt_adapter_dir and os.path.exists(cpt_adapter_dir):
                print(f"Loading CPT adapter from {cpt_adapter_dir}")

                # Load as PEFT model - this properly loads all LoRA weights
                self.backbone = PeftModel.from_pretrained(
                    self.backbone,
                    cpt_adapter_dir,
                    is_trainable=True  # Keep LoRA trainable for SFT
                )
                print("CPT adapter loaded successfully!")

                # Load LayerNorm weights from extras
                if cpt_extras_path and os.path.exists(cpt_extras_path):
                    print(f"Loading LayerNorm weights from {cpt_extras_path}")
                    extras = torch.load(cpt_extras_path, map_location="cpu", weights_only=True)
                    ln_state = extras.get("layernorm_weights", {})

                    # Load LayerNorm weights
                    backbone_state = self.backbone.state_dict()
                    loaded_ln = 0
                    for key, value in ln_state.items():
                        if key in backbone_state and backbone_state[key].shape == value.shape:
                            backbone_state[key] = value
                            loaded_ln += 1

                    self.backbone.load_state_dict(backbone_state, strict=False)
                    print(f"Loaded {loaded_ln} LayerNorm weights")
            else:
                print("No CPT checkpoint found, applying fresh LoRA...")
                # Apply fresh LoRA if no CPT
                lora_config = LoraConfig(
                    r=lora_r,
                    lora_alpha=lora_alpha,
                    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                    lora_dropout=lora_dropout,
                    bias="none",
                )
                self.backbone = get_peft_model(self.backbone, lora_config)

            # Freeze base model, keep LoRA trainable
            # PEFT already handles this, but let's also enable LayerNorm
            for name, param in self.backbone.named_parameters():
                if "lora" in name.lower():
                    param.requires_grad = True  # LoRA is trainable
                elif "norm" in name.lower():
                    param.requires_grad = True  # LayerNorm adapts to domain
                else:
                    param.requires_grad = False  # Base model frozen

            # Count trainable params
            trainable = sum(p.numel() for p in self.backbone.parameters() if p.requires_grad)
            total = sum(p.numel() for p in self.backbone.parameters())
            print(f"Backbone: {trainable:,} / {total:,} trainable ({100*trainable/total:.2f}%)")

            # Learned patch importance weights (from V5)
            self.patch_importance = nn.Sequential(
                nn.Linear(self.embed_dim, 128),
                nn.GELU(),
                nn.Linear(128, 1),
            )

            # Cross-attention probe (from V5)
            self.query_tokens = nn.Parameter(torch.randn(num_query_tokens, self.embed_dim) * 0.02)
            self.cross_attn = nn.MultiheadAttention(
                self.embed_dim, num_attn_heads, dropout=attn_dropout, batch_first=True
            )

            # Stream fusion (variance-weighted from V17)
            # Each stream produces: [cls + avg_patch + weighted_patch + cross_attn] = 4 * embed_dim
            stream_feat_dim = self.embed_dim * 4
            total_feat_dim = stream_feat_dim * 3  # 3 streams

            # Variance estimator for each stream
            self.var_estimator = nn.Sequential(
                nn.Linear(stream_feat_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, 1),
                nn.Softplus(),  # Variance must be positive
            )

            # Regression head
            self.head = nn.Sequential(
                nn.LayerNorm(stream_feat_dim),  # After fusion, we have one stream's worth
                nn.Dropout(dropout),
                nn.Linear(stream_feat_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout * 0.5),
                nn.Linear(hidden_dim, n_targets),
            )

        def _process_stream(self, x):
            """Process a single stream and return features."""
            outputs = self.backbone(x, output_hidden_states=True)
            last_hidden = outputs.last_hidden_state

            # Separate CLS, registers, and patch tokens
            # DINOv3 layout: [CLS, register1, ..., registerN, patch1, ...]
            cls_token = last_hidden[:, 0]
            patch_tokens = last_hidden[:, 1 + self.num_register_tokens:]

            # Simple average pooling over patches
            avg_patch = patch_tokens.mean(dim=1)

            # Learned weighted pooling
            importance = self.patch_importance(patch_tokens)
            importance = F.softmax(importance / self.gate_temp, dim=1)
            weighted_patch = (patch_tokens * importance).sum(dim=1)

            # Cross-attention with query tokens
            batch_size = x.shape[0]
            queries = self.query_tokens.unsqueeze(0).expand(batch_size, -1, -1)
            cross_out, _ = self.cross_attn(queries, patch_tokens, patch_tokens)
            cross_feat = cross_out.mean(dim=1)

            # Concatenate all features
            stream_feat = torch.cat([cls_token, avg_patch, weighted_patch, cross_feat], dim=-1)
            return stream_feat

        def forward(self, x):
            """
            x: (B, 3, C, H, W) - 3 streams
            """
            batch_size = x.shape[0]

            # Process each stream
            stream_feats = []
            stream_vars = []

            for i in range(3):
                stream_x = x[:, i]  # (B, C, H, W)
                feat = self._process_stream(stream_x)
                var = self.var_estimator(feat)

                stream_feats.append(feat)
                stream_vars.append(var)

            # Stack for fusion
            stream_feats = torch.stack(stream_feats, dim=1)  # (B, 3, D)
            stream_vars = torch.stack(stream_vars, dim=1)    # (B, 3, 1)

            # Variance-weighted fusion (from V17)
            # Higher variance = less reliable = lower weight
            weights = 1.0 / (stream_vars + 1e-6)
            weights = weights / weights.sum(dim=1, keepdim=True)  # Normalize

            fused = (stream_feats * weights).sum(dim=1)  # (B, D)

            # Regression
            out = self.head(fused)
            return F.softplus(out)  # Ensure positive outputs

    # =========================================
    # Training Loop
    # =========================================
    kf = KFold(n_splits=CONFIG["n_folds"], shuffle=True, random_state=CONFIG["seed"])
    fold_results = []
    md5_manifest = {}

    for fold, (train_idx, val_idx) in enumerate(kf.split(train_df)):
        print(f"\n{'='*60}")
        print(f"FOLD {fold + 1}/{CONFIG['n_folds']}")
        print(f"{'='*60}")

        train_fold = train_df.iloc[train_idx]
        val_fold = train_df.iloc[val_idx]

        train_dataset = ThreeStreamDataset(
            train_fold, data_path, img_size=CONFIG["img_size"],
            overlap=CONFIG["stream_overlap"], train=True
        )
        val_dataset = ThreeStreamDataset(
            val_fold, data_path, img_size=CONFIG["img_size"],
            overlap=CONFIG["stream_overlap"], train=False
        )

        train_loader = DataLoader(train_dataset, batch_size=CONFIG["batch_size"],
                                  shuffle=True, num_workers=4, drop_last=True)
        val_loader = DataLoader(val_dataset, batch_size=CONFIG["batch_size"],
                                shuffle=False, num_workers=4)

        # Create model
        cpt_adapter = CONFIG["cpt_adapter_dir"] if CONFIG["use_cpt"] else None
        cpt_extras = CONFIG["cpt_extras_path"] if CONFIG["use_cpt"] else None
        model = DINOv3ThreeStreamCPT(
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
            lora_r=CONFIG["lora_r"],
            lora_alpha=CONFIG["lora_alpha"],
            lora_dropout=CONFIG["lora_dropout"],
            lora_layers=CONFIG["lora_layers"],
            cpt_adapter_dir=cpt_adapter,
            cpt_extras_path=cpt_extras,
        ).to(device)

        # Optimizer with separate LRs for LoRA, LayerNorm, and Head
        # Use param IDs to avoid duplicates
        head_param_ids = {id(p) for n, p in model.named_parameters()
                          if p.requires_grad and "backbone" not in n}

        lora_params = []
        ln_params = []
        head_params = []

        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue

            if id(param) in head_param_ids:
                head_params.append(param)
            elif "lora" in name.lower():
                lora_params.append(param)
            elif "norm" in name.lower():
                ln_params.append(param)
            else:
                # Other trainable params go with head LR
                head_params.append(param)

        print(f"Optimizer groups:")
        print(f"  LoRA params: {sum(p.numel() for p in lora_params):,} (lr={CONFIG['lora_lr']})")
        print(f"  LayerNorm params: {sum(p.numel() for p in ln_params):,} (lr={CONFIG['layernorm_lr']})")
        print(f"  Head params: {sum(p.numel() for p in head_params):,} (lr={CONFIG['head_lr']})")

        # Build optimizer groups (only include non-empty groups)
        param_groups = []
        if lora_params:
            param_groups.append({"params": lora_params, "lr": CONFIG["lora_lr"]})
        if ln_params:
            param_groups.append({"params": ln_params, "lr": CONFIG["layernorm_lr"]})
        if head_params:
            param_groups.append({"params": head_params, "lr": CONFIG["head_lr"]})

        optimizer = torch.optim.AdamW(param_groups, weight_decay=CONFIG["weight_decay"])

        criterion = nn.HuberLoss()
        scaler = GradScaler()

        best_r2 = -float("inf")
        best_model_state = None
        patience_counter = 0

        for epoch in range(CONFIG["epochs"]):
            # Training
            model.train()
            train_loss = 0
            train_preds, train_targets = [], []

            pbar = tqdm(train_loader, desc=f"Fold {fold+1} Epoch {epoch+1}")
            for crops, targets in pbar:
                crops = crops.to(device)
                targets = targets.to(device)

                optimizer.zero_grad()

                with autocast():
                    preds = model(crops)
                    loss = criterion(preds, targets)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                train_loss += loss.item()
                train_preds.append(preds.detach().cpu())
                train_targets.append(targets.cpu())

                pbar.set_postfix({"loss": f"{loss.item():.4f}"})

            train_preds = torch.cat(train_preds, dim=0).numpy()
            train_targets = torch.cat(train_targets, dim=0).numpy()
            train_r2 = r2_score(train_targets, train_preds)

            # Validation
            model.eval()
            val_preds, val_targets_list = [], []

            with torch.no_grad():
                for crops, targets in val_loader:
                    crops = crops.to(device)

                    with autocast():
                        preds = model(crops)

                    val_preds.append(preds.cpu())
                    val_targets_list.append(targets)

            val_preds = torch.cat(val_preds, dim=0).numpy()
            val_targets = torch.cat(val_targets_list, dim=0).numpy()
            val_r2 = r2_score(val_targets, val_preds)

            print(f"Epoch {epoch+1}: Train R²={train_r2:.4f}, Val R²={val_r2:.4f}")

            # Early stopping
            if val_r2 > best_r2:
                best_r2 = val_r2
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
                print(f"  New best! Val R² = {best_r2:.4f}")
            else:
                patience_counter += 1
                if patience_counter >= CONFIG["patience"]:
                    print(f"  Early stopping after {epoch+1} epochs")
                    break

        # Save best model
        save_path = data_path / f"dinov3_v10_cpt_sft_fold{fold}.pth"
        md5 = save_weights_verified(best_model_state, save_path, vol)
        md5_manifest[f"fold{fold}"] = {"md5": md5, "r2": float(best_r2)}
        fold_results.append(best_r2)

        print(f"Fold {fold+1} Best R²: {best_r2:.4f}")

        # Cleanup
        del model, optimizer, train_loader, val_loader
        gc.collect()
        torch.cuda.empty_cache()

    # =========================================
    # Summary
    # =========================================
    mean_r2 = np.mean(fold_results)
    std_r2 = np.std(fold_results)

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    print(f"Fold R² scores: {[f'{r:.4f}' for r in fold_results]}")
    print(f"Mean R²: {mean_r2:.4f} ± {std_r2:.4f}")
    print(f"CPT used: {CONFIG['use_cpt']}")

    # Save manifest
    manifest = {
        "model": "DINOv3 V10 CPT+SFT (FIXED - no merge)",
        "version": "v10_fixed",
        "cpt_used": CONFIG["use_cpt"],
        "cpt_adapter_dir": CONFIG["cpt_adapter_dir"],
        "fixes": [
            "No merge_and_unload() - keeps LoRA trainable",
            "PeftModel.from_pretrained() for proper adapter loading",
            "LayerNorm weights loaded from extras file",
            "Separate optimizer groups with correct LRs"
        ],
        "config": CONFIG,
        "fold_results": fold_results,
        "mean_r2": float(mean_r2),
        "std_r2": float(std_r2),
        "files": md5_manifest,
    }
    manifest_path = data_path / "dinov3_v10_cpt_sft_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    vol.commit()

    return manifest


@app.local_entrypoint()
def main():
    result = train_dinov3_v10_cpt_sft.remote()
    print(f"\nResult: {json.dumps(result, indent=2)}")
