"""
Comprehensive Biomass Prediction Model
=======================================
Implements all 3 phases:
1. Multi-Task Learning: Predict Height, NDVI, Species + Biomass jointly
2. Metadata-Conditioned: Use predicted/actual metadata to condition prediction
3. Target-Specific Heads: Separate heads for Green, Dead, Clover

Key Features:
- Log-space loss (log1p transformation)
- Full metadata utilization (Height, NDVI, Species, State, Date)
- Multiple backbones for ensemble
- FiLM conditioning for metadata
"""
import modal

app = modal.App("train-comprehensive-biomass")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1-mesa-glx", "libglib2.0-0")
    .pip_install(
        "torch",
        "torchvision",
        "timm",
        "pandas",
        "numpy",
        "opencv-python-headless",
        "pillow",
        "albumentations",
        "tqdm",
        "scikit-learn",
    )
)

volume = modal.Volume.from_name("biomass-data", create_if_missing=True)


@app.function(
    image=image,
    gpu="A100",
    timeout=21600,  # 6 hours
    volumes={"/data": volume},
)
def train():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    from torch.cuda.amp import GradScaler, autocast
    import timm
    import pandas as pd
    import numpy as np
    import cv2
    from pathlib import Path
    import albumentations as A
    from tqdm import tqdm
    from sklearn.preprocessing import LabelEncoder
    import json

    DATA_DIR = Path("/data")
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {DEVICE}")

    # ==================== HYPERPARAMETERS ====================
    IMAGE_SIZE = 384
    BATCH_SIZE = 8
    NUM_EPOCHS = 300
    LR = 1e-3
    BACKBONE_LR_MULT = 0.01
    WEIGHT_DECAY = 0.01
    NUM_CHANNELS = 6

    # Loss weights
    BIOMASS_LOSS_WEIGHT = 1.0
    HEIGHT_LOSS_WEIGHT = 0.3
    NDVI_LOSS_WEIGHT = 0.2
    SPECIES_LOSS_WEIGHT = 0.2

    # Target weights for competition metric
    TARGET_WEIGHTS = {
        "Dry_Green_g": 0.1,
        "Dry_Dead_g": 0.1,
        "Dry_Clover_g": 0.1,
        "GDM_g": 0.2,
        "Dry_Total_g": 0.5,
    }

    # ==================== DATA PREPROCESSING ====================
    def compute_vegetation_indices(img):
        """Compute 6-channel vegetation indices"""
        img_float = img.astype(np.float32) / 255.0
        R, G, B = img_float[:, :, 0], img_float[:, :, 1], img_float[:, :, 2]
        eps = 1e-6

        exg = np.clip((2 * G - R - B + 1) / 2, 0, 1)
        vari = np.clip(((G - R) / (G + R - B + eps) + 1) / 2, 0, 1)
        gli = np.clip(((2 * G - R - B) / (2 * G + R + B + eps) + 1) / 2, 0, 1)

        return np.stack([R, G, B, exg, vari, gli], axis=-1)

    MEAN = np.array([0.485, 0.456, 0.406, 0.5, 0.5, 0.5])
    STD = np.array([0.229, 0.224, 0.225, 0.25, 0.25, 0.25])

    train_transform = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.OneOf([
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2),
            A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=20),
        ], p=0.3),
    ])

    # ==================== LOAD AND PROCESS DATA ====================
    train_df = pd.read_csv(DATA_DIR / "train.csv")

    # Get unique images with all metadata
    img_data = []
    for img_path in train_df["image_path"].unique():
        img_rows = train_df[train_df["image_path"] == img_path]
        first_row = img_rows.iloc[0]

        row_data = {
            "image_path": img_path,
            "Height_Ave_cm": first_row["Height_Ave_cm"],
            "Pre_GSHH_NDVI": first_row["Pre_GSHH_NDVI"],
            "Species": first_row["Species"],
            "State": first_row["State"],
            "Sampling_Date": first_row["Sampling_Date"],
        }

        # Get all biomass targets
        for _, row in img_rows.iterrows():
            row_data[row["target_name"]] = row["target"]

        if all(t in row_data for t in ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g"]):
            img_data.append(row_data)

    image_df = pd.DataFrame(img_data)
    print(f"Total images: {len(image_df)}")

    # Encode categorical features
    species_encoder = LabelEncoder()
    state_encoder = LabelEncoder()

    image_df["species_encoded"] = species_encoder.fit_transform(image_df["Species"])
    image_df["state_encoded"] = state_encoder.fit_transform(image_df["State"])

    num_species = len(species_encoder.classes_)
    num_states = len(state_encoder.classes_)

    print(f"Number of species: {num_species}")
    print(f"Number of states: {num_states}")
    print(f"Species: {list(species_encoder.classes_)}")

    # Normalize Height and NDVI for training
    height_mean = image_df["Height_Ave_cm"].mean()
    height_std = image_df["Height_Ave_cm"].std()
    ndvi_mean = image_df["Pre_GSHH_NDVI"].mean()
    ndvi_std = image_df["Pre_GSHH_NDVI"].std()

    print(f"Height: mean={height_mean:.2f}, std={height_std:.2f}")
    print(f"NDVI: mean={ndvi_mean:.2f}, std={ndvi_std:.2f}")

    # Save encoders and stats for inference
    metadata_info = {
        "species_classes": list(species_encoder.classes_),
        "state_classes": list(state_encoder.classes_),
        "height_mean": float(height_mean),
        "height_std": float(height_std),
        "ndvi_mean": float(ndvi_mean),
        "ndvi_std": float(ndvi_std),
        "num_species": num_species,
        "num_states": num_states,
    }

    # ==================== DATASET ====================
    class BiomassDataset(Dataset):
        def __init__(self, df, data_dir, transform=None):
            self.df = df.reset_index(drop=True)
            self.data_dir = Path(data_dir)
            self.transform = transform

        def __len__(self):
            return len(self.df)

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            img_path = self.data_dir / row["image_path"]
            img = cv2.imread(str(img_path))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

            if self.transform:
                augmented = self.transform(image=img)
                img = augmented["image"]

            # 6-channel image
            img_6ch = compute_vegetation_indices(img)
            img_6ch = (img_6ch - MEAN) / STD
            img_6ch = np.transpose(img_6ch, (2, 0, 1)).astype(np.float32)

            # Biomass targets (3 primary)
            biomass_targets = torch.tensor([
                row["Dry_Green_g"],
                row["Dry_Dead_g"],
                row["Dry_Clover_g"],
            ], dtype=torch.float32)

            # Metadata targets for auxiliary prediction
            height_normalized = (row["Height_Ave_cm"] - height_mean) / height_std
            ndvi_normalized = (row["Pre_GSHH_NDVI"] - ndvi_mean) / ndvi_std

            metadata = {
                "height": torch.tensor(height_normalized, dtype=torch.float32),
                "height_raw": torch.tensor(row["Height_Ave_cm"], dtype=torch.float32),
                "ndvi": torch.tensor(ndvi_normalized, dtype=torch.float32),
                "ndvi_raw": torch.tensor(row["Pre_GSHH_NDVI"], dtype=torch.float32),
                "species": torch.tensor(row["species_encoded"], dtype=torch.long),
                "state": torch.tensor(row["state_encoded"], dtype=torch.long),
            }

            return torch.tensor(img_6ch), biomass_targets, metadata

    # ==================== MODEL ARCHITECTURE ====================
    class FiLMLayer(nn.Module):
        """Feature-wise Linear Modulation for conditioning on metadata"""
        def __init__(self, feature_dim, condition_dim):
            super().__init__()
            self.gamma = nn.Linear(condition_dim, feature_dim)
            self.beta = nn.Linear(condition_dim, feature_dim)

        def forward(self, x, condition):
            gamma = self.gamma(condition)
            beta = self.beta(condition)
            return x * (1 + gamma) + beta

    class ComprehensiveBiomassModel(nn.Module):
        """
        Multi-Task Model with:
        1. Backbone: ConvNeXt-L for image features
        2. Auxiliary heads: Height, NDVI, Species prediction
        3. Metadata conditioning: FiLM layers
        4. Target-specific heads: Separate heads for each biomass type
        """
        def __init__(self, num_species, num_states, in_channels=6):
            super().__init__()

            # Primary backbone
            self.backbone = timm.create_model(
                "convnext_large.fb_in22k_ft_in1k_384",
                pretrained=True,
                num_classes=0,
                in_chans=3,
            )

            # Modify first conv for 6 channels
            old_conv = self.backbone.stem[0]
            new_conv = nn.Conv2d(
                in_channels=in_channels,
                out_channels=old_conv.out_channels,
                kernel_size=old_conv.kernel_size,
                stride=old_conv.stride,
                padding=old_conv.padding,
            )
            with torch.no_grad():
                new_conv.weight[:, :3, :, :] = old_conv.weight
                rgb_mean = old_conv.weight.mean(dim=1, keepdim=True)
                new_conv.weight[:, 3:, :, :] = rgb_mean.expand(-1, in_channels - 3, -1, -1)
                if old_conv.bias is not None:
                    new_conv.bias = old_conv.bias
            self.backbone.stem[0] = new_conv

            feature_dim = 1536  # ConvNeXt-L feature dim

            # ===== AUXILIARY HEADS (Phase 1: Multi-Task Learning) =====
            # Height prediction head
            self.height_head = nn.Sequential(
                nn.Linear(feature_dim, 256),
                nn.LayerNorm(256),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(256, 1),
            )

            # NDVI prediction head
            self.ndvi_head = nn.Sequential(
                nn.Linear(feature_dim, 256),
                nn.LayerNorm(256),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(256, 1),
            )

            # Species classification head
            self.species_head = nn.Sequential(
                nn.Linear(feature_dim, 256),
                nn.LayerNorm(256),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(256, num_species),
            )

            # ===== METADATA CONDITIONING (Phase 2) =====
            # Embeddings for categorical features
            self.species_embedding = nn.Embedding(num_species, 64)
            self.state_embedding = nn.Embedding(num_states, 32)

            # Condition dimension: height(1) + ndvi(1) + species_embed(64) + state_embed(32) = 98
            condition_dim = 1 + 1 + 64 + 32

            # FiLM conditioning layer
            self.film = FiLMLayer(feature_dim, condition_dim)

            # ===== TARGET-SPECIFIC HEADS (Phase 3) =====
            # Separate heads for each target type
            self.green_head = nn.Sequential(
                nn.Linear(feature_dim, 512),
                nn.LayerNorm(512),
                nn.GELU(),
                nn.Dropout(0.3),
                nn.Linear(512, 128),
                nn.LayerNorm(128),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(128, 1),
            )

            self.dead_head = nn.Sequential(
                nn.Linear(feature_dim, 512),
                nn.LayerNorm(512),
                nn.GELU(),
                nn.Dropout(0.3),
                nn.Linear(512, 128),
                nn.LayerNorm(128),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(128, 1),
            )

            self.clover_head = nn.Sequential(
                nn.Linear(feature_dim, 512),
                nn.LayerNorm(512),
                nn.GELU(),
                nn.Dropout(0.3),
                nn.Linear(512, 128),
                nn.LayerNorm(128),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(128, 1),
            )

            self.num_species = num_species
            self.num_states = num_states

        def forward(self, x, metadata=None, use_predicted_metadata=False):
            """
            Forward pass with optional metadata conditioning.

            During training: Use ground truth metadata
            During inference: Use predicted metadata from auxiliary heads
            """
            # Get backbone features
            features = self.backbone(x)  # [B, 1536]

            # ===== AUXILIARY PREDICTIONS =====
            pred_height = self.height_head(features)  # [B, 1]
            pred_ndvi = self.ndvi_head(features)  # [B, 1]
            pred_species_logits = self.species_head(features)  # [B, num_species]

            # ===== METADATA CONDITIONING =====
            if metadata is not None and not use_predicted_metadata:
                # Training mode: use ground truth metadata
                height_cond = metadata["height"].unsqueeze(1)  # [B, 1]
                ndvi_cond = metadata["ndvi"].unsqueeze(1)  # [B, 1]
                species_embed = self.species_embedding(metadata["species"])  # [B, 64]
                state_embed = self.state_embedding(metadata["state"])  # [B, 32]
            else:
                # Inference mode: use predicted metadata
                height_cond = pred_height  # [B, 1]
                ndvi_cond = pred_ndvi  # [B, 1]
                # Use softmax probabilities for soft species embedding
                species_probs = F.softmax(pred_species_logits, dim=1)  # [B, num_species]
                species_embed = species_probs @ self.species_embedding.weight  # [B, 64]
                # For state, we don't predict it (use a learned default)
                state_embed = self.state_embedding.weight.mean(dim=0, keepdim=True).expand(x.size(0), -1)

            # Concatenate conditioning features
            condition = torch.cat([height_cond, ndvi_cond, species_embed, state_embed], dim=1)

            # Apply FiLM conditioning
            conditioned_features = self.film(features, condition)

            # ===== TARGET-SPECIFIC PREDICTIONS =====
            pred_green = self.green_head(conditioned_features)
            pred_dead = self.dead_head(conditioned_features)
            pred_clover = self.clover_head(conditioned_features)

            # Stack and apply softplus for non-negative outputs
            biomass_preds = torch.cat([pred_green, pred_dead, pred_clover], dim=1)
            biomass_preds = F.softplus(biomass_preds)

            return {
                "biomass": biomass_preds,  # [B, 3]
                "height": pred_height,  # [B, 1]
                "ndvi": pred_ndvi,  # [B, 1]
                "species_logits": pred_species_logits,  # [B, num_species]
            }

        def get_trainable_params(self, lr, backbone_lr_mult):
            backbone_params, other_params = [], []
            for name, param in self.named_parameters():
                if not param.requires_grad:
                    continue
                if "backbone" in name:
                    backbone_params.append(param)
                else:
                    other_params.append(param)
            return [
                {"params": backbone_params, "lr": lr * backbone_lr_mult},
                {"params": other_params, "lr": lr},
            ]

    # ==================== LOSS FUNCTIONS ====================
    def log_space_mse_loss(pred, target, eps=1e-6):
        """MSE loss in log space (log1p transformation)"""
        pred_log = torch.log1p(pred + eps)
        target_log = torch.log1p(target + eps)
        return F.mse_loss(pred_log, target_log)

    def competition_loss(pred_primitives, target_primitives):
        """
        Competition-aligned loss with proper weighting.
        Uses log-space MSE for all targets.
        """
        pred_green = pred_primitives[:, 0]
        pred_dead = pred_primitives[:, 1]
        pred_clover = pred_primitives[:, 2]

        true_green = target_primitives[:, 0]
        true_dead = target_primitives[:, 1]
        true_clover = target_primitives[:, 2]

        # Derived targets
        pred_gdm = pred_green + pred_clover
        pred_total = pred_green + pred_dead + pred_clover
        true_gdm = true_green + true_clover
        true_total = true_green + true_dead + true_clover

        # Stack all targets
        pred_all = torch.stack([pred_green, pred_dead, pred_clover, pred_gdm, pred_total], dim=1)
        true_all = torch.stack([true_green, true_dead, true_clover, true_gdm, true_total], dim=1)

        # Log-space MSE with competition weights
        weights = torch.tensor([0.1, 0.1, 0.1, 0.2, 0.5], device=pred_all.device)
        log_pred = torch.log1p(pred_all)
        log_true = torch.log1p(true_all)
        per_target_loss = F.mse_loss(log_pred, log_true, reduction="none").mean(dim=0)

        return (per_target_loss * weights).sum()

    def auxiliary_loss(outputs, metadata):
        """Loss for auxiliary predictions (height, ndvi, species)"""
        # Height loss (MSE on normalized values)
        height_loss = F.mse_loss(outputs["height"].squeeze(), metadata["height"])

        # NDVI loss (MSE on normalized values)
        ndvi_loss = F.mse_loss(outputs["ndvi"].squeeze(), metadata["ndvi"])

        # Species loss (Cross-entropy)
        species_loss = F.cross_entropy(outputs["species_logits"], metadata["species"])

        return height_loss, ndvi_loss, species_loss

    # ==================== TRAINING ====================
    train_dataset = BiomassDataset(image_df, DATA_DIR, transform=train_transform)
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True
    )

    model = ComprehensiveBiomassModel(
        num_species=num_species,
        num_states=num_states,
        in_channels=NUM_CHANNELS
    ).to(DEVICE)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params: {total_params:,}")
    print(f"Trainable params: {trainable_params:,}")

    param_groups = model.get_trainable_params(LR, BACKBONE_LR_MULT)
    optimizer = torch.optim.AdamW(param_groups, weight_decay=WEIGHT_DECAY)

    total_steps = len(train_loader) * NUM_EPOCHS
    warmup_steps = len(train_loader) * 10

    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / (total_steps - warmup_steps)
        return 0.5 * (1 + np.cos(np.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = GradScaler()

    best_train_loss = float("inf")
    best_state = None

    print(f"\n{'='*60}")
    print(f"Starting Comprehensive Training for {NUM_EPOCHS} epochs...")
    print(f"{'='*60}\n")

    for epoch in range(NUM_EPOCHS):
        model.train()
        epoch_biomass_loss = 0
        epoch_height_loss = 0
        epoch_ndvi_loss = 0
        epoch_species_loss = 0
        epoch_total_loss = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}")
        for img, biomass_targets, metadata in pbar:
            img = img.to(DEVICE)
            biomass_targets = biomass_targets.to(DEVICE)
            metadata = {k: v.to(DEVICE) for k, v in metadata.items()}

            optimizer.zero_grad()

            with autocast():
                # Forward pass with ground truth metadata conditioning
                outputs = model(img, metadata=metadata, use_predicted_metadata=False)

                # Biomass loss
                biomass_loss = competition_loss(outputs["biomass"], biomass_targets)

                # Auxiliary losses
                height_loss, ndvi_loss, species_loss = auxiliary_loss(outputs, metadata)

                # Combined loss
                total_loss = (
                    BIOMASS_LOSS_WEIGHT * biomass_loss +
                    HEIGHT_LOSS_WEIGHT * height_loss +
                    NDVI_LOSS_WEIGHT * ndvi_loss +
                    SPECIES_LOSS_WEIGHT * species_loss
                )

            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            epoch_biomass_loss += biomass_loss.item()
            epoch_height_loss += height_loss.item()
            epoch_ndvi_loss += ndvi_loss.item()
            epoch_species_loss += species_loss.item()
            epoch_total_loss += total_loss.item()

            pbar.set_postfix({
                "bio": f"{biomass_loss.item():.3f}",
                "hgt": f"{height_loss.item():.3f}",
            })

        # Epoch averages
        n_batches = len(train_loader)
        avg_biomass = epoch_biomass_loss / n_batches
        avg_height = epoch_height_loss / n_batches
        avg_ndvi = epoch_ndvi_loss / n_batches
        avg_species = epoch_species_loss / n_batches
        avg_total = epoch_total_loss / n_batches

        if (epoch + 1) % 10 == 0:
            print(f"\nEpoch {epoch+1}:")
            print(f"  Biomass: {avg_biomass:.4f}, Height: {avg_height:.4f}")
            print(f"  NDVI: {avg_ndvi:.4f}, Species: {avg_species:.4f}")
            print(f"  Total: {avg_total:.4f}")

        # Track best based on biomass loss (main objective)
        if avg_biomass < best_train_loss:
            best_train_loss = avg_biomass
            best_state = {
                "model_state_dict": model.state_dict(),
                "biomass_loss": best_train_loss,
                "total_loss": avg_total,
                "epoch": epoch + 1,
                "metadata_info": metadata_info,
            }
            print(f"  ** New best biomass_loss: {best_train_loss:.4f} **")

    # Save best model
    if best_state:
        torch.save(best_state, DATA_DIR / "comprehensive_best.pth")
        print(f"\nSaved best model: biomass_loss={best_train_loss:.4f} at epoch {best_state['epoch']}")

    # Save final model
    final_state = {
        "model_state_dict": model.state_dict(),
        "biomass_loss": avg_biomass,
        "total_loss": avg_total,
        "epoch": NUM_EPOCHS,
        "metadata_info": metadata_info,
    }
    torch.save(final_state, DATA_DIR / "comprehensive_final.pth")
    print(f"Saved final model: biomass_loss={avg_biomass:.4f}")

    # Save metadata info separately for inference
    with open(DATA_DIR / "metadata_info.json", "w") as f:
        json.dump(metadata_info, f)

    volume.commit()

    return {
        "best_biomass_loss": best_train_loss,
        "best_epoch": best_state["epoch"] if best_state else 0,
        "final_biomass_loss": avg_biomass,
        "metadata_info": metadata_info,
    }


@app.local_entrypoint()
def main():
    result = train.remote()
    print(f"\n{'='*60}")
    print("COMPREHENSIVE TRAINING COMPLETE")
    print(f"{'='*60}")
    print(f"Best Biomass Loss: {result['best_biomass_loss']:.4f}")
    print(f"Best Epoch: {result['best_epoch']}")
    print(f"Final Biomass Loss: {result['final_biomass_loss']:.4f}")
