"""
Comprehensive Biomass Model - EfficientNetV2-L Backbone
For ensemble diversity with the ConvNeXt-L model
"""
import modal

app = modal.App("train-comprehensive-effnet-biomass")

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
    timeout=21600,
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

    IMAGE_SIZE = 384
    BATCH_SIZE = 8
    NUM_EPOCHS = 300
    LR = 1e-3
    BACKBONE_LR_MULT = 0.01
    WEIGHT_DECAY = 0.01
    NUM_CHANNELS = 6

    BIOMASS_LOSS_WEIGHT = 1.0
    HEIGHT_LOSS_WEIGHT = 0.3
    NDVI_LOSS_WEIGHT = 0.2
    SPECIES_LOSS_WEIGHT = 0.2

    def compute_vegetation_indices(img):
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

    # Load data
    train_df = pd.read_csv(DATA_DIR / "train.csv")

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
        }
        for _, row in img_rows.iterrows():
            row_data[row["target_name"]] = row["target"]
        if all(t in row_data for t in ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g"]):
            img_data.append(row_data)

    image_df = pd.DataFrame(img_data)
    print(f"Total images: {len(image_df)}")

    species_encoder = LabelEncoder()
    state_encoder = LabelEncoder()
    image_df["species_encoded"] = species_encoder.fit_transform(image_df["Species"])
    image_df["state_encoded"] = state_encoder.fit_transform(image_df["State"])

    num_species = len(species_encoder.classes_)
    num_states = len(state_encoder.classes_)

    height_mean = image_df["Height_Ave_cm"].mean()
    height_std = image_df["Height_Ave_cm"].std()
    ndvi_mean = image_df["Pre_GSHH_NDVI"].mean()
    ndvi_std = image_df["Pre_GSHH_NDVI"].std()

    metadata_info = {
        "species_classes": list(species_encoder.classes_),
        "state_classes": list(state_encoder.classes_),
        "height_mean": float(height_mean),
        "height_std": float(height_std),
        "ndvi_mean": float(ndvi_mean),
        "ndvi_std": float(ndvi_std),
        "num_species": num_species,
        "num_states": num_states,
        "backbone": "efficientnetv2_l",
    }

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

            img_6ch = compute_vegetation_indices(img)
            img_6ch = (img_6ch - MEAN) / STD
            img_6ch = np.transpose(img_6ch, (2, 0, 1)).astype(np.float32)

            biomass_targets = torch.tensor([
                row["Dry_Green_g"], row["Dry_Dead_g"], row["Dry_Clover_g"],
            ], dtype=torch.float32)

            height_normalized = (row["Height_Ave_cm"] - height_mean) / height_std
            ndvi_normalized = (row["Pre_GSHH_NDVI"] - ndvi_mean) / ndvi_std

            metadata = {
                "height": torch.tensor(height_normalized, dtype=torch.float32),
                "ndvi": torch.tensor(ndvi_normalized, dtype=torch.float32),
                "species": torch.tensor(row["species_encoded"], dtype=torch.long),
                "state": torch.tensor(row["state_encoded"], dtype=torch.long),
            }

            return torch.tensor(img_6ch), biomass_targets, metadata

    class FiLMLayer(nn.Module):
        def __init__(self, feature_dim, condition_dim):
            super().__init__()
            self.gamma = nn.Linear(condition_dim, feature_dim)
            self.beta = nn.Linear(condition_dim, feature_dim)

        def forward(self, x, condition):
            gamma = self.gamma(condition)
            beta = self.beta(condition)
            return x * (1 + gamma) + beta

    class ComprehensiveEfficientNetModel(nn.Module):
        def __init__(self, num_species, num_states, in_channels=6):
            super().__init__()

            # EfficientNetV2-L backbone
            self.backbone = timm.create_model(
                "tf_efficientnetv2_l.in21k_ft_in1k",
                pretrained=True,
                num_classes=0,
                in_chans=3,
            )

            # Modify first conv for 6 channels
            old_conv = self.backbone.conv_stem
            new_conv = nn.Conv2d(
                in_channels=in_channels,
                out_channels=old_conv.out_channels,
                kernel_size=old_conv.kernel_size,
                stride=old_conv.stride,
                padding=old_conv.padding,
                bias=old_conv.bias is not None,
            )
            with torch.no_grad():
                new_conv.weight[:, :3, :, :] = old_conv.weight
                rgb_mean = old_conv.weight.mean(dim=1, keepdim=True)
                new_conv.weight[:, 3:, :, :] = rgb_mean.expand(-1, in_channels - 3, -1, -1)
            self.backbone.conv_stem = new_conv

            feature_dim = 1280  # EfficientNetV2-L feature dim

            # Auxiliary heads
            self.height_head = nn.Sequential(
                nn.Linear(feature_dim, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.2),
                nn.Linear(256, 1),
            )
            self.ndvi_head = nn.Sequential(
                nn.Linear(feature_dim, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.2),
                nn.Linear(256, 1),
            )
            self.species_head = nn.Sequential(
                nn.Linear(feature_dim, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.2),
                nn.Linear(256, num_species),
            )

            # Embeddings
            self.species_embedding = nn.Embedding(num_species, 64)
            self.state_embedding = nn.Embedding(num_states, 32)
            condition_dim = 1 + 1 + 64 + 32

            self.film = FiLMLayer(feature_dim, condition_dim)

            # Target-specific heads
            self.green_head = nn.Sequential(
                nn.Linear(feature_dim, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.3),
                nn.Linear(512, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.2),
                nn.Linear(128, 1),
            )
            self.dead_head = nn.Sequential(
                nn.Linear(feature_dim, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.3),
                nn.Linear(512, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.2),
                nn.Linear(128, 1),
            )
            self.clover_head = nn.Sequential(
                nn.Linear(feature_dim, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.3),
                nn.Linear(512, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.2),
                nn.Linear(128, 1),
            )

            self.num_species = num_species

        def forward(self, x, metadata=None, use_predicted_metadata=False):
            features = self.backbone(x)

            pred_height = self.height_head(features)
            pred_ndvi = self.ndvi_head(features)
            pred_species_logits = self.species_head(features)

            if metadata is not None and not use_predicted_metadata:
                height_cond = metadata["height"].unsqueeze(1)
                ndvi_cond = metadata["ndvi"].unsqueeze(1)
                species_embed = self.species_embedding(metadata["species"])
                state_embed = self.state_embedding(metadata["state"])
            else:
                height_cond = pred_height
                ndvi_cond = pred_ndvi
                species_probs = F.softmax(pred_species_logits, dim=1)
                species_embed = species_probs @ self.species_embedding.weight
                state_embed = self.state_embedding.weight.mean(dim=0, keepdim=True).expand(x.size(0), -1)

            condition = torch.cat([height_cond, ndvi_cond, species_embed, state_embed], dim=1)
            conditioned_features = self.film(features, condition)

            pred_green = self.green_head(conditioned_features)
            pred_dead = self.dead_head(conditioned_features)
            pred_clover = self.clover_head(conditioned_features)

            biomass_preds = torch.cat([pred_green, pred_dead, pred_clover], dim=1)
            biomass_preds = F.softplus(biomass_preds)

            return {
                "biomass": biomass_preds,
                "height": pred_height,
                "ndvi": pred_ndvi,
                "species_logits": pred_species_logits,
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

    def competition_loss(pred_primitives, target_primitives):
        pred_green, pred_dead, pred_clover = pred_primitives[:, 0], pred_primitives[:, 1], pred_primitives[:, 2]
        true_green, true_dead, true_clover = target_primitives[:, 0], target_primitives[:, 1], target_primitives[:, 2]

        pred_gdm = pred_green + pred_clover
        pred_total = pred_green + pred_dead + pred_clover
        true_gdm = true_green + true_clover
        true_total = true_green + true_dead + true_clover

        pred_all = torch.stack([pred_green, pred_dead, pred_clover, pred_gdm, pred_total], dim=1)
        true_all = torch.stack([true_green, true_dead, true_clover, true_gdm, true_total], dim=1)

        weights = torch.tensor([0.1, 0.1, 0.1, 0.2, 0.5], device=pred_all.device)
        log_pred = torch.log1p(pred_all)
        log_true = torch.log1p(true_all)
        per_target_loss = F.mse_loss(log_pred, log_true, reduction="none").mean(dim=0)
        return (per_target_loss * weights).sum()

    def auxiliary_loss(outputs, metadata):
        height_loss = F.mse_loss(outputs["height"].squeeze(), metadata["height"])
        ndvi_loss = F.mse_loss(outputs["ndvi"].squeeze(), metadata["ndvi"])
        species_loss = F.cross_entropy(outputs["species_logits"], metadata["species"])
        return height_loss, ndvi_loss, species_loss

    train_dataset = BiomassDataset(image_df, DATA_DIR, transform=train_transform)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)

    model = ComprehensiveEfficientNetModel(num_species=num_species, num_states=num_states, in_channels=NUM_CHANNELS).to(DEVICE)
    print(f"Total params: {sum(p.numel() for p in model.parameters()):,}")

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

    print(f"\nStarting EfficientNetV2-L training for {NUM_EPOCHS} epochs...")

    for epoch in range(NUM_EPOCHS):
        model.train()
        epoch_loss = 0

        for img, biomass_targets, metadata in tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}"):
            img = img.to(DEVICE)
            biomass_targets = biomass_targets.to(DEVICE)
            metadata = {k: v.to(DEVICE) for k, v in metadata.items()}

            optimizer.zero_grad()

            with autocast():
                outputs = model(img, metadata=metadata, use_predicted_metadata=False)
                biomass_loss = competition_loss(outputs["biomass"], biomass_targets)
                height_loss, ndvi_loss, species_loss = auxiliary_loss(outputs, metadata)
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

            epoch_loss += biomass_loss.item()

        avg_loss = epoch_loss / len(train_loader)

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}: biomass_loss={avg_loss:.4f}")

        if avg_loss < best_train_loss:
            best_train_loss = avg_loss
            best_state = {
                "model_state_dict": model.state_dict(),
                "biomass_loss": best_train_loss,
                "epoch": epoch + 1,
                "metadata_info": metadata_info,
            }
            print(f"  ** New best: {best_train_loss:.4f} **")

    if best_state:
        torch.save(best_state, DATA_DIR / "comprehensive_effnet_best.pth")
        print(f"\nSaved best EfficientNetV2-L model: {best_train_loss:.4f}")

    volume.commit()

    return {"best_biomass_loss": best_train_loss, "best_epoch": best_state["epoch"] if best_state else 0}


@app.local_entrypoint()
def main():
    result = train.remote()
    print(f"\nEfficientNetV2-L Training Complete")
    print(f"Best Biomass Loss: {result['best_biomass_loss']:.4f}")
    print(f"Best Epoch: {result['best_epoch']}")
