"""
Calculate R2 score for RGB+Mask model on validation set.
"""

import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from tqdm import tqdm
import timm
from sklearn.metrics import r2_score, mean_squared_error

DATA_DIR = Path("/Users/sohweimeng/Documents/projects/biomass-ai/data")
WEIGHTS_DIR = Path("/Users/sohweimeng/Documents/projects/biomass-ai/kaggle_kernel")
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
IMAGE_SIZE = 384

print(f"Device: {DEVICE}")

# ===== U-Net Architecture =====
class Conv2dReLU(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size, padding=0, stride=1, use_batchnorm=True):
        conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=not use_batchnorm)
        relu = nn.ReLU(inplace=True)
        if use_batchnorm:
            bn = nn.BatchNorm2d(out_channels)
            super().__init__(conv, bn, relu)
        else:
            super().__init__(conv, relu)

class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels, use_batchnorm=True):
        super().__init__()
        self.conv1 = Conv2dReLU(in_channels + skip_channels, out_channels, kernel_size=3, padding=1, use_batchnorm=use_batchnorm)
        self.conv2 = Conv2dReLU(out_channels, out_channels, kernel_size=3, padding=1, use_batchnorm=use_batchnorm)

    def forward(self, x, skip=None):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        x = self.conv1(x)
        x = self.conv2(x)
        return x

class UnetDecoder(nn.Module):
    def __init__(self, encoder_channels, decoder_channels, n_blocks=5, use_batchnorm=True):
        super().__init__()
        encoder_channels = encoder_channels[::-1]
        head_channels = encoder_channels[0]
        in_channels = [head_channels] + list(decoder_channels[:-1])
        skip_channels = list(encoder_channels[1:]) + [0]
        out_channels = decoder_channels
        self.blocks = nn.ModuleList([
            DecoderBlock(in_ch, skip_ch, out_ch, use_batchnorm=use_batchnorm)
            for in_ch, skip_ch, out_ch in zip(in_channels, skip_channels, out_channels)
        ])

    def forward(self, features):
        features = features[::-1]
        x = features[0]
        skips = features[1:]
        for i, block in enumerate(self.blocks):
            skip = skips[i] if i < len(skips) else None
            x = block(x, skip)
        return x

class SegmentationHead(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, upsampling=1):
        conv2d = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=kernel_size // 2)
        upsampling = nn.UpsamplingBilinear2d(scale_factor=upsampling) if upsampling > 1 else nn.Identity()
        super().__init__(conv2d, upsampling)

class UnetWithTimm(nn.Module):
    def __init__(self, encoder_name="efficientnet_b0", in_channels=3, classes=3, encoder_weights="imagenet"):
        super().__init__()
        self.encoder = timm.create_model(
            encoder_name,
            pretrained=(encoder_weights is not None),
            features_only=True,
            in_chans=in_channels,
        )
        encoder_channels = self.encoder.feature_info.channels()
        encoder_channels = [in_channels] + encoder_channels
        decoder_channels = (256, 128, 64, 32, 16)
        self.decoder = UnetDecoder(
            encoder_channels=encoder_channels,
            decoder_channels=decoder_channels,
            n_blocks=5,
            use_batchnorm=True,
        )
        self.segmentation_head = SegmentationHead(
            in_channels=decoder_channels[-1],
            out_channels=classes,
            kernel_size=3,
            upsampling=1,
        )

    def forward(self, x):
        features = self.encoder(x)
        features = [x] + features
        decoder_output = self.decoder(features)
        masks = self.segmentation_head(decoder_output)
        return masks

# ===== RGB+Mask Model =====
class RGBMaskModel(nn.Module):
    def __init__(self, backbone="efficientnet_b3", num_input_channels=6):
        super().__init__()
        self.backbone = timm.create_model(
            backbone,
            pretrained=False,
            in_chans=num_input_channels,
            num_classes=0,
            global_pool="avg",
        )
        self.feat_dim = self.backbone.num_features

        self.head = nn.Sequential(
            nn.Linear(self.feat_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, 3),
        )

    def forward(self, x):
        features = self.backbone(x)
        z = self.head(features)
        primitives = F.softplus(z)
        return primitives

# ===== Load Models =====
print("\nLoading U-Net segmenter...")
unet = UnetWithTimm(encoder_name="efficientnet_b0", in_channels=3, classes=3, encoder_weights=None)
unet_checkpoint = torch.load(WEIGHTS_DIR / "segmenter_v2_best.pth", map_location=DEVICE, weights_only=False)
unet.load_state_dict(unet_checkpoint["model_state_dict"])
unet = unet.to(DEVICE)
unet.eval()
print(f"U-Net loaded!")

print("\nLoading RGB+Mask model...")
model = RGBMaskModel(backbone="efficientnet_b3", num_input_channels=6)
checkpoint = torch.load(WEIGHTS_DIR / "rgb_mask_best.pth", map_location=DEVICE, weights_only=False)
model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(DEVICE)
model.eval()
print(f"RGB+Mask model loaded!")

# ===== Load Data =====
print("\nLoading training data...")
train_df = pd.read_csv(DATA_DIR / "train.csv")
print(f"Total rows: {len(train_df)}")

# Same split as training (15% val)
unique_images = train_df["image_path"].unique()
np.random.seed(42)
np.random.shuffle(unique_images)
split_idx = int(len(unique_images) * 0.85)
val_images = set(unique_images[split_idx:])

val_df = train_df[train_df["image_path"].isin(val_images)]
print(f"Validation rows: {len(val_df)}")

# Group by image
val_images_df = val_df.groupby("image_path").first().reset_index()
print(f"Validation images: {len(val_images_df)}")

# Create labels dict
labels_dict = {}
for _, row in val_df.iterrows():
    img_path = row["image_path"]
    target_type = row["sample_id"].split("__")[1]
    if img_path not in labels_dict:
        labels_dict[img_path] = {}
    labels_dict[img_path][target_type] = row["target"]

# ===== Normalization =====
MEAN = np.array([0.485, 0.456, 0.406])
STD = np.array([0.229, 0.224, 0.225])

@torch.no_grad()
def predict_image(image_path, unet_model, rgb_mask_model):
    img = cv2.imread(str(image_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

    img_norm = img.astype(np.float32) / 255.0
    img_norm_tensor = (img_norm - MEAN) / STD
    img_tensor = torch.from_numpy(img_norm_tensor).permute(2, 0, 1).unsqueeze(0).float().to(DEVICE)

    logits = unet_model(img_tensor)
    mask = torch.sigmoid(logits)[0].cpu().numpy().transpose(1, 2, 0)

    combined = np.concatenate([img_norm_tensor, mask], axis=2)
    combined_tensor = torch.from_numpy(combined).permute(2, 0, 1).unsqueeze(0).float().to(DEVICE)

    primitives = rgb_mask_model(combined_tensor)[0].cpu().numpy()
    green, dead, clover = primitives[0], primitives[1], primitives[2]

    return {
        "Dry_Green_g": float(green),
        "Dry_Dead_g": float(dead),
        "Dry_Clover_g": float(clover),
        "Dry_Total_g": float(green + dead + clover),
        "GDM_g": float(green + clover),
    }

# ===== Run Validation =====
print("\nRunning validation...")
all_preds = []
all_labels = []

for idx, row in tqdm(val_images_df.iterrows(), total=len(val_images_df)):
    image_path = DATA_DIR / row["image_path"]

    if not image_path.exists():
        continue

    preds = predict_image(image_path, unet, model)
    labels = labels_dict.get(row["image_path"], {})

    for target in ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g", "Dry_Total_g", "GDM_g"]:
        if target in labels:
            all_preds.append(preds[target])
            all_labels.append(labels[target])

all_preds = np.array(all_preds)
all_labels = np.array(all_labels)

# ===== Calculate Metrics =====
print("\n" + "=" * 60)
print("VALIDATION RESULTS")
print("=" * 60)

r2 = r2_score(all_labels, all_preds)
rmse = np.sqrt(mean_squared_error(all_labels, all_preds))

print(f"\nOverall R2: {r2:.4f}")
print(f"Overall RMSE: {rmse:.4f}")

# Per-target metrics
print("\nPer-target metrics:")
for target in ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g", "Dry_Total_g", "GDM_g"]:
    target_preds = []
    target_labels = []

    for idx, row in val_images_df.iterrows():
        image_path = DATA_DIR / row["image_path"]
        if not image_path.exists():
            continue
        labels = labels_dict.get(row["image_path"], {})
        if target in labels:
            preds = predict_image(image_path, unet, model)
            target_preds.append(preds[target])
            target_labels.append(labels[target])

    if len(target_preds) > 0:
        target_r2 = r2_score(target_labels, target_preds)
        target_rmse = np.sqrt(mean_squared_error(target_labels, target_preds))
        print(f"  {target}: R2={target_r2:.4f}, RMSE={target_rmse:.2f}")
