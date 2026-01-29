"""
Vegetation Attention Model for Biomass Prediction
OCR-style attention: Learn to focus on vegetation regions
Uses vegetation indices as attention prior + learned spatial attention
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import pandas as pd
import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm

# Settings
DATA_DIR = Path("/kaggle/input/csiro-biomass")
WEIGHTS_PATH = Path("/kaggle/input/vegetation-attention-weights/vegetation_attention_best.pth")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGE_SIZE = 384
BATCH_SIZE = 16

print(f"Device: {DEVICE}")

def compute_vegetation_indices(img):
    """Compute 6-channel vegetation indices"""
    img_float = img.astype(np.float32) / 255.0
    R, G, B = img_float[:, :, 0], img_float[:, :, 1], img_float[:, :, 2]
    eps = 1e-6

    exg = np.clip((2 * G - R - B + 1) / 2, 0, 1)
    vari = np.clip(((G - R) / (G + R - B + eps) + 1) / 2, 0, 1)
    gli = np.clip(((2 * G - R + B) / (2 * G + R + B + eps) + 1) / 2, 0, 1)

    return np.stack([R, G, B, exg, vari, gli], axis=-1)

def compute_vegetation_prior(img):
    """
    Compute vegetation attention prior from image
    High values = likely vegetation, low values = likely background
    """
    img_float = img.astype(np.float32) / 255.0
    R, G, B = img_float[:, :, 0], img_float[:, :, 1], img_float[:, :, 2]

    # ExG is a strong indicator of vegetation
    exg = 2 * G - R - B

    # Normalize to [0, 1] with sigmoid-like scaling
    veg_prior = 1 / (1 + np.exp(-5 * exg))

    return veg_prior.astype(np.float32)

MEAN = np.array([0.485, 0.456, 0.406, 0.5, 0.5, 0.5])
STD = np.array([0.229, 0.224, 0.225, 0.25, 0.25, 0.25])


class VegetationAttentionRegressor(nn.Module):
    """
    ConvNeXt backbone with vegetation-guided spatial attention
    """
    def __init__(self, num_outputs=3, in_channels=6):
        super().__init__()

        # ConvNeXt backbone with features_only
        self.backbone = timm.create_model(
            "convnext_base.fb_in22k_ft_in1k_384",
            pretrained=False,  # Will load weights
            num_classes=0,
            features_only=True,
            in_chans=3,
        )

        # Find and modify first conv for 6 channels
        first_conv = None
        for name, module in self.backbone.named_modules():
            if isinstance(module, nn.Conv2d) and module.in_channels == 3:
                first_conv = (name, module)
                break

        if first_conv:
            name, old_conv = first_conv
            new_conv = nn.Conv2d(
                in_channels=in_channels,
                out_channels=old_conv.out_channels,
                kernel_size=old_conv.kernel_size,
                stride=old_conv.stride,
                padding=old_conv.padding,
            )

            # Set the new conv
            parts = name.split('.')
            parent = self.backbone
            for part in parts[:-1]:
                parent = getattr(parent, part)
            setattr(parent, parts[-1], new_conv)

        # Feature dim from last stage (ConvNeXt-B = 1024)
        feature_dim = self.backbone.feature_info[-1]['num_chs']

        # Learned attention refinement
        self.attention_refine = nn.Sequential(
            nn.Conv2d(feature_dim + 1, 256, kernel_size=1),
            nn.BatchNorm2d(256),
            nn.GELU(),
            nn.Conv2d(256, 64, kernel_size=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 1, kernel_size=1),
            nn.Sigmoid(),
        )

        # Regression head
        self.head = nn.Sequential(
            nn.Linear(feature_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_outputs),
        )

    def forward(self, x, veg_prior):
        """
        x: [B, 6, 384, 384] - 6-channel image
        veg_prior: [B, 1, 12, 12] - vegetation attention prior
        """
        features = self.backbone(x)
        feat = features[-1]
        B, C, H, W = feat.shape

        # Resize veg_prior to match feature size if needed
        if veg_prior.shape[-1] != W:
            veg_prior = F.interpolate(veg_prior, size=(H, W), mode='bilinear', align_corners=False)

        # Concatenate features with vegetation prior
        feat_with_prior = torch.cat([feat, veg_prior], dim=1)

        # Learn refined attention map
        attention = self.attention_refine(feat_with_prior)

        # Attention-weighted global average pooling
        attention_norm = attention / (attention.sum(dim=(2, 3), keepdim=True) + 1e-6)
        weighted_feat = (feat * attention_norm).sum(dim=(2, 3))

        output = self.head(weighted_feat)
        return F.softplus(output)


def process_image(img_path):
    """Process a single image for inference"""
    img = cv2.imread(str(img_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

    # Compute vegetation prior
    veg_prior = compute_vegetation_prior(img)
    veg_prior_small = cv2.resize(veg_prior, (12, 12), interpolation=cv2.INTER_AREA)

    # 6-channel image
    img_6ch = compute_vegetation_indices(img)
    img_6ch = (img_6ch - MEAN) / STD
    img_6ch = np.transpose(img_6ch, (2, 0, 1)).astype(np.float32)

    return img_6ch, veg_prior_small


# Load model
print("Loading Vegetation Attention model...")
model = VegetationAttentionRegressor(num_outputs=3, in_channels=6).to(DEVICE)

checkpoint = torch.load(WEIGHTS_PATH, map_location=DEVICE)
model.load_state_dict(checkpoint["model_state_dict"])
print(f"Loaded weights with train_loss: {checkpoint['train_loss']:.4f}")
model.eval()

# Load test data
test_df = pd.read_csv(DATA_DIR / "test.csv")
test_images = test_df["image_path"].unique()
print(f"Processing {len(test_images)} test images...")

# Inference
predictions = []
with torch.no_grad():
    for img_path in tqdm(test_images, desc="Inference"):
        full_path = DATA_DIR / img_path
        img_6ch, veg_prior = process_image(full_path)

        img_tensor = torch.tensor(img_6ch).unsqueeze(0).to(DEVICE)
        prior_tensor = torch.tensor(veg_prior).unsqueeze(0).unsqueeze(0).to(DEVICE)

        preds = model(img_tensor, prior_tensor)
        pred_np = preds.cpu().numpy()[0]

        predictions.append({
            "image_path": img_path,
            "Dry_Green_g": pred_np[0],
            "Dry_Dead_g": pred_np[1],
            "Dry_Clover_g": pred_np[2],
        })

pred_df = pd.DataFrame(predictions)

# Create submission in correct format: sample_id = {image_id}__{target_name}
submission = []
for _, row in pred_df.iterrows():
    img_path = row["image_path"]
    # Extract image ID from path (e.g., "test/ID1001187975.jpg" -> "ID1001187975")
    img_id = Path(img_path).stem

    green = float(row["Dry_Green_g"])
    dead = float(row["Dry_Dead_g"])
    clover = float(row["Dry_Clover_g"])

    submission.append({"sample_id": f"{img_id}__Dry_Green_g", "target": green})
    submission.append({"sample_id": f"{img_id}__Dry_Dead_g", "target": dead})
    submission.append({"sample_id": f"{img_id}__Dry_Clover_g", "target": clover})
    submission.append({"sample_id": f"{img_id}__GDM_g", "target": green + clover})
    submission.append({"sample_id": f"{img_id}__Dry_Total_g", "target": green + dead + clover})

submission_df = pd.DataFrame(submission)
submission_df.to_csv("submission.csv", index=False)
print(f"Created submission.csv with {len(submission_df)} rows")
print("Sample submission rows:")
print(submission_df.head(10))
print("\nPredictions summary:")
print(pred_df.describe())
