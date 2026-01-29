"""
Comprehensive Biomass Prediction Ensemble
==========================================
3-Model Ensemble: ConvNeXt-L + EfficientNetV2-L + Swin-V2-B

Key Features:
- Multi-Task Learning: Predicts Height, NDVI, Species from images
- Metadata Conditioning: Uses predicted metadata for biomass prediction
- Target-Specific Heads: Separate heads for Green, Dead, Clover
- TTA: 8x augmentation at inference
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
import json

# Settings
DATA_DIR = Path("/kaggle/input/csiro-biomass")
WEIGHTS_DIR = Path("/kaggle/input/comprehensive-biomass-weights")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGE_SIZE = 384

print(f"Device: {DEVICE}")

# ==================== PREPROCESSING ====================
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

def process_image(img_path, tta_idx=0):
    """Process image with optional TTA"""
    img = cv2.imread(str(img_path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

    # TTA augmentations
    if tta_idx == 1:
        img = np.fliplr(img).copy()
    elif tta_idx == 2:
        img = np.flipud(img).copy()
    elif tta_idx == 3:
        img = np.fliplr(np.flipud(img)).copy()
    elif tta_idx == 4:
        img = np.rot90(img, 1).copy()
    elif tta_idx == 5:
        img = np.rot90(img, 2).copy()
    elif tta_idx == 6:
        img = np.rot90(img, 3).copy()
    elif tta_idx == 7:
        img = np.fliplr(np.rot90(img, 1)).copy()

    img_6ch = compute_vegetation_indices(img)
    img_6ch = (img_6ch - MEAN) / STD
    img_6ch = np.transpose(img_6ch, (2, 0, 1)).astype(np.float32)
    return torch.tensor(img_6ch)

# ==================== MODEL COMPONENTS ====================
class FiLMLayer(nn.Module):
    def __init__(self, feature_dim, condition_dim):
        super().__init__()
        self.gamma = nn.Linear(condition_dim, feature_dim)
        self.beta = nn.Linear(condition_dim, feature_dim)

    def forward(self, x, condition):
        return x * (1 + self.gamma(condition)) + self.beta(condition)

# ==================== ConvNeXt-L Model ====================
class ComprehensiveConvNeXtModel(nn.Module):
    def __init__(self, num_species, num_states, in_channels=6):
        super().__init__()
        self.backbone = timm.create_model(
            "convnext_large.fb_in22k_ft_in1k_384",
            pretrained=False,
            num_classes=0,
            in_chans=3,
        )
        old_conv = self.backbone.stem[0]
        new_conv = nn.Conv2d(in_channels, old_conv.out_channels, old_conv.kernel_size, old_conv.stride, old_conv.padding)
        self.backbone.stem[0] = new_conv

        feature_dim = 1536
        self.height_head = nn.Sequential(nn.Linear(feature_dim, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 1))
        self.ndvi_head = nn.Sequential(nn.Linear(feature_dim, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 1))
        self.species_head = nn.Sequential(nn.Linear(feature_dim, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, num_species))

        self.species_embedding = nn.Embedding(num_species, 64)
        self.state_embedding = nn.Embedding(num_states, 32)
        self.film = FiLMLayer(feature_dim, 98)

        self.green_head = nn.Sequential(nn.Linear(feature_dim, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.3), nn.Linear(512, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, 1))
        self.dead_head = nn.Sequential(nn.Linear(feature_dim, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.3), nn.Linear(512, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, 1))
        self.clover_head = nn.Sequential(nn.Linear(feature_dim, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.3), nn.Linear(512, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, 1))

    def forward(self, x):
        features = self.backbone(x)
        pred_height = self.height_head(features)
        pred_ndvi = self.ndvi_head(features)
        pred_species_logits = self.species_head(features)

        species_probs = F.softmax(pred_species_logits, dim=1)
        species_embed = species_probs @ self.species_embedding.weight
        state_embed = self.state_embedding.weight.mean(dim=0, keepdim=True).expand(x.size(0), -1)

        condition = torch.cat([pred_height, pred_ndvi, species_embed, state_embed], dim=1)
        conditioned_features = self.film(features, condition)

        biomass = torch.cat([self.green_head(conditioned_features), self.dead_head(conditioned_features), self.clover_head(conditioned_features)], dim=1)
        return F.softplus(biomass)

# ==================== EfficientNetV2-L Model ====================
class ComprehensiveEfficientNetModel(nn.Module):
    def __init__(self, num_species, num_states, in_channels=6):
        super().__init__()
        self.backbone = timm.create_model("tf_efficientnetv2_l.in21k_ft_in1k", pretrained=False, num_classes=0, in_chans=3)
        old_conv = self.backbone.conv_stem
        new_conv = nn.Conv2d(in_channels, old_conv.out_channels, old_conv.kernel_size, old_conv.stride, old_conv.padding, bias=old_conv.bias is not None)
        self.backbone.conv_stem = new_conv

        feature_dim = 1280
        self.height_head = nn.Sequential(nn.Linear(feature_dim, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 1))
        self.ndvi_head = nn.Sequential(nn.Linear(feature_dim, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 1))
        self.species_head = nn.Sequential(nn.Linear(feature_dim, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, num_species))

        self.species_embedding = nn.Embedding(num_species, 64)
        self.state_embedding = nn.Embedding(num_states, 32)
        self.film = FiLMLayer(feature_dim, 98)

        self.green_head = nn.Sequential(nn.Linear(feature_dim, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.3), nn.Linear(512, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, 1))
        self.dead_head = nn.Sequential(nn.Linear(feature_dim, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.3), nn.Linear(512, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, 1))
        self.clover_head = nn.Sequential(nn.Linear(feature_dim, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.3), nn.Linear(512, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, 1))

    def forward(self, x):
        features = self.backbone(x)
        pred_height = self.height_head(features)
        pred_ndvi = self.ndvi_head(features)
        pred_species_logits = self.species_head(features)

        species_probs = F.softmax(pred_species_logits, dim=1)
        species_embed = species_probs @ self.species_embedding.weight
        state_embed = self.state_embedding.weight.mean(dim=0, keepdim=True).expand(x.size(0), -1)

        condition = torch.cat([pred_height, pred_ndvi, species_embed, state_embed], dim=1)
        conditioned_features = self.film(features, condition)

        biomass = torch.cat([self.green_head(conditioned_features), self.dead_head(conditioned_features), self.clover_head(conditioned_features)], dim=1)
        return F.softplus(biomass)

# ==================== Swin-V2-B Model ====================
class ComprehensiveSwinModel(nn.Module):
    def __init__(self, num_species, num_states, in_channels=6):
        super().__init__()
        self.backbone = timm.create_model("swinv2_base_window12to24_192to384.ms_in22k_ft_in1k", pretrained=False, num_classes=0, in_chans=3)
        old_proj = self.backbone.patch_embed.proj
        new_proj = nn.Conv2d(in_channels, old_proj.out_channels, old_proj.kernel_size, old_proj.stride, old_proj.padding)
        self.backbone.patch_embed.proj = new_proj

        feature_dim = 1024
        self.height_head = nn.Sequential(nn.Linear(feature_dim, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 1))
        self.ndvi_head = nn.Sequential(nn.Linear(feature_dim, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 1))
        self.species_head = nn.Sequential(nn.Linear(feature_dim, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, num_species))

        self.species_embedding = nn.Embedding(num_species, 64)
        self.state_embedding = nn.Embedding(num_states, 32)
        self.film = FiLMLayer(feature_dim, 98)

        self.green_head = nn.Sequential(nn.Linear(feature_dim, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.3), nn.Linear(512, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, 1))
        self.dead_head = nn.Sequential(nn.Linear(feature_dim, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.3), nn.Linear(512, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, 1))
        self.clover_head = nn.Sequential(nn.Linear(feature_dim, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.3), nn.Linear(512, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, 1))

    def forward(self, x):
        features = self.backbone(x)
        pred_height = self.height_head(features)
        pred_ndvi = self.ndvi_head(features)
        pred_species_logits = self.species_head(features)

        species_probs = F.softmax(pred_species_logits, dim=1)
        species_embed = species_probs @ self.species_embedding.weight
        state_embed = self.state_embedding.weight.mean(dim=0, keepdim=True).expand(x.size(0), -1)

        condition = torch.cat([pred_height, pred_ndvi, species_embed, state_embed], dim=1)
        conditioned_features = self.film(features, condition)

        biomass = torch.cat([self.green_head(conditioned_features), self.dead_head(conditioned_features), self.clover_head(conditioned_features)], dim=1)
        return F.softplus(biomass)

# ==================== LOAD MODELS ====================
print("Loading metadata info...")
with open(WEIGHTS_DIR / "metadata_info.json", "r") as f:
    metadata_info = json.load(f)

num_species = metadata_info["num_species"]
num_states = metadata_info["num_states"]
print(f"Species: {num_species}, States: {num_states}")

# Load ConvNeXt model
print("Loading ConvNeXt-L model...")
convnext_model = ComprehensiveConvNeXtModel(num_species, num_states).to(DEVICE)
convnext_ckpt = torch.load(WEIGHTS_DIR / "comprehensive_best.pth", map_location=DEVICE)
convnext_model.load_state_dict(convnext_ckpt["model_state_dict"])
convnext_model.eval()
print(f"  ConvNeXt loaded: biomass_loss={convnext_ckpt['biomass_loss']:.4f}")

# Load EfficientNet model
print("Loading EfficientNetV2-L model...")
effnet_model = ComprehensiveEfficientNetModel(num_species, num_states).to(DEVICE)
effnet_ckpt = torch.load(WEIGHTS_DIR / "comprehensive_effnet_best.pth", map_location=DEVICE)
effnet_model.load_state_dict(effnet_ckpt["model_state_dict"])
effnet_model.eval()
print(f"  EfficientNet loaded: biomass_loss={effnet_ckpt['biomass_loss']:.4f}")

# Load Swin model
print("Loading Swin-V2-B model...")
swin_model = ComprehensiveSwinModel(num_species, num_states).to(DEVICE)
swin_ckpt = torch.load(WEIGHTS_DIR / "comprehensive_swin_best.pth", map_location=DEVICE)
swin_model.load_state_dict(swin_ckpt["model_state_dict"])
swin_model.eval()
print(f"  Swin loaded: biomass_loss={swin_ckpt['biomass_loss']:.4f}")

models = [convnext_model, effnet_model, swin_model]
model_names = ["ConvNeXt-L", "EfficientNetV2-L", "Swin-V2-B"]

# ==================== INFERENCE ====================
test_df = pd.read_csv(DATA_DIR / "test.csv")
test_images = test_df["image_path"].unique()
print(f"\nProcessing {len(test_images)} test images with 3-model ensemble + TTA...")

NUM_TTA = 8  # 8 augmentations

predictions = []
with torch.no_grad():
    for img_path in tqdm(test_images, desc="Inference"):
        full_path = DATA_DIR / img_path

        # Collect predictions from all models and TTA
        all_preds = []

        for tta_idx in range(NUM_TTA):
            img_tensor = process_image(full_path, tta_idx).unsqueeze(0).to(DEVICE)

            for model in models:
                pred = model(img_tensor)
                all_preds.append(pred.cpu().numpy()[0])

        # Average all predictions (3 models x 8 TTA = 24 predictions)
        avg_pred = np.mean(all_preds, axis=0)

        predictions.append({
            "image_path": img_path,
            "Dry_Green_g": float(avg_pred[0]),
            "Dry_Dead_g": float(avg_pred[1]),
            "Dry_Clover_g": float(avg_pred[2]),
        })

pred_df = pd.DataFrame(predictions)

# ==================== CREATE SUBMISSION ====================
submission = []
for _, row in pred_df.iterrows():
    img_path = row["image_path"]
    img_id = Path(img_path).stem

    green = row["Dry_Green_g"]
    dead = row["Dry_Dead_g"]
    clover = row["Dry_Clover_g"]

    submission.append({"sample_id": f"{img_id}__Dry_Green_g", "target": green})
    submission.append({"sample_id": f"{img_id}__Dry_Dead_g", "target": dead})
    submission.append({"sample_id": f"{img_id}__Dry_Clover_g", "target": clover})
    submission.append({"sample_id": f"{img_id}__GDM_g", "target": green + clover})
    submission.append({"sample_id": f"{img_id}__Dry_Total_g", "target": green + dead + clover})

submission_df = pd.DataFrame(submission)
submission_df.to_csv("submission.csv", index=False)

print(f"\nCreated submission.csv with {len(submission_df)} rows")
print("\nPredictions summary:")
print(pred_df.describe())
print("\nSample submission:")
print(submission_df.head(10))
