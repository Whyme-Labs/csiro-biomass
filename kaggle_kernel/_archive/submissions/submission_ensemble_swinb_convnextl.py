"""
Ensemble: Swin-B 6ch + ConvNeXt-L 6ch
Averaging predictions from two best models:
- Swin-B 6ch: 0.56 leaderboard
- ConvNeXt-L 6ch: 0.57 leaderboard
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import pandas as pd
import numpy as np
import cv2
from pathlib import Path

# Paths
if Path("/kaggle/input").exists():
    DATA_DIR = Path("/kaggle/input/csiro-biomass")
    SWINB_MODEL_PATH = Path("/kaggle/input/ensemble-swinb-convnextl-biomass/vegindex_best.pth")
    CONVNEXTL_MODEL_PATH = Path("/kaggle/input/ensemble-swinb-convnextl-biomass/convnextl_6ch_best.pth")
else:
    DATA_DIR = Path("data")
    SWINB_MODEL_PATH = Path("kaggle_kernel/vegindex_best.pth")
    CONVNEXTL_MODEL_PATH = Path("convnextl_6ch_dataset/convnextl_6ch_best.pth")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")
IMAGE_SIZE = 384
NUM_CHANNELS = 6

MEAN = np.array([0.485, 0.456, 0.406, 0.5, 0.5, 0.5])
STD = np.array([0.229, 0.224, 0.225, 0.25, 0.25, 0.25])


def compute_vegetation_indices(img):
    img_float = img.astype(np.float32) / 255.0
    R = img_float[:, :, 0]
    G = img_float[:, :, 1]
    B = img_float[:, :, 2]
    eps = 1e-6

    exg = 2 * G - R - B
    exg = (exg + 1) / 2
    exg = np.clip(exg, 0, 1)

    vari = (G - R) / (G + R - B + eps)
    vari = (vari + 1) / 2
    vari = np.clip(vari, 0, 1)

    gli = (2 * G - R - B) / (2 * G + R + B + eps)
    gli = (gli + 1) / 2
    gli = np.clip(gli, 0, 1)

    result = np.stack([R, G, B, exg, vari, gli], axis=-1)
    return result


# Swin-B 6ch Model
class VegIndexRegressor(nn.Module):
    def __init__(self, num_outputs=3, in_channels=6):
        super().__init__()

        self.backbone = timm.create_model(
            "swin_base_patch4_window12_384",
            pretrained=False,
            num_classes=0,
            in_chans=3
        )

        old_proj = self.backbone.patch_embed.proj
        new_proj = nn.Conv2d(
            in_channels=in_channels,
            out_channels=old_proj.out_channels,
            kernel_size=old_proj.kernel_size,
            stride=old_proj.stride,
            padding=old_proj.padding,
        )
        self.backbone.patch_embed.proj = new_proj

        feat_dim = self.backbone.num_features

        self.head = nn.Sequential(
            nn.Linear(feat_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_outputs),
        )

    def forward(self, x):
        features = self.backbone(x)
        output = self.head(features)
        return F.softplus(output)


# ConvNeXt-L 6ch Model
class ConvNeXtL6ChRegressor(nn.Module):
    def __init__(self, num_outputs=3, in_channels=6):
        super().__init__()

        self.backbone = timm.create_model(
            "convnext_large_384_in22ft1k",
            pretrained=False,
            num_classes=0,
            in_chans=3
        )

        old_conv = self.backbone.stem[0]
        new_conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=old_conv.out_channels,
            kernel_size=old_conv.kernel_size,
            stride=old_conv.stride,
            padding=old_conv.padding,
        )
        self.backbone.stem[0] = new_conv

        feat_dim = self.backbone.num_features

        self.head = nn.Sequential(
            nn.Linear(feat_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_outputs),
        )

    def forward(self, x):
        features = self.backbone(x)
        output = self.head(features)
        return F.softplus(output)


def preprocess(img):
    img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
    img_6ch = compute_vegetation_indices(img)
    img_6ch = (img_6ch - MEAN) / STD
    img_6ch = np.transpose(img_6ch, (2, 0, 1)).astype(np.float32)
    return torch.tensor(img_6ch)


def get_tta_images(img):
    images = [img]
    images.append(np.fliplr(img).copy())
    images.append(np.flipud(img).copy())
    images.append(np.fliplr(np.flipud(img)).copy())
    images.append(np.rot90(img, 1).copy())
    images.append(np.rot90(img, 2).copy())
    images.append(np.rot90(img, 3).copy())
    images.append(np.rot90(np.fliplr(img), 1).copy())
    return images


# Load models
print("Loading Swin-B 6ch model...")
swinb_model = VegIndexRegressor(in_channels=NUM_CHANNELS)
swinb_checkpoint = torch.load(SWINB_MODEL_PATH, map_location=DEVICE)
swinb_model.load_state_dict(swinb_checkpoint["model_state_dict"])
swinb_model = swinb_model.to(DEVICE)
swinb_model.eval()
print(f"Swin-B: epoch {swinb_checkpoint.get('epoch', 'N/A')}, loss {swinb_checkpoint.get('loss', 'N/A'):.4f}")

print("Loading ConvNeXt-L 6ch model...")
convnextl_model = ConvNeXtL6ChRegressor(in_channels=NUM_CHANNELS)
convnextl_checkpoint = torch.load(CONVNEXTL_MODEL_PATH, map_location=DEVICE)
convnextl_model.load_state_dict(convnextl_checkpoint["model_state_dict"])
convnextl_model = convnextl_model.to(DEVICE)
convnextl_model.eval()
print(f"ConvNeXt-L: epoch {convnextl_checkpoint.get('epoch', 'N/A')}, loss {convnextl_checkpoint.get('loss', 'N/A'):.4f}")

# Load test data
test_df = pd.read_csv(DATA_DIR / "test.csv")
print(f"Test samples: {len(test_df)}")

unique_images = test_df["image_path"].unique()
print(f"Unique test images: {len(unique_images)}")

# Inference with TTA - averaging both models
image_to_pred = {}
with torch.no_grad():
    for img_path in unique_images:
        full_path = DATA_DIR / img_path
        img = cv2.imread(str(full_path))
        if img is None:
            print(f"Warning: Could not load {full_path}")
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        tta_images = get_tta_images(img)
        all_preds = []

        for tta_img in tta_images:
            tensor = preprocess(tta_img).unsqueeze(0).to(DEVICE)

            # Get predictions from both models
            swinb_pred = swinb_model(tensor).cpu().numpy()[0]
            convnextl_pred = convnextl_model(tensor).cpu().numpy()[0]

            # Average the two model predictions
            avg_pred = (swinb_pred + convnextl_pred) / 2
            all_preds.append(avg_pred)

        # Average across TTA
        final_pred = np.mean(all_preds, axis=0)
        green, dead, clover = final_pred[0], final_pred[1], final_pred[2]
        gdm = green + clover
        total = green + dead + clover

        image_to_pred[img_path] = {
            "Dry_Green_g": green,
            "Dry_Dead_g": dead,
            "Dry_Clover_g": clover,
            "GDM_g": gdm,
            "Dry_Total_g": total,
        }

# Build submission
submission_rows = []
for _, row in test_df.iterrows():
    sample_id = row["sample_id"]
    target_name = row["target_name"]
    pred = image_to_pred[row["image_path"]][target_name]
    submission_rows.append({
        "sample_id": sample_id,
        "target": pred,
    })

submission = pd.DataFrame(submission_rows)
submission.to_csv("submission.csv", index=False)
print(f"Submission saved: {len(submission)} rows")
print(submission.head())
