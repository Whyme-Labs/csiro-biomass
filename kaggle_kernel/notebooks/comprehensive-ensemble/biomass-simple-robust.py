"""
Simple Robust Model for Biomass Prediction
==========================================
ConvNeXt-Base with strong regularization and Huber loss
5-Fold CV Mean: 28.07 (Huber loss)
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
WEIGHTS_DIR = Path("/kaggle/input/simple-robust-biomass-weights")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGE_SIZE = 384

print(f"Device: {DEVICE}")

# Simple 6-channel vegetation indices
def compute_veg_indices(img):
    img_float = img.astype(np.float32) / 255.0
    R, G, B = img_float[:,:,0], img_float[:,:,1], img_float[:,:,2]
    eps = 1e-6
    exg = np.clip((2*G - R - B + 1) / 2, 0, 1)
    vari = np.clip(((G - R) / (G + R - B + eps) + 1) / 2, 0, 1)
    gli = np.clip(((2*G - R - B) / (2*G + R + B + eps) + 1) / 2, 0, 1)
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

    img_6ch = compute_veg_indices(img)
    img_6ch = (img_6ch - MEAN) / STD
    img_6ch = np.transpose(img_6ch, (2, 0, 1)).astype(np.float32)
    return torch.tensor(img_6ch)

# Simple model with strong regularization
class SimpleRobustModel(nn.Module):
    def __init__(self, in_channels=6):
        super().__init__()
        self.backbone = timm.create_model("convnext_base.fb_in22k_ft_in1k_384", pretrained=False, num_classes=0, in_chans=3)

        # Modify first conv for 6 channels
        old_conv = self.backbone.stem[0]
        new_conv = nn.Conv2d(in_channels, old_conv.out_channels, old_conv.kernel_size, old_conv.stride, old_conv.padding)
        self.backbone.stem[0] = new_conv

        # Get feature dim
        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, IMAGE_SIZE, IMAGE_SIZE)
            feat_dim = self.backbone(dummy).shape[1]

        # Simple head with strong dropout
        self.head = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(feat_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 3)
        )

    def forward(self, x):
        feat = self.backbone(x)
        out = self.head(feat)
        return F.softplus(out)  # Ensure positive outputs

# Load model
print("Loading model...")
model = SimpleRobustModel().to(DEVICE)
ckpt = torch.load(WEIGHTS_DIR / "simple_robust_final.pth", map_location=DEVICE)
model.load_state_dict(ckpt["model_state_dict"])
model.eval()
print(f"Model loaded: train_loss={ckpt['train_loss']:.4f}, CV mean={ckpt['cv_mean']:.4f}")

# Inference
test_df = pd.read_csv(DATA_DIR / "test.csv")
test_images = test_df["image_path"].unique()
print(f"\nProcessing {len(test_images)} test images with TTA...")

NUM_TTA = 8

predictions = []
with torch.no_grad():
    for img_path in tqdm(test_images, desc="Inference"):
        full_path = DATA_DIR / img_path

        # Collect predictions from TTA
        tta_preds = []
        for tta_idx in range(NUM_TTA):
            img_tensor = process_image(full_path, tta_idx).unsqueeze(0).to(DEVICE)
            pred = model(img_tensor)
            tta_preds.append(pred.cpu().numpy()[0])

        # Average TTA predictions
        avg_pred = np.mean(tta_preds, axis=0)

        predictions.append({
            "image_path": img_path,
            "Dry_Green_g": float(avg_pred[0]),
            "Dry_Dead_g": float(avg_pred[1]),
            "Dry_Clover_g": float(avg_pred[2]),
        })

pred_df = pd.DataFrame(predictions)

# Create submission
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
print("Sample submission:")
print(submission_df.head(10))
print("\nPredictions summary:")
print(pred_df.describe())
