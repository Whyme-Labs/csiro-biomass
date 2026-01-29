"""
Biomass Prediction - ConvNeXt-Base 1000px Inference
"""
import gc
import torch
import torch.nn as nn
import timm
import cv2
import pandas as pd
import numpy as np
from pathlib import Path
from tqdm import tqdm

CONFIG = {"image_size": 1000, "n_folds": 5}
DATA_DIR = Path("/kaggle/input/csiro-biomass")
WEIGHTS_DIR = Path("/kaggle/input/convnext-1000px-trained")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE}")


class BiomassModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model("convnext_base.fb_in22k_ft_in1k", pretrained=False, num_classes=0)
        self.head = nn.Sequential(
            nn.Dropout(0.3), nn.Linear(self.backbone.num_features, 256),
            nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 3)
        )

    def forward(self, x):
        return self.head(self.backbone(x))


def load_image(img_path, size=1000):
    img = cv2.imread(str(img_path))
    if img is None:
        return torch.zeros(3, size, size)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (size, size))
    img = img.astype(np.float32) / 255.0
    img = (img - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    return torch.tensor(img.transpose(2, 0, 1).astype(np.float32))


# Load data
test_df = pd.read_csv(DATA_DIR / "test.csv")
test_images = test_df["image_path"].unique().tolist()
print(f"Test images: {len(test_images)}")

# Run inference - one fold at a time
all_fold_preds = []
for fold in range(CONFIG["n_folds"]):
    print(f"Fold {fold}...")
    model = BiomassModel()
    state_dict = torch.load(WEIGHTS_DIR / f"convnext_1000px_fold{fold}.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model = model.to(DEVICE).eval()

    fold_preds = []
    with torch.no_grad():
        for img_path in tqdm(test_images):
            img = load_image(DATA_DIR / img_path).unsqueeze(0).to(DEVICE)
            pred = model(img).cpu().numpy()[0]
            fold_preds.append(pred)

    all_fold_preds.append(np.array(fold_preds))
    del model
    gc.collect()
    torch.cuda.empty_cache()

# Average and derive targets
predictions = np.mean(all_fold_preds, axis=0)
pred_total = np.clip(predictions[:, 0], 0, None)
pred_gdm = np.clip(predictions[:, 1], 0, None)
pred_green = np.clip(predictions[:, 2], 0, None)
pred_clover = np.clip(pred_gdm - pred_green, 0, None)
pred_dead = np.clip(pred_total - pred_gdm, 0, None)

# Build image_predictions dict (same pattern as working submissions)
image_predictions = {}
for i, img_path in enumerate(test_images):
    image_predictions[img_path] = {
        "Dry_Total_g": float(pred_total[i]),
        "GDM_g": float(pred_gdm[i]),
        "Dry_Green_g": float(pred_green[i]),
        "Dry_Clover_g": float(pred_clover[i]),
        "Dry_Dead_g": float(pred_dead[i]),
    }

# Create submission by matching test.csv sample_ids exactly (same as working submissions)
submission = []
for _, row in test_df.iterrows():
    sample_id = row["sample_id"]
    img_path = row["image_path"]
    target_name = row["target_name"]
    pred_value = image_predictions[img_path][target_name]
    submission.append({"sample_id": sample_id, "target": pred_value})

submission_df = pd.DataFrame(submission)
submission_df.to_csv("submission.csv", index=False)

print(f"Submission: {len(submission_df)} rows")
print(submission_df.head(10))
