"""
CSIRO Biomass Prediction - EfficientNet-B3 Submission
"""

import os
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import cv2
import timm

print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

# Paths
KAGGLE_INPUT = Path("/kaggle/input")
COMPETITION_DATA = KAGGLE_INPUT / "csiro-biomass"
MODEL_WEIGHTS = KAGGLE_INPUT / "kaggle-weights-v2"

# Configuration
CONFIG = {
    "backbone": "efficientnet_b3",
    "image_size": 384,
    "batch_size": 16,
    "use_tta": True,
    "tta_transforms": ["none", "hflip", "vflip", "hflip_vflip"],
}

TARGET_NAMES = ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g", "GDM_g", "Dry_Total_g"]

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")


# ==============================================================================
# Model Definition
# ==============================================================================

class EfficientNetB3BiomassModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model("efficientnet_b3", pretrained=False, num_classes=0, global_pool="avg")
        self.feat_dim = self.backbone.num_features
        layers = [
            nn.Linear(self.feat_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, 3),
        ]
        self.head = nn.Sequential(*layers)

    def forward(self, x):
        features = self.backbone(x)
        z = self.head(features)
        primitives = F.softplus(z)
        green, dead, clover = primitives[:, 0], primitives[:, 1], primitives[:, 2]
        gdm = green + clover
        total = green + dead + clover
        all_targets = torch.stack([green, dead, clover, gdm, total], dim=1)
        return {"primitives": primitives, "all": all_targets}


def create_model(weights_path: str) -> EfficientNetB3BiomassModel:
    model = EfficientNetB3BiomassModel()
    state_dict = torch.load(weights_path, map_location="cpu", weights_only=False)
    if "model_state_dict" in state_dict:
        state_dict = state_dict["model_state_dict"]
    model.load_state_dict(state_dict)
    return model


# ==============================================================================
# Dataset
# ==============================================================================

class TestDataset(Dataset):
    def __init__(self, df: pd.DataFrame, data_dir: Path, image_size: int = 384):
        # Get unique images (each image has 5 rows in test.csv, one per target)
        self.df = df.drop_duplicates(subset=["image_path"]).reset_index(drop=True)
        self.data_dir = data_dir
        self.image_size = image_size
        self.mean = np.array([0.485, 0.456, 0.406])
        self.std = np.array([0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict:
        row = self.df.iloc[idx]
        img_path = self.data_dir / row["image_path"]

        image = cv2.imread(str(img_path))
        if image is None:
            raise ValueError(f"Failed to load image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (self.image_size, self.image_size))

        image = image.astype(np.float32) / 255.0
        image = (image - self.mean) / self.std
        image = torch.from_numpy(image).permute(2, 0, 1).float()

        return {"image": image, "idx": idx, "image_path": row["image_path"]}


# ==============================================================================
# Inference
# ==============================================================================

def apply_tta(image: torch.Tensor, transform: str) -> torch.Tensor:
    if transform == "none":
        return image
    elif transform == "hflip":
        return torch.flip(image, dims=[-1])
    elif transform == "vflip":
        return torch.flip(image, dims=[-2])
    elif transform == "hflip_vflip":
        return torch.flip(image, dims=[-1, -2])
    return image


@torch.no_grad()
def inference(
    model: nn.Module,
    dataloader: DataLoader,
    device: str = "cuda",
    use_tta: bool = True,
    tta_transforms: List[str] = ["none", "hflip", "vflip", "hflip_vflip"],
) -> np.ndarray:
    model.eval()
    all_preds = []

    for batch in tqdm(dataloader, desc="Inference"):
        images = batch["image"].to(device)

        if use_tta:
            batch_preds = []
            for transform in tta_transforms:
                aug_images = apply_tta(images, transform)
                output = model(aug_images)
                batch_preds.append(output["all"].cpu().numpy())
            pred = np.mean(batch_preds, axis=0)
        else:
            output = model(images)
            pred = output["all"].cpu().numpy()

        all_preds.append(pred)

    return np.concatenate(all_preds, axis=0)


# ==============================================================================
# Main
# ==============================================================================

def main():
    print("=" * 60)
    print("CSIRO Biomass Prediction - EfficientNet-B3")
    print("=" * 60)

    # Load test data
    test_df = pd.read_csv(COMPETITION_DATA / "test.csv")
    print(f"Test rows: {len(test_df)}")

    # Get unique images
    unique_images = test_df.drop_duplicates(subset=["image_path"]).reset_index(drop=True)
    print(f"Unique test images: {len(unique_images)}")

    # Create dataset and dataloader
    test_dataset = TestDataset(
        df=test_df,
        data_dir=COMPETITION_DATA,
        image_size=CONFIG["image_size"],
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    # Load model
    print("\nLoading EfficientNet-B3 model...")
    weights_path = MODEL_WEIGHTS / "efficientnet_b3_fulldata_best.pth"

    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found: {weights_path}")

    model = create_model(str(weights_path))
    model = model.to(device)
    print("Model loaded successfully!")

    # Run inference
    print("\nRunning inference...")
    final_preds = inference(
        model=model,
        dataloader=test_loader,
        device=device,
        use_tta=CONFIG["use_tta"],
        tta_transforms=CONFIG["tta_transforms"],
    )
    print(f"Predictions shape: {final_preds.shape}")

    # Prediction statistics
    print("\nPrediction statistics:")
    for i, name in enumerate(TARGET_NAMES):
        print(f"  {name}: mean={final_preds[:, i].mean():.2f}, std={final_preds[:, i].std():.2f}")

    # Create submission
    print("\nCreating submission...")

    # Create mapping from image_path to predictions
    unique_images = test_dataset.df.reset_index(drop=True)
    image_to_pred = {}
    for idx, row in unique_images.iterrows():
        image_to_pred[row["image_path"]] = final_preds[idx]

    # Build submission matching test.csv format
    submission_rows = []
    for _, row in test_df.iterrows():
        sample_id = row["sample_id"]
        target_name = row["target_name"]
        pred = image_to_pred[row["image_path"]]

        # Get the right prediction index for this target
        target_idx = TARGET_NAMES.index(target_name)

        submission_rows.append({
            "sample_id": sample_id,
            "target": pred[target_idx],
        })

    submission = pd.DataFrame(submission_rows)

    # Save
    submission.to_csv("submission.csv", index=False)
    print(f"Saved submission.csv with {len(submission)} rows")

    print("\nDone!")


if __name__ == "__main__":
    main()
