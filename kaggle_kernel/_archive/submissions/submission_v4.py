"""
CSIRO Biomass Prediction - V4 5-Fold Ensemble (Stratified K-Fold)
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
MODEL_WEIGHTS = KAGGLE_INPUT / "csiro-biomass-v4-weights"

# Configuration
CONFIG = {
    "backbone": "efficientnet_b3",
    "image_size": 384,
    "batch_size": 16,
    "n_folds": 5,
    "use_tta": True,
    "tta_transforms": ["none", "hflip", "vflip", "hflip_vflip"],
}

TARGET_NAMES = ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g", "GDM_g", "Dry_Total_g"]

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")


# ==============================================================================
# Model Definition (same architecture as training)
# ==============================================================================

class BiomassModel(nn.Module):
    def __init__(self, backbone_name: str = "efficientnet_b3", dropout: float = 0.3):
        super().__init__()
        self.backbone = timm.create_model(
            backbone_name, pretrained=False,
            num_classes=0, global_pool="avg"
        )
        feat_dim = self.backbone.num_features

        self.head = nn.Sequential(
            nn.Linear(feat_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, 3),
        )

    def forward(self, x):
        features = self.backbone(x)
        z = self.head(features)
        primitives = F.softplus(z)
        green, dead, clover = primitives[:, 0], primitives[:, 1], primitives[:, 2]
        gdm = green + clover
        total = green + dead + clover
        return {
            "primitives": primitives,
            "all": torch.stack([green, dead, clover, gdm, total], dim=1),
        }


def load_fold_model(fold: int) -> BiomassModel:
    """Load a single fold model."""
    model = BiomassModel(CONFIG["backbone"])
    weights_path = MODEL_WEIGHTS / f"v4_fold{fold}_best.pth"

    if not weights_path.exists():
        raise FileNotFoundError(f"Weights not found: {weights_path}")

    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=False)
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    return model


# ==============================================================================
# Dataset
# ==============================================================================

class TestDataset(Dataset):
    def __init__(self, df: pd.DataFrame, data_dir: Path, image_size: int = 384):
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
def inference_single_model(
    model: nn.Module,
    dataloader: DataLoader,
    device: str = "cuda",
    use_tta: bool = True,
    tta_transforms: List[str] = ["none", "hflip", "vflip", "hflip_vflip"],
) -> np.ndarray:
    model.eval()
    all_preds = []

    for batch in dataloader:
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


def ensemble_inference(
    dataloader: DataLoader,
    device: str = "cuda",
    use_tta: bool = True,
) -> np.ndarray:
    """Run inference with 5-fold ensemble."""
    all_fold_preds = []

    for fold in range(CONFIG["n_folds"]):
        print(f"\nLoading fold {fold} model...")
        model = load_fold_model(fold)
        model = model.to(device)

        print(f"Running inference for fold {fold}...")
        fold_preds = inference_single_model(
            model=model,
            dataloader=dataloader,
            device=device,
            use_tta=use_tta,
            tta_transforms=CONFIG["tta_transforms"],
        )
        all_fold_preds.append(fold_preds)

        # Free memory
        del model
        torch.cuda.empty_cache()

    # Average predictions across folds
    ensemble_preds = np.mean(all_fold_preds, axis=0)
    print(f"\nEnsemble predictions shape: {ensemble_preds.shape}")

    return ensemble_preds


# ==============================================================================
# Main
# ==============================================================================

def main():
    print("=" * 60)
    print("CSIRO Biomass - V4 5-Fold Stratified Ensemble")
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

    # Run ensemble inference
    print("\nRunning 5-fold ensemble inference...")
    final_preds = ensemble_inference(
        dataloader=test_loader,
        device=device,
        use_tta=CONFIG["use_tta"],
    )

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

    print("\n" + "=" * 60)
    print("DONE - 5-Fold Ensemble Submission Created!")
    print("=" * 60)


if __name__ == "__main__":
    main()
