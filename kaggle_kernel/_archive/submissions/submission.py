"""
CSIRO Biomass Prediction - DINOv2 Ensemble Submission
"""

import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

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
MODEL_WEIGHTS = KAGGLE_INPUT / "biomass-dinov2-weights"

# Configuration
CONFIG = {
    "backbone": "dinov2_vitb14",
    "image_size": 518,
    "batch_size": 8,
    "n_folds": 4,
    "use_tta": True,
    "tta_transforms": ["none", "hflip", "vflip", "hflip_vflip"],
}

TARGET_NAMES = ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g", "GDM_g", "Dry_Total_g"]

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")


# ==============================================================================
# Model Definition
# ==============================================================================

class MultiScaleFeatureExtractor(nn.Module):
    def __init__(self, backbone: nn.Module, extract_layers: List[int] = [2, 5, 8, 11]):
        super().__init__()
        self.backbone = backbone
        self.extract_layers = extract_layers
        self.feat_dim = backbone.embed_dim

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        x = self.backbone.patch_embed(x)
        cls_token = self.backbone.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls_token, x], dim=1)
        x = x + self.backbone.pos_embed

        features = []
        for i, block in enumerate(self.backbone.blocks):
            x = block(x)
            if i in self.extract_layers:
                features.append(x[:, 1:, :])
        return features


class WeightedFeatureFusion(nn.Module):
    def __init__(self, num_scales: int, feat_dim: int):
        super().__init__()
        self.scale_weights = nn.Parameter(torch.ones(num_scales))
        self.feat_dim = feat_dim

    def forward(self, features: List[torch.Tensor]) -> torch.Tensor:
        pooled = [f.mean(dim=1) for f in features]
        weights = F.softmax(self.scale_weights, dim=0)
        return sum(w * p for w, p in zip(weights, pooled))


class ConstrainedRegressionHead(nn.Module):
    def __init__(self, in_features: int, hidden_dims: List[int] = [256, 64], dropout: float = 0.1):
        super().__init__()
        layers = []
        prev_dim = in_features
        for dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, dim),
                nn.LayerNorm(dim),
                nn.GELU(),
                nn.Dropout(dropout),
            ])
            prev_dim = dim
        layers.append(nn.Linear(prev_dim, 3))
        self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        z = self.mlp(x)
        primitives = F.softplus(z)
        green, dead, clover = primitives[:, 0], primitives[:, 1], primitives[:, 2]
        gdm = green + clover
        total = green + dead + clover
        all_targets = torch.stack([green, dead, clover, gdm, total], dim=1)
        return {"primitives": primitives, "all": all_targets}


class BiomassModel(nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        extract_layers: List[int] = [2, 5, 8, 11],
        head_hidden_dims: List[int] = [256, 64],
        dropout: float = 0.1,
    ):
        super().__init__()
        self.feature_extractor = MultiScaleFeatureExtractor(backbone, extract_layers)
        feat_dim = self.feature_extractor.feat_dim
        self.fusion = WeightedFeatureFusion(len(extract_layers), feat_dim)
        self.head = ConstrainedRegressionHead(feat_dim, head_hidden_dims, dropout)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        features = self.feature_extractor(x)
        fused = self.fusion(features)
        return self.head(fused)


def create_model(weights_path: str) -> BiomassModel:
    backbone = timm.create_model("vit_base_patch14_dinov2", pretrained=False, num_classes=0)
    model = BiomassModel(backbone=backbone)
    state_dict = torch.load(weights_path, map_location="cpu", weights_only=False)
    if "model_state_dict" in state_dict:
        state_dict = state_dict["model_state_dict"]
    model.load_state_dict(state_dict)
    return model


# ==============================================================================
# Dataset
# ==============================================================================

class TestDataset(Dataset):
    def __init__(self, df: pd.DataFrame, data_dir: Path, image_size: int = 518):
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
        # image_path already includes "test/" prefix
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
    print("CSIRO Biomass Prediction - DINOv2 Ensemble")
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
        data_dir=COMPETITION_DATA,  # image_path already includes "test/" prefix
        image_size=CONFIG["image_size"],
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    # Run inference for each fold
    all_fold_preds = []

    for fold in range(CONFIG["n_folds"]):
        print(f"\n{'='*50}")
        print(f"Loading fold {fold}...")

        weights_path = MODEL_WEIGHTS / f"{CONFIG['backbone']}_fold{fold}_best.pth"

        if not weights_path.exists():
            print(f"Warning: {weights_path} not found, skipping")
            continue

        model = create_model(str(weights_path))
        model = model.to(device)

        fold_preds = inference_single_model(
            model=model,
            dataloader=test_loader,
            device=device,
            use_tta=CONFIG["use_tta"],
            tta_transforms=CONFIG["tta_transforms"],
        )

        all_fold_preds.append(fold_preds)
        print(f"Fold {fold}: predictions shape {fold_preds.shape}")

        del model
        torch.cuda.empty_cache()

    print(f"\nTotal folds loaded: {len(all_fold_preds)}")

    # Ensemble predictions
    print("\nEnsembling predictions...")
    final_preds = np.mean(all_fold_preds, axis=0)
    print(f"Final predictions shape: {final_preds.shape}")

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
