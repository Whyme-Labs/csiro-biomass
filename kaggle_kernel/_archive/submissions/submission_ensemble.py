"""
CSIRO Biomass Prediction - Multi-Model Ensemble Submission

Ensembles predictions from:
1. EfficientNet-B0 (trained on full data)
2. ResNet50 (trained on full data)
3. DINOv2-B (trained on full data with more regularization)
4. Original DINOv2-B 4-fold ensemble

This should give better generalization than any single model.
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
MODEL_WEIGHTS_V1 = KAGGLE_INPUT / "biomass-dinov2-weights"  # Original 4-fold DINOv2
MODEL_WEIGHTS_V2 = KAGGLE_INPUT / "biomass-weights-v2"       # New full-data models

TARGET_NAMES = ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g", "GDM_g", "Dry_Total_g"]

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")


# ==============================================================================
# Model Definitions
# ==============================================================================

class EfficientNetBiomassModel(nn.Module):
    """EfficientNet-based model."""

    def __init__(
        self,
        backbone_name: str = "efficientnet_b0",
        hidden_dims: List[int] = [256, 64],
        dropout: float = 0.4,
    ):
        super().__init__()
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=False,
            num_classes=0,
            global_pool="avg",
        )
        self.feat_dim = self.backbone.num_features

        layers = []
        prev_dim = self.feat_dim
        for dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, dim),
                nn.BatchNorm1d(dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            ])
            prev_dim = dim
        layers.append(nn.Linear(prev_dim, 3))
        self.head = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        features = self.backbone(x)
        z = self.head(features)
        primitives = F.softplus(z)
        green, dead, clover = primitives[:, 0], primitives[:, 1], primitives[:, 2]
        gdm = green + clover
        total = green + dead + clover
        all_targets = torch.stack([green, dead, clover, gdm, total], dim=1)
        return {"primitives": primitives, "all": all_targets}


class ResNetBiomassModel(nn.Module):
    """ResNet-based model."""

    def __init__(
        self,
        backbone_name: str = "resnet50",
        hidden_dims: List[int] = [256, 64],
        dropout: float = 0.4,
    ):
        super().__init__()
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=False,
            num_classes=0,
            global_pool="avg",
        )
        self.feat_dim = self.backbone.num_features

        layers = []
        prev_dim = self.feat_dim
        for dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, dim),
                nn.BatchNorm1d(dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            ])
            prev_dim = dim
        layers.append(nn.Linear(prev_dim, 3))
        self.head = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        features = self.backbone(x)
        z = self.head(features)
        primitives = F.softplus(z)
        green, dead, clover = primitives[:, 0], primitives[:, 1], primitives[:, 2]
        gdm = green + clover
        total = green + dead + clover
        all_targets = torch.stack([green, dead, clover, gdm, total], dim=1)
        return {"primitives": primitives, "all": all_targets}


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


def load_efficientnet(weights_path: str) -> EfficientNetBiomassModel:
    model = EfficientNetBiomassModel(
        backbone_name="efficientnet_b0",
        hidden_dims=[256, 64],
        dropout=0.4,
    )
    state_dict = torch.load(weights_path, map_location="cpu", weights_only=False)
    if "model_state_dict" in state_dict:
        state_dict = state_dict["model_state_dict"]
    model.load_state_dict(state_dict)
    return model


def load_resnet(weights_path: str) -> ResNetBiomassModel:
    model = ResNetBiomassModel(
        backbone_name="resnet50",
        hidden_dims=[256, 64],
        dropout=0.4,
    )
    state_dict = torch.load(weights_path, map_location="cpu", weights_only=False)
    if "model_state_dict" in state_dict:
        state_dict = state_dict["model_state_dict"]
    model.load_state_dict(state_dict)
    return model


def load_dinov2(weights_path: str, hidden_dims: List[int] = [256, 64]) -> BiomassModel:
    backbone = timm.create_model("vit_base_patch14_dinov2", pretrained=False, num_classes=0)
    model = BiomassModel(backbone=backbone, head_hidden_dims=hidden_dims)
    state_dict = torch.load(weights_path, map_location="cpu", weights_only=False)
    if "model_state_dict" in state_dict:
        state_dict = state_dict["model_state_dict"]
    model.load_state_dict(state_dict)
    return model


# ==============================================================================
# Main
# ==============================================================================

def main():
    print("=" * 60)
    print("CSIRO Biomass Prediction - Multi-Model Ensemble")
    print("=" * 60)

    # Load test data
    test_df = pd.read_csv(COMPETITION_DATA / "test.csv")
    print(f"Test rows: {len(test_df)}")

    unique_images = test_df.drop_duplicates(subset=["image_path"]).reset_index(drop=True)
    print(f"Unique test images: {len(unique_images)}")

    # Store all predictions
    all_predictions = []
    prediction_weights = []

    # ===========================================================================
    # 1. EfficientNet (384x384)
    # ===========================================================================
    efficientnet_path = MODEL_WEIGHTS_V2 / "efficientnet_fulldata_best.pth"
    if efficientnet_path.exists():
        print("\n" + "=" * 50)
        print("Loading EfficientNet-B0...")

        test_dataset_384 = TestDataset(
            df=test_df,
            data_dir=COMPETITION_DATA,
            image_size=384,
        )
        test_loader_384 = DataLoader(
            test_dataset_384,
            batch_size=16,
            shuffle=False,
            num_workers=4,
            pin_memory=True,
        )

        model = load_efficientnet(str(efficientnet_path))
        model = model.to(device)

        preds = inference_single_model(model, test_loader_384, device=device)
        all_predictions.append(preds)
        prediction_weights.append(1.0)
        print(f"EfficientNet: predictions shape {preds.shape}")

        del model
        torch.cuda.empty_cache()
    else:
        print(f"EfficientNet weights not found: {efficientnet_path}")

    # ===========================================================================
    # 2. ResNet50 (384x384)
    # ===========================================================================
    resnet_path = MODEL_WEIGHTS_V2 / "resnet_fulldata_best.pth"
    if resnet_path.exists():
        print("\n" + "=" * 50)
        print("Loading ResNet50...")

        if 'test_loader_384' not in dir():
            test_dataset_384 = TestDataset(
                df=test_df,
                data_dir=COMPETITION_DATA,
                image_size=384,
            )
            test_loader_384 = DataLoader(
                test_dataset_384,
                batch_size=16,
                shuffle=False,
                num_workers=4,
                pin_memory=True,
            )

        model = load_resnet(str(resnet_path))
        model = model.to(device)

        preds = inference_single_model(model, test_loader_384, device=device)
        all_predictions.append(preds)
        prediction_weights.append(1.0)
        print(f"ResNet50: predictions shape {preds.shape}")

        del model
        torch.cuda.empty_cache()
    else:
        print(f"ResNet weights not found: {resnet_path}")

    # ===========================================================================
    # 3. DINOv2 full-data (518x518)
    # ===========================================================================
    dinov2_fulldata_path = MODEL_WEIGHTS_V2 / "dinov2_fulldata_best.pth"
    if dinov2_fulldata_path.exists():
        print("\n" + "=" * 50)
        print("Loading DINOv2 (full-data)...")

        test_dataset_518 = TestDataset(
            df=test_df,
            data_dir=COMPETITION_DATA,
            image_size=518,
        )
        test_loader_518 = DataLoader(
            test_dataset_518,
            batch_size=8,
            shuffle=False,
            num_workers=4,
            pin_memory=True,
        )

        model = load_dinov2(str(dinov2_fulldata_path), hidden_dims=[128])
        model = model.to(device)

        preds = inference_single_model(model, test_loader_518, device=device)
        all_predictions.append(preds)
        prediction_weights.append(1.5)  # Higher weight for DINOv2
        print(f"DINOv2 full-data: predictions shape {preds.shape}")

        del model
        torch.cuda.empty_cache()
    else:
        print(f"DINOv2 full-data weights not found: {dinov2_fulldata_path}")

    # ===========================================================================
    # 4. Original DINOv2 4-fold ensemble (518x518)
    # ===========================================================================
    if MODEL_WEIGHTS_V1.exists():
        print("\n" + "=" * 50)
        print("Loading DINOv2 4-fold ensemble...")

        if 'test_loader_518' not in dir():
            test_dataset_518 = TestDataset(
                df=test_df,
                data_dir=COMPETITION_DATA,
                image_size=518,
            )
            test_loader_518 = DataLoader(
                test_dataset_518,
                batch_size=8,
                shuffle=False,
                num_workers=4,
                pin_memory=True,
            )

        fold_preds = []
        for fold in range(4):
            weights_path = MODEL_WEIGHTS_V1 / f"dinov2_vitb14_fold{fold}_best.pth"
            if not weights_path.exists():
                print(f"Fold {fold} not found, skipping")
                continue

            print(f"Loading fold {fold}...")
            model = load_dinov2(str(weights_path), hidden_dims=[256, 64])
            model = model.to(device)

            preds = inference_single_model(model, test_loader_518, device=device)
            fold_preds.append(preds)
            print(f"Fold {fold}: predictions shape {preds.shape}")

            del model
            torch.cuda.empty_cache()

        if fold_preds:
            ensemble_preds = np.mean(fold_preds, axis=0)
            all_predictions.append(ensemble_preds)
            prediction_weights.append(1.0)
            print(f"DINOv2 4-fold ensemble: predictions shape {ensemble_preds.shape}")

    # ===========================================================================
    # Combine all predictions
    # ===========================================================================
    if not all_predictions:
        raise ValueError("No models were loaded successfully!")

    print("\n" + "=" * 50)
    print(f"Combining {len(all_predictions)} model predictions...")
    print(f"Weights: {prediction_weights}")

    # Weighted average
    weights = np.array(prediction_weights)
    weights = weights / weights.sum()

    final_preds = sum(w * p for w, p in zip(weights, all_predictions))
    print(f"Final predictions shape: {final_preds.shape}")

    # Prediction statistics
    print("\nPrediction statistics:")
    for i, name in enumerate(TARGET_NAMES):
        print(f"  {name}: mean={final_preds[:, i].mean():.2f}, std={final_preds[:, i].std():.2f}")

    # Create submission
    print("\nCreating submission...")

    unique_images = TestDataset(test_df, COMPETITION_DATA, 384).df.reset_index(drop=True)
    image_to_pred = {}
    for idx, row in unique_images.iterrows():
        image_to_pred[row["image_path"]] = final_preds[idx]

    submission_rows = []
    for _, row in test_df.iterrows():
        sample_id = row["sample_id"]
        target_name = row["target_name"]
        pred = image_to_pred[row["image_path"]]
        target_idx = TARGET_NAMES.index(target_name)
        submission_rows.append({
            "sample_id": sample_id,
            "target": pred[target_idx],
        })

    submission = pd.DataFrame(submission_rows)
    submission.to_csv("submission.csv", index=False)
    print(f"Saved submission.csv with {len(submission)} rows")

    print("\nDone!")


if __name__ == "__main__":
    main()
