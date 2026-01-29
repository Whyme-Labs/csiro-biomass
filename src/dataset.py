"""Dataset and data loading utilities for CSIRO Biomass competition."""

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader, Dataset

from configs.default import PRIMITIVE_TARGETS, TARGET_NAMES


def get_transforms(
    image_size: int = 448,
    train: bool = True,
    color_jitter: float = 0.2,
    random_crop_scale: Tuple[float, float] = (0.8, 1.0),
) -> A.Compose:
    """Get albumentations transforms for training or validation."""

    if train:
        return A.Compose([
            A.RandomResizedCrop(
                height=image_size,
                width=image_size,
                scale=random_crop_scale,
                ratio=(0.9, 1.1),
                p=1.0,
            ),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.ColorJitter(
                brightness=color_jitter,
                contrast=color_jitter,
                saturation=color_jitter,
                hue=color_jitter * 0.5,
                p=0.8,
            ),
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
            ToTensorV2(),
        ])
    else:
        return A.Compose([
            A.Resize(height=image_size, width=image_size),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
            ToTensorV2(),
        ])


class BiomassDataset(Dataset):
    """Dataset for CSIRO Biomass competition."""

    def __init__(
        self,
        df: pd.DataFrame,
        image_dir: str,
        transforms: Optional[A.Compose] = None,
        target_cols: List[str] = PRIMITIVE_TARGETS,
        is_test: bool = False,
    ):
        """
        Args:
            df: DataFrame with image paths and targets
            image_dir: Root directory containing images
            transforms: Albumentations transforms
            target_cols: Which target columns to return
            is_test: If True, don't load targets
        """
        self.df = df.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.transforms = transforms
        self.target_cols = target_cols
        self.is_test = is_test

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.df.iloc[idx]

        # Load image
        img_path = self.image_dir / row["image_path"]
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Apply transforms
        if self.transforms:
            transformed = self.transforms(image=image)
            image = transformed["image"]

        result = {"image": image, "idx": idx}

        # Load targets if not test
        if not self.is_test:
            targets = torch.tensor(
                [row[col] for col in self.target_cols],
                dtype=torch.float32,
            )
            result["targets"] = targets

        return result


def create_folds(
    df: pd.DataFrame,
    n_folds: int = 5,
    group_col: str = "state",
    seed: int = 42,
) -> pd.DataFrame:
    """Create fold column using GroupKFold."""
    df = df.copy()
    df["fold"] = -1

    # Use GroupKFold to ensure same site/state doesn't appear in train and val
    if group_col in df.columns:
        gkf = GroupKFold(n_splits=n_folds)
        groups = df[group_col].values
        for fold, (_, val_idx) in enumerate(gkf.split(df, groups=groups)):
            df.loc[val_idx, "fold"] = fold
    else:
        # Fallback to regular KFold if group column not available
        from sklearn.model_selection import KFold
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
        for fold, (_, val_idx) in enumerate(kf.split(df)):
            df.loc[val_idx, "fold"] = fold

    return df


def prepare_train_df(data_dir: Path) -> pd.DataFrame:
    """
    Load and pivot train.csv to have one row per image with all targets.

    Original format: each row is (image, target_name, target_value)
    Output format: each row is (image, Green, Dead, Clover, metadata...)
    """
    df = pd.read_csv(data_dir / "train.csv")

    # Extract base image ID from sample_id (e.g., "ID1011485656__Dry_Clover_g" -> "ID1011485656")
    df["base_id"] = df["sample_id"].str.split("__").str[0]

    # Pivot to get one row per image
    # Keep first occurrence of metadata columns
    meta_cols = ["image_path", "Sampling_Date", "State", "Species", "Pre_GSHH_NDVI", "Height_Ave_cm"]
    meta_df = df.groupby("base_id")[meta_cols].first().reset_index()

    # Pivot targets
    target_df = df.pivot(index="base_id", columns="target_name", values="target").reset_index()

    # Merge
    result = meta_df.merge(target_df, on="base_id")

    # Rename for consistency
    result = result.rename(columns={"State": "state"})

    return result


def get_dataloaders(
    data_dir: str,
    fold: int = 0,
    n_folds: int = 5,
    image_size: int = 448,
    batch_size: int = 16,
    num_workers: int = 4,
    group_col: str = "state",
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader]:
    """Create train and validation dataloaders for a specific fold."""

    data_dir = Path(data_dir)

    # Load and prepare train data
    train_df = prepare_train_df(data_dir)
    print(f"Loaded {len(train_df)} unique images")

    # Create folds
    train_df = create_folds(train_df, n_folds=n_folds, group_col=group_col, seed=seed)

    # Split by fold
    train_data = train_df[train_df["fold"] != fold].reset_index(drop=True)
    val_data = train_df[train_df["fold"] == fold].reset_index(drop=True)

    print(f"Fold {fold}: Train={len(train_data)}, Val={len(val_data)}")

    # Create datasets
    train_transforms = get_transforms(image_size=image_size, train=True)
    val_transforms = get_transforms(image_size=image_size, train=False)

    train_dataset = BiomassDataset(
        df=train_data,
        image_dir=data_dir,  # image_path already includes 'train/' prefix
        transforms=train_transforms,
        target_cols=PRIMITIVE_TARGETS,
    )

    val_dataset = BiomassDataset(
        df=val_data,
        image_dir=data_dir,  # image_path already includes 'train/' prefix
        transforms=val_transforms,
        target_cols=PRIMITIVE_TARGETS,
    )

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, val_loader


def get_test_dataloader(
    data_dir: str,
    image_size: int = 448,
    batch_size: int = 16,
    num_workers: int = 4,
) -> DataLoader:
    """Create test dataloader for inference."""

    data_dir = Path(data_dir)

    # Load test CSV
    test_df = pd.read_csv(data_dir / "test.csv")

    # Create dataset
    test_transforms = get_transforms(image_size=image_size, train=False)

    test_dataset = BiomassDataset(
        df=test_df,
        image_dir=data_dir / "test_images",
        transforms=test_transforms,
        is_test=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return test_loader
