"""Improved dataset with stronger augmentation for small dataset (357 images)."""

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

# Target names
TARGET_NAMES = ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g", "GDM_g", "Dry_Total_g"]
PRIMITIVE_TARGETS = ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g"]


def get_strong_transforms(
    image_size: int = 384,
    train: bool = True,
) -> A.Compose:
    """
    Stronger augmentations for small dataset.

    Key changes from original:
    - More aggressive color jitter
    - RandomErasing (similar to CutOut)
    - More rotation options
    - Blur and noise
    """
    if train:
        return A.Compose([
            # Spatial transforms
            A.RandomResizedCrop(
                height=image_size,
                width=image_size,
                scale=(0.7, 1.0),  # More aggressive crop
                ratio=(0.8, 1.2),
                p=1.0,
            ),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Affine(
                rotate=(-30, 30),
                scale=(0.9, 1.1),
                shear=(-10, 10),
                p=0.3,
            ),

            # Color transforms (much stronger)
            A.OneOf([
                A.ColorJitter(
                    brightness=0.3,
                    contrast=0.3,
                    saturation=0.3,
                    hue=0.1,
                    p=1.0,
                ),
                A.HueSaturationValue(
                    hue_shift_limit=20,
                    sat_shift_limit=30,
                    val_shift_limit=30,
                    p=1.0,
                ),
            ], p=0.8),

            # Additional augmentations
            A.OneOf([
                A.GaussNoise(var_limit=(10.0, 100.0), p=1.0),
                A.GaussianBlur(blur_limit=(3, 7), p=1.0),
                A.MotionBlur(blur_limit=7, p=1.0),
            ], p=0.3),

            # RandomErasing (CutOut-like)
            A.CoarseDropout(
                max_holes=8,
                max_height=image_size // 8,
                max_width=image_size // 8,
                min_holes=1,
                min_height=image_size // 16,
                min_width=image_size // 16,
                fill_value=0,
                p=0.3,
            ),

            # Normalize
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


class BiomassDatasetV2(Dataset):
    """
    Improved dataset with MixUp support.

    MixUp: blend two images and their labels to create new training samples.
    This is highly effective for small datasets.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        image_dir: str,
        transforms: Optional[A.Compose] = None,
        target_cols: List[str] = PRIMITIVE_TARGETS,
        is_test: bool = False,
        use_mixup: bool = False,
        mixup_alpha: float = 0.4,
    ):
        self.df = df.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.transforms = transforms
        self.target_cols = target_cols
        self.is_test = is_test
        self.use_mixup = use_mixup and not is_test
        self.mixup_alpha = mixup_alpha

    def __len__(self) -> int:
        return len(self.df)

    def _load_image(self, idx: int) -> np.ndarray:
        row = self.df.iloc[idx]
        img_path = self.image_dir / row["image_path"]
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return image

    def _get_targets(self, idx: int) -> np.ndarray:
        row = self.df.iloc[idx]
        return np.array([row[col] for col in self.target_cols], dtype=np.float32)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        image = self._load_image(idx)

        if self.use_mixup and np.random.random() < 0.5:
            # MixUp: blend with another random image
            idx2 = np.random.randint(len(self))
            image2 = self._load_image(idx2)

            # Sample mixing ratio from Beta distribution
            lam = np.random.beta(self.mixup_alpha, self.mixup_alpha)

            # Resize to same size before mixing
            h, w = image.shape[:2]
            image2 = cv2.resize(image2, (w, h))

            # Blend images
            image = (lam * image + (1 - lam) * image2).astype(np.uint8)

            # Blend targets
            targets1 = self._get_targets(idx)
            targets2 = self._get_targets(idx2)
            targets = lam * targets1 + (1 - lam) * targets2
        else:
            targets = self._get_targets(idx) if not self.is_test else None

        # Apply transforms
        if self.transforms:
            transformed = self.transforms(image=image)
            image = transformed["image"]

        result = {"image": image, "idx": idx}

        if not self.is_test:
            result["targets"] = torch.tensor(targets, dtype=torch.float32)

        return result


def prepare_train_df(data_dir: Path) -> pd.DataFrame:
    """Load and pivot train.csv to have one row per image."""
    df = pd.read_csv(data_dir / "train.csv")

    df["base_id"] = df["sample_id"].str.split("__").str[0]

    meta_cols = ["image_path", "Sampling_Date", "State", "Species", "Pre_GSHH_NDVI", "Height_Ave_cm"]
    meta_df = df.groupby("base_id")[meta_cols].first().reset_index()

    target_df = df.pivot(index="base_id", columns="target_name", values="target").reset_index()

    result = meta_df.merge(target_df, on="base_id")
    result = result.rename(columns={"State": "state"})

    return result


def create_folds(
    df: pd.DataFrame,
    n_folds: int = 4,
    group_col: str = "state",
) -> pd.DataFrame:
    """Create fold column using GroupKFold."""
    df = df.copy()
    df["fold"] = -1

    if group_col in df.columns:
        gkf = GroupKFold(n_splits=n_folds)
        groups = df[group_col].values
        for fold, (_, val_idx) in enumerate(gkf.split(df, groups=groups)):
            df.loc[val_idx, "fold"] = fold
    else:
        from sklearn.model_selection import KFold
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
        for fold, (_, val_idx) in enumerate(kf.split(df)):
            df.loc[val_idx, "fold"] = fold

    return df


def get_dataloaders_v2(
    data_dir: str,
    fold: int = 0,
    n_folds: int = 4,
    image_size: int = 384,
    batch_size: int = 16,
    num_workers: int = 4,
    group_col: str = "state",
    use_mixup: bool = True,
    mixup_alpha: float = 0.4,
) -> Tuple[DataLoader, DataLoader]:
    """Create train and validation dataloaders with strong augmentation."""
    data_dir = Path(data_dir)

    train_df = prepare_train_df(data_dir)
    print(f"Loaded {len(train_df)} unique images")

    train_df = create_folds(train_df, n_folds=n_folds, group_col=group_col)

    train_data = train_df[train_df["fold"] != fold].reset_index(drop=True)
    val_data = train_df[train_df["fold"] == fold].reset_index(drop=True)

    print(f"Fold {fold}: Train={len(train_data)}, Val={len(val_data)}")

    train_transforms = get_strong_transforms(image_size=image_size, train=True)
    val_transforms = get_strong_transforms(image_size=image_size, train=False)

    train_dataset = BiomassDatasetV2(
        df=train_data,
        image_dir=data_dir,
        transforms=train_transforms,
        target_cols=PRIMITIVE_TARGETS,
        use_mixup=use_mixup,
        mixup_alpha=mixup_alpha,
    )

    val_dataset = BiomassDatasetV2(
        df=val_data,
        image_dir=data_dir,
        transforms=val_transforms,
        target_cols=PRIMITIVE_TARGETS,
        use_mixup=False,
    )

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


def get_full_train_dataloader(
    data_dir: str,
    image_size: int = 384,
    batch_size: int = 16,
    num_workers: int = 4,
    use_mixup: bool = True,
    mixup_alpha: float = 0.4,
) -> DataLoader:
    """
    Get dataloader using ALL training data (no validation split).

    Use this for final training when you want to maximize training data.
    """
    data_dir = Path(data_dir)

    train_df = prepare_train_df(data_dir)
    print(f"Full training on {len(train_df)} images (no holdout)")

    train_transforms = get_strong_transforms(image_size=image_size, train=True)

    train_dataset = BiomassDatasetV2(
        df=train_df,
        image_dir=data_dir,
        transforms=train_transforms,
        target_cols=PRIMITIVE_TARGETS,
        use_mixup=use_mixup,
        mixup_alpha=mixup_alpha,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )

    return train_loader
