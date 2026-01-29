"""
CSIRO Biomass Prediction using Custom U-Net Segmentation.
VERSION 12: FALLBACK TEST - Forces fallback to determine if 0.31 score was from fallback
"""

import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from tqdm import tqdm
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import timm
import traceback

# ===== Configuration =====
DATA_DIR = Path("/kaggle/input/csiro-biomass")
WEIGHTS_DIR = Path("/kaggle/input/csiro-biomass-segmenter-weights")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# TEST FLAG: Set to True to force fallback and see what score it gets
FORCE_FALLBACK_TEST = True

print(f"Device: {DEVICE}")
print(f"FORCE_FALLBACK_TEST: {FORCE_FALLBACK_TEST}")


def create_fallback_submission(data_dir, error_msg="Unknown error"):
    """Create a simple baseline submission using training data means."""
    print(f"\n*** FALLBACK MODE: {error_msg} ***")

    train_df = pd.read_csv(data_dir / "train.csv")
    test_df = pd.read_csv(data_dir / "test.csv")

    # Calculate mean values from training data for each target
    target_means = {}
    for target in ["Dry_Green_g", "Dry_Dead_g", "Dry_Clover_g", "Dry_Total_g", "GDM_g"]:
        target_rows = train_df[train_df["sample_id"].str.contains(target)]
        target_means[target] = target_rows["target"].mean() if len(target_rows) > 0 else 10.0

    print(f"Training means: {target_means}")

    # Create submission with mean predictions
    submission_rows = []
    for _, row in test_df.iterrows():
        sample_id = row["sample_id"]
        target_name = row["target_name"]
        submission_rows.append({
            "sample_id": sample_id,
            "target": target_means.get(target_name, 10.0),
        })

    submission = pd.DataFrame(submission_rows)
    submission.to_csv("submission.csv", index=False)
    print(f"Fallback submission saved! Shape: {submission.shape}")
    print(submission.head(10))
    return submission


# ===== FORCE FALLBACK TEST =====
if FORCE_FALLBACK_TEST:
    print("\n" + "="*60)
    print("FORCED FALLBACK TEST")
    print("This will show what score the fallback (mean predictions) gets")
    print("="*60)
    create_fallback_submission(DATA_DIR, "FORCED TEST")
    print("\nDone - fallback submission created")
else:
    # Normal pipeline would go here
    print("Normal pipeline - not running in this test version")
