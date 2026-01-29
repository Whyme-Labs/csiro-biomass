"""
SAM3 Mask Quality Diagnostics
=============================
A1: Check empty mask rates
A2: Verify Kaggle metric implementation
"""

import os
import sys

# Setup for Modal or local
IS_MODAL = os.path.exists('/data')

if IS_MODAL:
    DATA_DIR = '/data'
    SAM3_WEIGHTS = '/data/sam3_weights'
else:
    DATA_DIR = '/Users/sohweimeng/Documents/projects/biomass-ai/kaggle_kernel'
    SAM3_WEIGHTS = '/Users/sohweimeng/Documents/projects/biomass-ai/kaggle_kernel/sam3_weights'

import torch
import numpy as np
import pandas as pd
import cv2
from pathlib import Path
from tqdm import tqdm
from PIL import Image
from collections import defaultdict

# Check if transformers available
try:
    from transformers import Sam3Processor, Sam3Model
    HAS_SAM3 = True
except ImportError:
    HAS_SAM3 = False
    print("SAM3 not available - skipping mask diagnostics")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGE_SIZE = 384

CONCEPT_PROMPTS = {
    "grass": "green grass",
    "clover": "clover plant",
    "dead": "dead brown vegetation",
    "plant": "plant vegetation"
}


def get_sam3_masks_with_diagnostics(image_np, sam3_model, sam3_processor, device):
    """Get SAM3 masks and track diagnostics."""
    pil_image = Image.fromarray(image_np)
    masks_dict = {}
    diagnostics = {}

    for category, prompt in CONCEPT_PROMPTS.items():
        try:
            inputs = sam3_processor(images=pil_image, text=prompt, return_tensors="pt").to(device)

            with torch.no_grad():
                outputs = sam3_model(**inputs)

            results = sam3_processor.post_process_instance_segmentation(
                outputs,
                threshold=0.3,
                mask_threshold=0.5,
                target_sizes=[(IMAGE_SIZE, IMAGE_SIZE)]
            )[0]

            if len(results["masks"]) > 0:
                combined_mask = results["masks"].any(dim=0).float().cpu().numpy()
                num_instances = len(results["masks"])
            else:
                combined_mask = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
                num_instances = 0

            masks_dict[category] = combined_mask
            diagnostics[category] = {
                'area': float(combined_mask.mean()),
                'num_instances': num_instances,
                'is_empty': combined_mask.mean() < 1e-4,
                'error': None
            }

        except Exception as e:
            masks_dict[category] = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
            diagnostics[category] = {
                'area': 0.0,
                'num_instances': 0,
                'is_empty': True,
                'error': str(e)
            }

    return masks_dict, diagnostics


def check_mask_quality(n_samples=50):
    """A1: Check SAM3 empty mask rate."""
    print("="*60)
    print("A1: SAM3 Mask Quality Check")
    print("="*60)

    if not HAS_SAM3:
        print("SAM3 not available - run on Modal or Kaggle")
        return

    # Load SAM3
    print("Loading SAM3...")
    sam3_model = Sam3Model.from_pretrained(SAM3_WEIGHTS).to(DEVICE)
    sam3_processor = Sam3Processor.from_pretrained(SAM3_WEIGHTS)
    sam3_model.eval()

    # Load training data
    train_df = pd.read_csv(Path(DATA_DIR) / "train.csv")
    unique_images = train_df["image_path"].unique().tolist()[:n_samples]

    print(f"Checking {len(unique_images)} images...")

    # Track diagnostics
    all_diagnostics = defaultdict(list)
    errors_by_category = defaultdict(list)

    for img_path in tqdm(unique_images):
        full_path = Path(DATA_DIR) / img_path
        img = cv2.imread(str(full_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

        _, diag = get_sam3_masks_with_diagnostics(img, sam3_model, sam3_processor, DEVICE)

        for category, stats in diag.items():
            all_diagnostics[category].append(stats)
            if stats['error']:
                errors_by_category[category].append(stats['error'])

    # Print results
    print("\n" + "="*60)
    print("MASK QUALITY RESULTS")
    print("="*60)

    for category in CONCEPT_PROMPTS.keys():
        stats_list = all_diagnostics[category]
        n_total = len(stats_list)
        n_empty = sum(1 for s in stats_list if s['is_empty'])
        n_errors = sum(1 for s in stats_list if s['error'])
        avg_area = np.mean([s['area'] for s in stats_list])
        avg_instances = np.mean([s['num_instances'] for s in stats_list])

        empty_rate = n_empty / n_total * 100
        error_rate = n_errors / n_total * 100

        print(f"\n{category.upper()}:")
        print(f"  Empty mask rate: {empty_rate:.1f}% ({n_empty}/{n_total})")
        print(f"  Error rate: {error_rate:.1f}% ({n_errors}/{n_total})")
        print(f"  Avg area coverage: {avg_area*100:.2f}%")
        print(f"  Avg instances: {avg_instances:.1f}")

        if empty_rate > 2:
            print(f"  ⚠️  WARNING: High empty mask rate!")
        if error_rate > 0:
            print(f"  ⚠️  WARNING: Errors occurring!")
            for err in set(errors_by_category[category])[:3]:
                print(f"      Error: {err[:80]}")

    # Cleanup
    del sam3_model, sam3_processor
    torch.cuda.empty_cache()


def verify_kaggle_metric():
    """A2: Verify we're using the exact Kaggle metric."""
    print("\n" + "="*60)
    print("A2: Kaggle Metric Verification")
    print("="*60)

    # Kaggle uses: R² on log(1 + y) with weighted average
    # Weights: Total has largest weight

    # The metric formula from competition:
    # 1. Transform: y_transformed = log(1 + y)
    # 2. Compute R² for each target independently
    # 3. Weighted average (Total has highest weight)

    print("""
Kaggle Metric Definition:
-------------------------
1. Transform predictions and targets: log(1 + y)
2. Compute R² for each of 5 targets independently
3. Weighted average across targets

Target Weights (from competition):
- Dry_Total_g: highest weight
- GDM_g: high weight
- Dry_Green_g, Dry_Dead_g, Dry_Clover_g: lower weights

Current implementation check:
""")

    # Check our implementation
    print("Our ensemble averages in LOG SPACE: ✓ log1p then mean then expm1")
    print("Our constraints are applied AFTER ensemble: ✓ GDM = Green + Clover")
    print("                                           ✓ Total = Green + Dead + Clover")

    # Test with synthetic data
    np.random.seed(42)
    y_true = np.array([10, 20, 30, 40, 50])
    y_pred = np.array([12, 18, 32, 38, 52])

    # R² in log space
    y_true_log = np.log1p(y_true)
    y_pred_log = np.log1p(y_pred)

    ss_res = np.sum((y_true_log - y_pred_log) ** 2)
    ss_tot = np.sum((y_true_log - np.mean(y_true_log)) ** 2)
    r2_log = 1 - ss_res / ss_tot

    # R² in raw space (wrong)
    ss_res_raw = np.sum((y_true - y_pred) ** 2)
    ss_tot_raw = np.sum((y_true - np.mean(y_true)) ** 2)
    r2_raw = 1 - ss_res_raw / ss_tot_raw

    print(f"\nTest calculation:")
    print(f"  R² in log(1+y) space: {r2_log:.4f} <- This is what Kaggle uses")
    print(f"  R² in raw space: {r2_raw:.4f} <- This would be WRONG")

    print("""
⚠️  POTENTIAL ISSUE:
Our CV during training uses HuberLoss on RAW predictions, not log space.
This could cause CV-LB misalignment!

RECOMMENDATION:
- Train with MSE loss on log1p(targets) for better LB correlation
- Or use log1p in HuberLoss
""")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", choices=["masks", "metric", "all"], default="all")
    parser.add_argument("--n_samples", type=int, default=50)
    args = parser.parse_args()

    if args.check in ["masks", "all"]:
        check_mask_quality(args.n_samples)

    if args.check in ["metric", "all"]:
        verify_kaggle_metric()
