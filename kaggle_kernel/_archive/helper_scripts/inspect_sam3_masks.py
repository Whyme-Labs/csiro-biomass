"""
Inspect SAM3 masks to understand what we're getting.
"""
import os
import sys
import torch
import cv2
import numpy as np
from pathlib import Path
from PIL import Image
# Skip matplotlib - use cv2 for saving

# Local paths
DATA_DIR = Path('/Users/sohweimeng/Documents/projects/biomass-ai/data')
SAM3_WEIGHTS = Path('/Users/sohweimeng/Documents/projects/biomass-ai/kaggle_kernel/sam3_weights')
OUTPUT_DIR = Path('/Users/sohweimeng/Documents/projects/biomass-ai/kaggle_kernel/mask_inspection')
OUTPUT_DIR.mkdir(exist_ok=True)

from transformers import Sam3Processor, Sam3Model

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
IMAGE_SIZE = 384

print(f"Device: {DEVICE}")
print("Loading SAM3...")
sam3_model = Sam3Model.from_pretrained(str(SAM3_WEIGHTS)).to(DEVICE)
sam3_processor = Sam3Processor.from_pretrained(str(SAM3_WEIGHTS))
sam3_model.eval()
print("SAM3 loaded!")

CONCEPT_PROMPTS = {
    "grass": "green grass",
    "clover": "clover plant",
    "dead": "dead brown vegetation",
    "plant": "plant vegetation"
}

def get_sam3_masks_detailed(image_np, target_size=384):
    """Get detailed SAM3 masks including scores and individual instances."""
    pil_image = Image.fromarray(image_np)
    results_dict = {}

    for category, prompt in CONCEPT_PROMPTS.items():
        try:
            inputs = sam3_processor(images=pil_image, text=prompt, return_tensors="pt").to(DEVICE)

            with torch.no_grad():
                outputs = sam3_model(**inputs)

            results = sam3_processor.post_process_instance_segmentation(
                outputs,
                threshold=0.3,
                mask_threshold=0.5,
                target_sizes=[(target_size, target_size)]
            )[0]

            masks = results["masks"]  # (N, H, W) bool tensor
            scores = results["scores"]  # (N,) float tensor

            if len(masks) > 0:
                # Binary OR (current approach)
                binary_or = masks.any(dim=0).float().cpu().numpy()
                # Soft mean (suggested approach)
                soft_mean = masks.float().mean(dim=0).cpu().numpy()
                # Score-weighted mean
                weights = scores.view(-1, 1, 1).float()
                score_weighted = (masks.float() * weights).sum(dim=0) / (weights.sum() + 1e-8)
                score_weighted = score_weighted.cpu().numpy()

                results_dict[category] = {
                    'binary_or': binary_or,
                    'soft_mean': soft_mean,
                    'score_weighted': score_weighted,
                    'n_instances': len(masks),
                    'scores': scores.cpu().numpy(),
                    'individual_masks': masks.cpu().numpy()
                }
            else:
                results_dict[category] = {
                    'binary_or': np.zeros((target_size, target_size), dtype=np.float32),
                    'soft_mean': np.zeros((target_size, target_size), dtype=np.float32),
                    'score_weighted': np.zeros((target_size, target_size), dtype=np.float32),
                    'n_instances': 0,
                    'scores': np.array([]),
                    'individual_masks': np.array([])
                }

        except Exception as e:
            print(f"Error with prompt '{prompt}': {e}")
            results_dict[category] = {
                'binary_or': np.zeros((target_size, target_size), dtype=np.float32),
                'soft_mean': np.zeros((target_size, target_size), dtype=np.float32),
                'score_weighted': np.zeros((target_size, target_size), dtype=np.float32),
                'n_instances': 0,
                'scores': np.array([]),
                'individual_masks': np.array([])
            }

    return results_dict


def visualize_masks(img_rgb, masks_dict, img_name, output_dir):
    """Create visualization of masks using cv2."""
    # Save original image
    cv2.imwrite(str(output_dir / f'{img_name}_original.jpg'), cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))

    # Save each mask type
    for category, data in masks_dict.items():
        # Binary OR mask
        binary_img = (data['binary_or'] * 255).astype(np.uint8)
        cv2.imwrite(str(output_dir / f'{img_name}_{category}_binary.jpg'), binary_img)

        # Soft mean mask
        soft_img = (data['soft_mean'] * 255).astype(np.uint8)
        cv2.imwrite(str(output_dir / f'{img_name}_{category}_soft.jpg'), soft_img)

        # Score-weighted mask
        weighted_img = (data['score_weighted'] * 255).astype(np.uint8)
        cv2.imwrite(str(output_dir / f'{img_name}_{category}_weighted.jpg'), weighted_img)

        # Overlay on original
        overlay = img_rgb.copy()
        mask_colored = np.zeros_like(overlay)
        mask_colored[:,:,0] = (data['binary_or'] * 255).astype(np.uint8)  # Red channel
        overlay = cv2.addWeighted(overlay, 0.7, mask_colored, 0.3, 0)
        cv2.imwrite(str(output_dir / f'{img_name}_{category}_overlay.jpg'), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

    print(f"Saved masks for {img_name}")


def main():
    # Get a few sample images
    import pandas as pd
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    sample_images = train_df["image_path"].unique()[:5]

    for img_rel_path in sample_images:
        img_path = DATA_DIR / img_rel_path
        img_name = Path(img_rel_path).stem

        print(f"\nProcessing {img_name}...")

        # Load image
        img = cv2.imread(str(img_path))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (IMAGE_SIZE, IMAGE_SIZE))

        # Get masks
        masks_dict = get_sam3_masks_detailed(img_resized)

        # Print stats
        for category, data in masks_dict.items():
            coverage = data['binary_or'].mean() * 100
            print(f"  {category}: {data['n_instances']} instances, {coverage:.1f}% coverage")

        # Visualize
        visualize_masks(img_resized, masks_dict, img_name, OUTPUT_DIR)

        torch.cuda.empty_cache() if torch.cuda.is_available() else None


if __name__ == "__main__":
    main()
    print("\nDone! Check mask_inspection/ folder for visualizations.")
