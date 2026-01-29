"""
Precompute Vegetation Masks with ExG (Excess Green)
====================================================
Use vegetation indices to segment vegetation and remove background (soil).
This creates cleaner training images that focus on vegetation features
without state-specific soil color bias.

Output: vegetation_masks/ directory with binary masks for each image
"""
import modal

app = modal.App("precompute-vegetation-masks")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1-mesa-glx", "libglib2.0-0")
    .pip_install(
        "opencv-python-headless", "pandas", "numpy<2",
        "tqdm", "pillow", "scipy"
    )
)

vol = modal.Volume.from_name("biomass-data", create_if_missing=True)


@app.function(
    image=image,
    gpu=None,  # CPU is fine for this
    timeout=3600,
    volumes={"/data": vol}
)
def precompute_masks():
    import cv2
    import pandas as pd
    import numpy as np
    from pathlib import Path
    from tqdm import tqdm
    from scipy import ndimage

    DATA_DIR = Path("/data")
    OUTPUT_DIR = DATA_DIR / "vegetation_masks"
    OUTPUT_DIR.mkdir(exist_ok=True)

    def get_vegetation_mask(image_np, threshold=0.05):
        """
        Get vegetation mask using ExG (Excess Green) index.
        This works well for agricultural images with soil background.

        ExG = 2*G - R - B (normalized to [0,1])
        Higher values = more green = vegetation
        """
        # Normalize to float
        img_float = image_np.astype(np.float32) / 255.0
        R, G, B = img_float[:,:,0], img_float[:,:,1], img_float[:,:,2]

        # Calculate ExG (Excess Green)
        # Range: -2 to 2, but typically -1 to 1
        exg = 2*G - R - B

        # Calculate ExGR (Excess Green minus Excess Red) for better separation
        exr = 1.4*R - G
        exgr = exg - exr

        # Normalize to [0, 1]
        exg_norm = np.clip((exg + 2) / 4, 0, 1)
        exgr_norm = np.clip((exgr + 2) / 4, 0, 1)

        # Combined score
        combined = 0.6 * exg_norm + 0.4 * exgr_norm

        # Otsu's threshold for adaptive binarization
        # But use minimum threshold for very green images
        mask = (combined > 0.5 + threshold).astype(np.float32)

        # Clean up with morphological operations
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)  # Fill holes
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)   # Remove noise

        # Fill small holes
        mask_filled = ndimage.binary_fill_holes(mask > 0.5).astype(np.float32)

        return mask_filled

    # Load training data
    print("\n=== Loading Training Data ===")
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    unique_images = train_df["image_path"].unique().tolist()
    print(f"Total images to process: {len(unique_images)}")

    # Process each image
    print("\n=== Generating Vegetation Masks ===")
    stats = {
        'total': 0,
        'high_coverage': 0,  # >50% vegetation
        'medium_coverage': 0,  # 20-50%
        'low_coverage': 0,  # <20%
        'coverage_values': []
    }

    for i, img_path in enumerate(tqdm(unique_images)):
        full_path = DATA_DIR / img_path

        # Load image
        img = cv2.imread(str(full_path))
        if img is None:
            print(f"  Could not load: {img_path}")
            continue

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        original_h, original_w = img.shape[:2]

        # Get vegetation mask
        mask = get_vegetation_mask(img)

        # Create standardized size versions for training
        mask_384 = cv2.resize(mask, (384, 384), interpolation=cv2.INTER_NEAREST)
        mask_512 = cv2.resize(mask, (512, 512), interpolation=cv2.INTER_NEAREST)
        mask_768 = cv2.resize(mask, (768, 768), interpolation=cv2.INTER_NEAREST)
        mask_original = mask

        # Calculate coverage
        coverage = mask.mean() * 100
        stats['coverage_values'].append(coverage)
        stats['total'] += 1

        if coverage > 50:
            stats['high_coverage'] += 1
        elif coverage > 20:
            stats['medium_coverage'] += 1
        else:
            stats['low_coverage'] += 1

        # Save masks
        # Create safe filename
        safe_name = img_path.replace('/', '_').replace('.jpg', '.npy')

        # Save as compressed numpy arrays
        np.save(OUTPUT_DIR / f"mask_original_{safe_name}", mask_original.astype(np.float16))
        np.save(OUTPUT_DIR / f"mask_384_{safe_name}", mask_384.astype(np.float16))
        np.save(OUTPUT_DIR / f"mask_512_{safe_name}", mask_512.astype(np.float16))
        np.save(OUTPUT_DIR / f"mask_768_{safe_name}", mask_768.astype(np.float16))

        if (i + 1) % 100 == 0:
            print(f"\n  Processed {i+1}/{len(unique_images)}")
            print(f"  Recent coverage: {coverage:.1f}%")
            vol.commit()

    # Final statistics
    print("\n" + "="*60)
    print("VEGETATION MASK STATISTICS")
    print("="*60)
    print(f"Total images processed: {stats['total']}")
    print(f"High coverage (>50%): {stats['high_coverage']} ({100*stats['high_coverage']/stats['total']:.1f}%)")
    print(f"Medium coverage (20-50%): {stats['medium_coverage']} ({100*stats['medium_coverage']/stats['total']:.1f}%)")
    print(f"Low coverage (<20%): {stats['low_coverage']} ({100*stats['low_coverage']/stats['total']:.1f}%)")

    coverage_arr = np.array(stats['coverage_values'])
    print(f"\nCoverage distribution:")
    print(f"  Mean: {coverage_arr.mean():.1f}%")
    print(f"  Std: {coverage_arr.std():.1f}%")
    print(f"  Min: {coverage_arr.min():.1f}%")
    print(f"  Max: {coverage_arr.max():.1f}%")

    # Save metadata
    metadata = {
        'total_images': stats['total'],
        'mask_sizes': [384, 512, 768, 'original'],
        'method': 'ExG + ExGR vegetation index',
        'coverage_mean': float(coverage_arr.mean()),
        'coverage_std': float(coverage_arr.std()),
    }

    import json
    with open(OUTPUT_DIR / "metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)

    vol.commit()

    return stats


if __name__ == "__main__":
    with app.run():
        stats = precompute_masks.remote()
        print(f"\nDone! Stats: {stats}")
