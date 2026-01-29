"""
Test SegFormer (ADE20K pretrained) for Vegetation Segmentation
==============================================================
ADE20K has 150 classes including grass, tree, plant, etc.
Let's see if it can segment our pasture images!
"""
import modal

app = modal.App("test-segformer")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1-mesa-glx", "libglib2.0-0")
    .pip_install(
        "torch==2.6.0", "torchvision",
        extra_options="--index-url https://download.pytorch.org/whl/cu124"
    )
    .pip_install(
        "transformers", "opencv-python-headless", "pandas", "numpy<2",
        "matplotlib", "pillow", "scipy"
    )
)

vol = modal.Volume.from_name("biomass-data", create_if_missing=True)


@app.function(
    image=image,
    gpu="A100",
    timeout=3600,
    volumes={"/data": vol}
)
def test_segformer():
    import torch
    import cv2
    import pandas as pd
    import numpy as np
    from pathlib import Path
    from PIL import Image
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')
    import json
    from huggingface_hub import hf_hub_download

    DATA_DIR = Path("/data")
    OUTPUT_DIR = DATA_DIR / "segformer_test"
    OUTPUT_DIR.mkdir(exist_ok=True)

    DEVICE = "cuda"

    # Load ADE20K class labels
    print("Loading ADE20K class labels...")
    repo_id = "huggingface/label-files"
    filename = "ade20k-id2label.json"
    id2label = json.loads(Path(hf_hub_download(repo_id, filename, repo_type="dataset")).read_text())
    id2label = {int(k): v for k, v in id2label.items()}

    # Print vegetation-related classes
    print("\n=== ADE20K Vegetation-Related Classes ===")
    vegetation_classes = {}
    keywords = ['grass', 'plant', 'tree', 'flower', 'field', 'earth', 'ground',
                'soil', 'dirt', 'land', 'vegetation', 'leaf', 'bush', 'shrub']
    for class_id, class_name in id2label.items():
        for kw in keywords:
            if kw in class_name.lower():
                vegetation_classes[class_id] = class_name
                print(f"  {class_id}: {class_name}")
                break

    # Load SegFormer model
    print("\n=== Loading SegFormer (B5 - largest) ===")
    from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation

    processor = SegformerImageProcessor.from_pretrained("nvidia/segformer-b5-finetuned-ade-640-640")
    model = SegformerForSemanticSegmentation.from_pretrained("nvidia/segformer-b5-finetuned-ade-640-640")
    model = model.to(DEVICE)
    model.eval()
    print("SegFormer loaded!")

    def segment_image(image_np):
        """Segment image and return class predictions."""
        pil_image = Image.fromarray(image_np)

        inputs = processor(images=pil_image, return_tensors="pt").to(DEVICE)

        with torch.no_grad():
            outputs = model(**inputs)

        # Get logits and upsample to original size
        logits = outputs.logits  # (1, num_classes, H, W)
        upsampled = torch.nn.functional.interpolate(
            logits,
            size=image_np.shape[:2],
            mode='bilinear',
            align_corners=False
        )

        # Get predicted class per pixel
        predictions = upsampled.argmax(dim=1).squeeze().cpu().numpy()

        return predictions

    # Load sample images
    print("\n=== Loading Sample Images ===")
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    pivot_df = train_df.pivot_table(
        index=["image_path"], columns="target_name", values="target"
    ).reset_index()
    images_df = train_df.drop_duplicates('image_path')[['image_path', 'State', 'Species']].reset_index(drop=True)
    merged_df = pd.merge(images_df, pivot_df, on='image_path')

    # Sample diverse images
    sample_images = []
    for state in merged_df['State'].unique():
        state_df = merged_df[merged_df['State'] == state].sample(min(2, len(merged_df[merged_df['State'] == state])), random_state=42)
        sample_images.extend(state_df.to_dict('records'))

    print(f"Testing {len(sample_images)} images...")

    # Process each image
    all_results = []

    for idx, row in enumerate(sample_images):
        img_path = row['image_path']
        print(f"\n{'='*60}")
        print(f"Image {idx+1}: {img_path}")
        print(f"State: {row['State']}, Species: {row['Species']}")
        print(f"Biomass: Total={row['Dry_Total_g']:.1f}g, Green={row['Dry_Green_g']:.1f}g, Clover={row['Dry_Clover_g']:.1f}g")

        # Load image
        full_path = DATA_DIR / img_path
        img = cv2.imread(str(full_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Segment
        predictions = segment_image(img)

        # Analyze predictions
        unique_classes, counts = np.unique(predictions, return_counts=True)
        total_pixels = predictions.size

        print("\nDetected classes:")
        class_coverages = {}
        for cls, cnt in sorted(zip(unique_classes, counts), key=lambda x: -x[1]):
            coverage = cnt / total_pixels * 100
            class_name = id2label.get(cls, f"unknown_{cls}")
            class_coverages[class_name] = coverage
            if coverage > 1:  # Only show classes with >1% coverage
                print(f"  {class_name}: {coverage:.1f}%")

        # Create visualization
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))

        # Original image
        axes[0, 0].imshow(img)
        axes[0, 0].set_title('Original Image')
        axes[0, 0].axis('off')

        # Full segmentation map
        cmap = plt.cm.get_cmap('tab20', len(id2label))
        axes[0, 1].imshow(predictions, cmap=cmap)
        axes[0, 1].set_title('All Classes')
        axes[0, 1].axis('off')

        # Grass mask (class 9 in ADE20K is typically 'grass')
        grass_classes = [k for k, v in id2label.items() if 'grass' in v.lower()]
        grass_mask = np.isin(predictions, grass_classes).astype(np.float32)
        grass_coverage = grass_mask.mean() * 100

        axes[0, 2].imshow(img)
        axes[0, 2].imshow(grass_mask, alpha=0.5, cmap='Greens')
        axes[0, 2].set_title(f'Grass: {grass_coverage:.1f}%')
        axes[0, 2].axis('off')

        # Plant/tree mask
        plant_classes = [k for k, v in id2label.items() if 'plant' in v.lower() or 'tree' in v.lower()]
        plant_mask = np.isin(predictions, plant_classes).astype(np.float32)
        plant_coverage = plant_mask.mean() * 100

        axes[1, 0].imshow(img)
        axes[1, 0].imshow(plant_mask, alpha=0.5, cmap='Greens')
        axes[1, 0].set_title(f'Plant/Tree: {plant_coverage:.1f}%')
        axes[1, 0].axis('off')

        # Earth/soil mask
        earth_classes = [k for k, v in id2label.items() if any(x in v.lower() for x in ['earth', 'ground', 'soil', 'dirt', 'land', 'field'])]
        earth_mask = np.isin(predictions, earth_classes).astype(np.float32)
        earth_coverage = earth_mask.mean() * 100

        axes[1, 1].imshow(img)
        axes[1, 1].imshow(earth_mask, alpha=0.5, cmap='Oranges')
        axes[1, 1].set_title(f'Earth/Soil: {earth_coverage:.1f}%')
        axes[1, 1].axis('off')

        # Combined vegetation mask (grass + plant - for background removal)
        veg_mask = np.maximum(grass_mask, plant_mask)
        veg_coverage = veg_mask.mean() * 100

        # Show image with background removed
        masked_img = img.copy()
        masked_img[veg_mask < 0.5] = [128, 128, 128]  # Gray background

        axes[1, 2].imshow(masked_img)
        axes[1, 2].set_title(f'Vegetation Only: {veg_coverage:.1f}%')
        axes[1, 2].axis('off')

        plt.suptitle(f"{row['State']} - {row['Species']}\nTotal={row['Dry_Total_g']:.1f}g, Green={row['Dry_Green_g']:.1f}g, Clover={row['Dry_Clover_g']:.1f}g", fontsize=14)
        plt.tight_layout()

        safe_name = img_path.replace('/', '_').replace('.jpg', '')
        save_path = OUTPUT_DIR / f"segformer_{safe_name}.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {save_path}")

        all_results.append({
            'image': img_path,
            'state': row['State'],
            'species': row['Species'],
            'grass_coverage': grass_coverage,
            'plant_coverage': plant_coverage,
            'earth_coverage': earth_coverage,
            'vegetation_coverage': veg_coverage,
            'ground_truth_total': row['Dry_Total_g'],
            'ground_truth_green': row['Dry_Green_g'],
            'ground_truth_clover': row['Dry_Clover_g']
        })

    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)

    results_df = pd.DataFrame(all_results)
    print(f"\nAverage coverages:")
    print(f"  Grass: {results_df['grass_coverage'].mean():.1f}% ± {results_df['grass_coverage'].std():.1f}%")
    print(f"  Plant/Tree: {results_df['plant_coverage'].mean():.1f}% ± {results_df['plant_coverage'].std():.1f}%")
    print(f"  Earth/Soil: {results_df['earth_coverage'].mean():.1f}% ± {results_df['earth_coverage'].std():.1f}%")
    print(f"  Total Vegetation: {results_df['vegetation_coverage'].mean():.1f}% ± {results_df['vegetation_coverage'].std():.1f}%")

    # Correlation with biomass
    from scipy.stats import pearsonr
    if len(results_df) > 3:
        corr, p = pearsonr(results_df['vegetation_coverage'], results_df['ground_truth_total'])
        print(f"\nCorrelation (veg_coverage vs total_biomass): r={corr:.3f}, p={p:.3f}")

        corr_green, p_green = pearsonr(results_df['grass_coverage'], results_df['ground_truth_green'])
        print(f"Correlation (grass_coverage vs green_biomass): r={corr_green:.3f}, p={p_green:.3f}")

    vol.commit()

    return all_results


if __name__ == "__main__":
    with app.run():
        results = test_segformer.remote()
        print(f"\nDone!")
