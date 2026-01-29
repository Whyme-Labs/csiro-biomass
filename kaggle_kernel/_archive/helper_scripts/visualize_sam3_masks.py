"""
Visualize SAM3 Masks for Biomass Images
=======================================
Check what SAM3 actually detects for grass, clover, dead vegetation.
"""
import modal

app = modal.App("visualize-sam3-masks")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1-mesa-glx", "libglib2.0-0", "git")
    .pip_install(
        "torch==2.5.0", "torchvision",
        extra_options="--index-url https://download.pytorch.org/whl/cu121"
    )
    .pip_install(
        "timm", "opencv-python-headless", "pandas", "numpy<2",
        "tqdm", "matplotlib", "pillow"
    )
    .run_commands(
        "pip install git+https://github.com/huggingface/transformers.git"
    )
)

vol = modal.Volume.from_name("biomass-data", create_if_missing=True)


@app.function(
    image=image,
    gpu="A100",
    timeout=3600,
    volumes={"/data": vol}
)
def visualize_masks():
    import torch
    import cv2
    import pandas as pd
    import numpy as np
    from pathlib import Path
    from PIL import Image
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')

    DATA_DIR = Path("/data")
    SAM3_WEIGHTS = DATA_DIR / "sam3_weights"
    OUTPUT_DIR = DATA_DIR / "sam3_mask_visualizations"
    OUTPUT_DIR.mkdir(exist_ok=True)

    DEVICE = "cuda"

    # Test multiple resolutions
    RESOLUTIONS = [384, 512, 768]

    # Load SAM3
    print("Loading SAM 3 model...")
    from transformers import Sam3Processor, Sam3Model

    sam3_model = Sam3Model.from_pretrained(str(SAM3_WEIGHTS)).to(DEVICE)
    sam3_processor = Sam3Processor.from_pretrained(str(SAM3_WEIGHTS))
    sam3_model.eval()
    print("SAM 3 loaded!")

    # Print model info
    print(f"\nSAM3 Model Info:")
    print(f"  Image encoder output shape: check during inference")

    # Concept prompts
    CONCEPT_PROMPTS = {
        "grass": "green grass",
        "clover": "clover plant",
        "dead": "dead brown vegetation",
        "plant": "plant vegetation"
    }

    def get_sam3_masks_and_features(image_np, image_size):
        """Get SAM3 masks and encoder features."""
        pil_image = Image.fromarray(image_np)
        masks_dict = {}
        encoder_features = None

        for category, prompt in CONCEPT_PROMPTS.items():
            try:
                inputs = sam3_processor(images=pil_image, text=prompt, return_tensors="pt").to(DEVICE)

                with torch.no_grad():
                    outputs = sam3_model(**inputs, output_hidden_states=True)

                # Get encoder features (only once)
                if encoder_features is None and hasattr(outputs, 'vision_hidden_states'):
                    # Get the last hidden state from vision encoder
                    encoder_features = outputs.vision_hidden_states[-1] if outputs.vision_hidden_states else None
                    if encoder_features is not None:
                        print(f"  Vision encoder output shape: {encoder_features.shape}")

                results = sam3_processor.post_process_instance_segmentation(
                    outputs,
                    threshold=0.3,
                    mask_threshold=0.5,
                    target_sizes=[(image_size, image_size)]
                )[0]

                if len(results["masks"]) > 0:
                    combined_mask = results["masks"].any(dim=0).float().cpu().numpy()
                    num_instances = len(results["masks"])
                else:
                    combined_mask = np.zeros((image_size, image_size), dtype=np.float32)
                    num_instances = 0

                masks_dict[category] = {
                    'mask': combined_mask,
                    'num_instances': num_instances,
                    'scores': results.get('scores', [])
                }

            except Exception as e:
                print(f"Error with prompt '{prompt}': {e}")
                masks_dict[category] = {
                    'mask': np.zeros((image_size, image_size), dtype=np.float32),
                    'num_instances': 0,
                    'scores': []
                }

        return masks_dict, encoder_features

    # Load training data
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    pivot_df = train_df.pivot_table(
        index=["image_path"], columns="target_name", values="target"
    ).reset_index()

    images_df = train_df.drop_duplicates('image_path')[['image_path', 'State', 'Species']].reset_index(drop=True)
    merged_df = pd.merge(images_df, pivot_df, on='image_path')

    # Sample diverse images (different states, different biomass levels)
    sample_indices = []

    # Get one from each state
    for state in merged_df['State'].unique():
        state_df = merged_df[merged_df['State'] == state]
        # Get low, medium, high biomass samples
        sorted_df = state_df.sort_values('Dry_Total_g')
        if len(sorted_df) >= 3:
            sample_indices.extend([
                sorted_df.index[0],  # Low biomass
                sorted_df.index[len(sorted_df)//2],  # Medium
                sorted_df.index[-1]  # High biomass
            ])
        else:
            sample_indices.extend(sorted_df.index.tolist())

    # Limit to 12 samples for visualization
    sample_indices = sample_indices[:12]

    print(f"\nVisualizing {len(sample_indices)} sample images...")

    for idx in sample_indices:
        row = merged_df.iloc[idx]
        img_path = row['image_path']
        state = row['State']
        species = row['Species']
        total = row['Dry_Total_g']
        green = row['Dry_Green_g']
        dead = row['Dry_Dead_g']
        clover = row['Dry_Clover_g']

        print(f"\n{'='*60}")
        print(f"Image: {img_path}")
        print(f"State: {state}, Species: {species}")
        print(f"Biomass: Total={total:.1f}g, Green={green:.1f}g, Dead={dead:.1f}g, Clover={clover:.1f}g")

        # Load original image
        full_path = DATA_DIR / img_path
        img_original = cv2.imread(str(full_path))
        img_original = cv2.cvtColor(img_original, cv2.COLOR_BGR2RGB)
        original_h, original_w = img_original.shape[:2]
        print(f"Original size: {original_w}x{original_h}")

        # Create figure for this image
        fig, axes = plt.subplots(len(RESOLUTIONS), 6, figsize=(24, 4*len(RESOLUTIONS)))
        if len(RESOLUTIONS) == 1:
            axes = axes.reshape(1, -1)

        for res_idx, res in enumerate(RESOLUTIONS):
            print(f"\n  Resolution: {res}x{res}")

            # Resize image
            img_resized = cv2.resize(img_original, (res, res))

            # Get masks
            masks_dict, encoder_feat = get_sam3_masks_and_features(img_resized, res)

            # Plot original
            axes[res_idx, 0].imshow(img_resized)
            axes[res_idx, 0].set_title(f'Original ({res}px)')
            axes[res_idx, 0].axis('off')

            # Plot each mask
            for i, (category, data) in enumerate(masks_dict.items()):
                mask = data['mask']
                num_inst = data['num_instances']
                coverage = mask.mean() * 100

                print(f"    {category}: {num_inst} instances, {coverage:.1f}% coverage")

                # Overlay mask on image
                overlay = img_resized.copy()
                colors = {
                    'grass': [0, 255, 0],      # Green
                    'clover': [255, 0, 255],   # Magenta
                    'dead': [139, 69, 19],     # Brown
                    'plant': [0, 255, 255]     # Cyan
                }
                color = colors[category]

                # Create colored overlay
                mask_3ch = np.stack([mask]*3, axis=-1)
                colored_mask = np.zeros_like(img_resized, dtype=np.float32)
                colored_mask[:,:,0] = mask * color[0]
                colored_mask[:,:,1] = mask * color[1]
                colored_mask[:,:,2] = mask * color[2]

                # Blend
                alpha = 0.5
                blended = (1 - alpha * mask_3ch) * img_resized + alpha * colored_mask
                blended = np.clip(blended, 0, 255).astype(np.uint8)

                axes[res_idx, i+1].imshow(blended)
                axes[res_idx, i+1].set_title(f'{category}\n{num_inst} inst, {coverage:.1f}%')
                axes[res_idx, i+1].axis('off')

            # Plot combined mask
            combined = np.zeros((res, res, 3), dtype=np.float32)
            combined[:,:,0] = masks_dict['dead']['mask'] * 0.5  # Red for dead
            combined[:,:,1] = masks_dict['grass']['mask'] * 0.5 + masks_dict['clover']['mask'] * 0.5  # Green
            combined[:,:,2] = masks_dict['clover']['mask'] * 0.5  # Blue for clover

            combined_overlay = img_resized * 0.5 + combined * 255 * 0.5
            combined_overlay = np.clip(combined_overlay, 0, 255).astype(np.uint8)

            axes[res_idx, 5].imshow(combined_overlay)
            axes[res_idx, 5].set_title('Combined')
            axes[res_idx, 5].axis('off')

        plt.suptitle(f'{state} - {species}\nTotal={total:.1f}g, Green={green:.1f}g, Dead={dead:.1f}g, Clover={clover:.1f}g',
                     fontsize=14)
        plt.tight_layout()

        # Save figure
        safe_name = img_path.replace('/', '_').replace('.jpg', '')
        save_path = OUTPUT_DIR / f"masks_{safe_name}.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Saved: {save_path}")

    # Create summary statistics
    print("\n" + "="*60)
    print("SUMMARY: Mask Coverage Statistics")
    print("="*60)

    # Sample more images for statistics
    stats_sample = merged_df.sample(min(50, len(merged_df)), random_state=42)

    coverage_stats = {cat: [] for cat in CONCEPT_PROMPTS.keys()}

    for idx, row in stats_sample.iterrows():
        img_path = row['image_path']
        full_path = DATA_DIR / img_path
        img = cv2.imread(str(full_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (384, 384))

        masks_dict, _ = get_sam3_masks_and_features(img, 384)

        for cat in CONCEPT_PROMPTS.keys():
            coverage_stats[cat].append(masks_dict[cat]['mask'].mean() * 100)

    print("\nMask Coverage at 384px (% of image):")
    for cat in CONCEPT_PROMPTS.keys():
        coverages = coverage_stats[cat]
        print(f"  {cat}: mean={np.mean(coverages):.1f}%, std={np.std(coverages):.1f}%, min={np.min(coverages):.1f}%, max={np.max(coverages):.1f}%")

    vol.commit()

    return {
        'output_dir': str(OUTPUT_DIR),
        'num_visualized': len(sample_indices),
        'coverage_stats': {k: {'mean': np.mean(v), 'std': np.std(v)} for k, v in coverage_stats.items()}
    }


if __name__ == "__main__":
    with app.run():
        result = visualize_masks.remote()
        print(f"\nResult: {result}")
