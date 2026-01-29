"""
Test Different SAM3 Prompts for Vegetation Detection
=====================================================
Based on SAM3 best practices: use short noun phrases with attributes.
"""
import modal

app = modal.App("test-sam3-prompts")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1-mesa-glx", "libglib2.0-0", "git")
    .pip_install(
        "torch==2.5.0", "torchvision",
        extra_options="--index-url https://download.pytorch.org/whl/cu121"
    )
    .pip_install(
        "opencv-python-headless", "pandas", "numpy<2",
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
def test_prompts():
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
    OUTPUT_DIR = DATA_DIR / "sam3_prompt_tests"
    OUTPUT_DIR.mkdir(exist_ok=True)

    DEVICE = "cuda"

    # Load SAM3
    print("Loading SAM 3 model...")
    from transformers import Sam3Processor, Sam3Model

    sam3_model = Sam3Model.from_pretrained(str(SAM3_WEIGHTS)).to(DEVICE)
    sam3_processor = Sam3Processor.from_pretrained(str(SAM3_WEIGHTS))
    sam3_model.eval()
    print("SAM 3 loaded!")

    # Test different prompts - following SAM3 best practices
    # Use SHORT NOUN PHRASES with attributes
    PROMPT_GROUPS = {
        "clover": [
            # Original (bad)
            "clover plant",
            # Better - short noun phrases
            "clover",
            "clover leaf",
            "clover leaves",
            "white clover",
            "trifoliate leaf",
            "three-leaf clover",
            "small round leaves",
        ],
        "dead_vegetation": [
            # Original (bad)
            "dead brown vegetation",
            # Better - short noun phrases
            "dead grass",
            "dry grass",
            "brown grass",
            "straw",
            "hay",
            "dried plant",
            "dead plant",
            "brown leaves",
            "withered grass",
        ],
        "grass": [
            # Original
            "green grass",
            # Variations
            "grass",
            "grass blades",
            "lawn",
            "pasture grass",
            "ryegrass",
            "fescue",
        ],
        "vegetation": [
            "plant",
            "vegetation",
            "foliage",
            "greenery",
            "leaves",
        ]
    }

    # Different thresholds to test
    THRESHOLDS = [0.1, 0.3, 0.5]

    def test_prompt(image_np, prompt, threshold=0.3, mask_threshold=0.5):
        """Test a single prompt and return results."""
        pil_image = Image.fromarray(image_np)
        h, w = image_np.shape[:2]

        try:
            inputs = sam3_processor(images=pil_image, text=prompt, return_tensors="pt").to(DEVICE)

            with torch.no_grad():
                outputs = sam3_model(**inputs)

            results = sam3_processor.post_process_instance_segmentation(
                outputs,
                threshold=threshold,
                mask_threshold=mask_threshold,
                target_sizes=[(h, w)]
            )[0]

            if len(results["masks"]) > 0:
                combined_mask = results["masks"].any(dim=0).float().cpu().numpy()
                num_instances = len(results["masks"])
                scores = [s.item() for s in results.get("scores", [])]
            else:
                combined_mask = np.zeros((h, w), dtype=np.float32)
                num_instances = 0
                scores = []

            return {
                'mask': combined_mask,
                'num_instances': num_instances,
                'coverage': combined_mask.mean() * 100,
                'scores': scores
            }

        except Exception as e:
            print(f"Error with prompt '{prompt}': {e}")
            return {
                'mask': np.zeros((h, w), dtype=np.float32),
                'num_instances': 0,
                'coverage': 0.0,
                'scores': []
            }

    # Load sample images with known vegetation composition
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    pivot_df = train_df.pivot_table(
        index=["image_path"], columns="target_name", values="target"
    ).reset_index()
    images_df = train_df.drop_duplicates('image_path')[['image_path', 'State', 'Species']].reset_index(drop=True)
    merged_df = pd.merge(images_df, pivot_df, on='image_path')

    # Select test images - one with high clover, one with high dead, one mixed
    test_cases = []

    # High clover image
    high_clover = merged_df[merged_df['Dry_Clover_g'] > 50].sample(1, random_state=42)
    if len(high_clover) > 0:
        test_cases.append(('high_clover', high_clover.iloc[0]))

    # High dead image
    high_dead = merged_df[merged_df['Dry_Dead_g'] > 30].sample(1, random_state=42)
    if len(high_dead) > 0:
        test_cases.append(('high_dead', high_dead.iloc[0]))

    # Mixed vegetation
    mixed = merged_df[(merged_df['Dry_Green_g'] > 20) &
                      (merged_df['Dry_Dead_g'] > 10) &
                      (merged_df['Dry_Clover_g'] > 5)].sample(1, random_state=42)
    if len(mixed) > 0:
        test_cases.append(('mixed', mixed.iloc[0]))

    # Low vegetation (sparse)
    sparse = merged_df[merged_df['Dry_Total_g'] < 10].sample(1, random_state=42)
    if len(sparse) > 0:
        test_cases.append(('sparse', sparse.iloc[0]))

    print(f"\nTesting {len(test_cases)} images...")

    IMAGE_SIZE = 512  # Higher resolution for better detection

    all_results = []

    for case_name, row in test_cases:
        img_path = row['image_path']
        print(f"\n{'='*60}")
        print(f"Testing: {case_name}")
        print(f"Image: {img_path}")
        print(f"State: {row['State']}, Species: {row['Species']}")
        print(f"Ground truth: Green={row['Dry_Green_g']:.1f}g, Dead={row['Dry_Dead_g']:.1f}g, Clover={row['Dry_Clover_g']:.1f}g")

        # Load image
        full_path = DATA_DIR / img_path
        img = cv2.imread(str(full_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

        case_results = {
            'case': case_name,
            'image': img_path,
            'ground_truth': {
                'green': row['Dry_Green_g'],
                'dead': row['Dry_Dead_g'],
                'clover': row['Dry_Clover_g'],
                'total': row['Dry_Total_g']
            },
            'prompts': {}
        }

        # Test all prompts
        for group_name, prompts in PROMPT_GROUPS.items():
            print(f"\n  {group_name.upper()} prompts:")
            case_results['prompts'][group_name] = {}

            for prompt in prompts:
                # Test with default threshold
                result = test_prompt(img, prompt, threshold=0.3)
                print(f"    '{prompt}': {result['num_instances']} inst, {result['coverage']:.1f}% coverage")

                case_results['prompts'][group_name][prompt] = {
                    'instances': result['num_instances'],
                    'coverage': result['coverage'],
                    'scores': result['scores'][:5] if result['scores'] else []
                }

                # If no detection, try lower threshold
                if result['num_instances'] == 0:
                    result_low = test_prompt(img, prompt, threshold=0.1)
                    if result_low['num_instances'] > 0:
                        print(f"      (with threshold=0.1: {result_low['num_instances']} inst, {result_low['coverage']:.1f}%)")

        all_results.append(case_results)

        # Create visualization for this image
        fig, axes = plt.subplots(4, 5, figsize=(20, 16))

        # Original image in top-left
        axes[0, 0].imshow(img)
        axes[0, 0].set_title(f'Original\n{case_name}')
        axes[0, 0].axis('off')

        # Best prompts from each category
        best_prompts = [
            ('clover', 'clover'),
            ('clover', 'clover leaf'),
            ('clover', 'white clover'),
            ('clover', 'trifoliate leaf'),
            ('dead_vegetation', 'dead grass'),
            ('dead_vegetation', 'dry grass'),
            ('dead_vegetation', 'brown grass'),
            ('dead_vegetation', 'straw'),
            ('grass', 'grass'),
            ('grass', 'grass blades'),
            ('grass', 'pasture grass'),
            ('vegetation', 'plant'),
            ('vegetation', 'vegetation'),
            ('vegetation', 'leaves'),
            ('vegetation', 'foliage'),
        ]

        colors = {
            'clover': [255, 0, 255],      # Magenta
            'dead_vegetation': [139, 69, 19],  # Brown
            'grass': [0, 255, 0],         # Green
            'vegetation': [0, 255, 255]   # Cyan
        }

        for idx, (group, prompt) in enumerate(best_prompts):
            row_idx = (idx + 1) // 5
            col_idx = (idx + 1) % 5

            result = test_prompt(img, prompt, threshold=0.3)
            mask = result['mask']

            # Create overlay
            overlay = img.copy().astype(np.float32)
            color = colors[group]
            mask_3ch = np.stack([mask]*3, axis=-1)
            colored_mask = np.zeros_like(img, dtype=np.float32)
            colored_mask[:,:,0] = mask * color[0]
            colored_mask[:,:,1] = mask * color[1]
            colored_mask[:,:,2] = mask * color[2]

            alpha = 0.5
            blended = (1 - alpha * mask_3ch) * overlay + alpha * colored_mask
            blended = np.clip(blended, 0, 255).astype(np.uint8)

            axes[row_idx, col_idx].imshow(blended)
            axes[row_idx, col_idx].set_title(f'"{prompt}"\n{result["num_instances"]} inst, {result["coverage"]:.1f}%', fontsize=9)
            axes[row_idx, col_idx].axis('off')

        plt.suptitle(f'{row["State"]} - {row["Species"]}\nGreen={row["Dry_Green_g"]:.1f}g, Dead={row["Dry_Dead_g"]:.1f}g, Clover={row["Dry_Clover_g"]:.1f}g', fontsize=14)
        plt.tight_layout()

        save_path = OUTPUT_DIR / f"prompts_{case_name}.png"
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"\n  Saved: {save_path}")

    # Summary
    print("\n" + "="*60)
    print("SUMMARY: Best Prompts for Each Category")
    print("="*60)

    for group_name in PROMPT_GROUPS.keys():
        print(f"\n{group_name.upper()}:")

        # Aggregate results across all test cases
        prompt_scores = {}
        for prompt in PROMPT_GROUPS[group_name]:
            total_coverage = 0
            total_instances = 0
            for case_result in all_results:
                if prompt in case_result['prompts'][group_name]:
                    total_coverage += case_result['prompts'][group_name][prompt]['coverage']
                    total_instances += case_result['prompts'][group_name][prompt]['instances']
            prompt_scores[prompt] = {
                'avg_coverage': total_coverage / len(all_results),
                'total_instances': total_instances
            }

        # Sort by coverage
        sorted_prompts = sorted(prompt_scores.items(), key=lambda x: x[1]['avg_coverage'], reverse=True)
        for prompt, scores in sorted_prompts[:5]:
            print(f"  '{prompt}': avg={scores['avg_coverage']:.1f}% coverage, {scores['total_instances']} total instances")

    vol.commit()

    return all_results


if __name__ == "__main__":
    with app.run():
        results = test_prompts.remote()
        print(f"\nDone!")
