"""
Run SAM3 Diagnostics on Modal
"""
import modal

app = modal.App("sam3-diagnostics")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1-mesa-glx", "libglib2.0-0", "git")
    .pip_install(
        "torch==2.5.0", "torchvision",
        extra_options="--index-url https://download.pytorch.org/whl/cu121"
    )
    .pip_install(
        "opencv-python-headless", "pandas", "numpy<2", "tqdm", "safetensors"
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
def run_diagnostics(n_samples: int = 100):
    """Run mask quality diagnostics."""
    import torch
    import numpy as np
    import pandas as pd
    import cv2
    from pathlib import Path
    from tqdm import tqdm
    from PIL import Image
    from collections import defaultdict
    from transformers import Sam3Processor, Sam3Model

    DATA_DIR = Path("/data")
    SAM3_WEIGHTS = DATA_DIR / "sam3_weights"
    DEVICE = "cuda"
    IMAGE_SIZE = 384

    CONCEPT_PROMPTS = {
        "grass": "green grass",
        "clover": "clover plant",
        "dead": "dead brown vegetation",
        "plant": "plant vegetation"
    }

    print("="*60)
    print("A1: SAM3 Mask Quality Diagnostics")
    print("="*60)

    # Load SAM3
    print("Loading SAM3...")
    sam3_model = Sam3Model.from_pretrained(str(SAM3_WEIGHTS)).to(DEVICE)
    sam3_processor = Sam3Processor.from_pretrained(str(SAM3_WEIGHTS))
    sam3_model.eval()
    print("SAM3 loaded!")

    # Load training data
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    unique_images = train_df["image_path"].unique().tolist()

    # Sample if too many
    if len(unique_images) > n_samples:
        np.random.seed(42)
        unique_images = list(np.random.choice(unique_images, n_samples, replace=False))

    print(f"Checking {len(unique_images)} images...")

    # Track diagnostics
    all_diagnostics = defaultdict(list)
    errors_by_category = defaultdict(list)

    for img_path in tqdm(unique_images):
        full_path = DATA_DIR / img_path
        img = cv2.imread(str(full_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))
        pil_image = Image.fromarray(img)

        for category, prompt in CONCEPT_PROMPTS.items():
            try:
                inputs = sam3_processor(images=pil_image, text=prompt, return_tensors="pt").to(DEVICE)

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

                area = float(combined_mask.mean())
                is_empty = area < 1e-4

                all_diagnostics[category].append({
                    'area': area,
                    'num_instances': num_instances,
                    'is_empty': is_empty,
                    'error': None
                })

            except Exception as e:
                all_diagnostics[category].append({
                    'area': 0.0,
                    'num_instances': 0,
                    'is_empty': True,
                    'error': str(e)
                })
                errors_by_category[category].append(str(e))

        # Clear cache periodically
        if len(all_diagnostics['grass']) % 20 == 0:
            torch.cuda.empty_cache()

    # Print results
    print("\n" + "="*60)
    print("MASK QUALITY RESULTS")
    print("="*60)

    results_summary = {}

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

        results_summary[category] = {
            'empty_rate': empty_rate,
            'error_rate': error_rate,
            'avg_area': avg_area,
            'avg_instances': avg_instances
        }

        if empty_rate > 2:
            print(f"  ⚠️  WARNING: High empty mask rate!")
        if error_rate > 0:
            print(f"  ⚠️  WARNING: Errors occurring!")
            unique_errors = list(set(errors_by_category[category]))[:3]
            for err in unique_errors:
                print(f"      Error: {err[:100]}")

    # Overall assessment
    print("\n" + "="*60)
    print("OVERALL ASSESSMENT")
    print("="*60)

    max_empty = max(r['empty_rate'] for r in results_summary.values())
    max_error = max(r['error_rate'] for r in results_summary.values())

    if max_empty > 5:
        print("❌ FAIL: Empty mask rate too high (>5%)")
        print("   Action: Fix SAM3 stability before training")
    elif max_empty > 2:
        print("⚠️  WARNING: Empty mask rate elevated (>2%)")
        print("   Action: Consider fallback strategy for empty masks")
    else:
        print("✓ PASS: Empty mask rates acceptable (<2%)")

    if max_error > 0:
        print(f"⚠️  WARNING: Errors occurred ({max_error:.1f}% rate)")
    else:
        print("✓ PASS: No errors during mask generation")

    return results_summary


@app.local_entrypoint()
def main(n_samples: int = 100):
    results = run_diagnostics.remote(n_samples)
    print("\nDiagnostics complete!")
