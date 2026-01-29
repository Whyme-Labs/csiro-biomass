"""
Pre-compute SAM3 masks for all train and test images.
These masks will be uploaded to Kaggle as a dataset for inference.
"""
import modal

app = modal.App("precompute-sam3-masks")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1-mesa-glx", "libglib2.0-0", "git")
    .pip_install(
        "torch==2.5.0", "torchvision",
        extra_options="--index-url https://download.pytorch.org/whl/cu121"
    )
    .pip_install(
        "accelerate", "opencv-python-headless", "pandas", "numpy<2", "tqdm", "safetensors"
    )
    .run_commands(
        "pip install git+https://github.com/huggingface/transformers.git"
    )
)

vol = modal.Volume.from_name("biomass-data", create_if_missing=True)


@app.function(
    image=image,
    gpu="A100",
    timeout=21600,
    volumes={"/data": vol}
)
def precompute_masks():
    """Pre-compute SAM3 masks for all images."""
    import torch
    import cv2
    import pandas as pd
    import numpy as np
    from pathlib import Path
    from tqdm import tqdm
    from PIL import Image
    import pickle

    DATA_DIR = Path("/data")
    SAM3_WEIGHTS = DATA_DIR / "sam3_weights"
    OUTPUT_DIR = DATA_DIR / "sam3_masks"
    OUTPUT_DIR.mkdir(exist_ok=True)

    DEVICE = "cuda"
    IMAGE_SIZE = 384

    # Load SAM 3
    print("Loading SAM 3 model...")
    from transformers import Sam3Processor, Sam3Model

    model = Sam3Model.from_pretrained(str(SAM3_WEIGHTS)).to(DEVICE)
    processor = Sam3Processor.from_pretrained(str(SAM3_WEIGHTS))
    model.eval()
    print("SAM 3 loaded!")

    # Text prompts
    CONCEPT_PROMPTS = {
        "grass": "green grass",
        "clover": "clover plant",
        "dead": "dead brown vegetation"
    }

    def get_sam3_masks(image_np):
        """Get SAM 3 concept masks for an image."""
        pil_image = Image.fromarray(image_np)
        masks_dict = {}

        for category, prompt in CONCEPT_PROMPTS.items():
            try:
                inputs = processor(images=pil_image, text=prompt, return_tensors="pt").to(DEVICE)

                with torch.no_grad():
                    outputs = model(**inputs)

                results = processor.post_process_instance_segmentation(
                    outputs,
                    threshold=0.3,
                    mask_threshold=0.5,
                    target_sizes=inputs.get("original_sizes").tolist()
                )[0]

                if len(results["masks"]) > 0:
                    combined_mask = results["masks"].any(dim=0).float().cpu().numpy()
                else:
                    combined_mask = np.zeros((image_np.shape[0], image_np.shape[1]), dtype=np.float32)

                masks_dict[category] = combined_mask

            except Exception as e:
                print(f"Error with prompt '{prompt}': {e}")
                masks_dict[category] = np.zeros((image_np.shape[0], image_np.shape[1]), dtype=np.float32)

        return masks_dict

    # Process train images
    print("\n=== Processing TRAIN images ===")
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    train_images = train_df["image_path"].unique().tolist()
    print(f"Found {len(train_images)} unique train images")

    train_masks = {}
    for img_path in tqdm(train_images):
        full_path = DATA_DIR / img_path
        img = cv2.imread(str(full_path))
        if img is None:
            print(f"Failed to read: {img_path}")
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

        masks = get_sam3_masks(img_resized)

        # Store as uint8 to save space (0 or 255)
        train_masks[img_path] = {
            'grass': (masks['grass'] * 255).astype(np.uint8),
            'clover': (masks['clover'] * 255).astype(np.uint8),
            'dead': (masks['dead'] * 255).astype(np.uint8)
        }

    # Save train masks
    train_output = OUTPUT_DIR / "train_masks.pkl"
    with open(train_output, 'wb') as f:
        pickle.dump(train_masks, f)
    print(f"Saved train masks to {train_output}")

    # Process test images
    print("\n=== Processing TEST images ===")
    test_dir = DATA_DIR / "test"
    test_images = list(test_dir.glob("*.jpg")) + list(test_dir.glob("*.png"))
    print(f"Found {len(test_images)} test images")

    test_masks = {}
    for img_path in tqdm(test_images):
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"Failed to read: {img_path}")
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE))

        masks = get_sam3_masks(img_resized)

        # Use just filename as key
        key = img_path.name
        test_masks[key] = {
            'grass': (masks['grass'] * 255).astype(np.uint8),
            'clover': (masks['clover'] * 255).astype(np.uint8),
            'dead': (masks['dead'] * 255).astype(np.uint8)
        }

    # Save test masks
    test_output = OUTPUT_DIR / "test_masks.pkl"
    with open(test_output, 'wb') as f:
        pickle.dump(test_masks, f)
    print(f"Saved test masks to {test_output}")

    vol.commit()

    print("\n=== Summary ===")
    print(f"Train masks: {len(train_masks)} images")
    print(f"Test masks: {len(test_masks)} images")
    print(f"Output directory: {OUTPUT_DIR}")

    return {
        "train_count": len(train_masks),
        "test_count": len(test_masks),
        "output_dir": str(OUTPUT_DIR)
    }


if __name__ == "__main__":
    with app.run():
        result = precompute_masks.remote()
        print(f"\nResult: {result}")
