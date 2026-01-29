"""
Download DINOv2 Weights on Modal
================================
Downloads DINOv2 weights and saves them to the volume for Kaggle upload.
"""
import modal

app = modal.App("dinov2-weights-download")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.0", "torchvision", extra_options="--index-url https://download.pytorch.org/whl/cu121")
)

vol = modal.Volume.from_name("biomass-data", create_if_missing=True)


@app.function(
    image=image,
    gpu="T4",
    timeout=600,
    volumes={"/data": vol}
)
def download_dinov2_weights():
    """Download DINOv2 weights."""
    import torch
    from pathlib import Path
    import shutil

    OUTPUT_DIR = Path("/data/dinov2_weights")
    OUTPUT_DIR.mkdir(exist_ok=True)

    print("Downloading DINOv2 ViT-B/14 with registers...")

    # Load model which downloads weights
    model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14_reg')

    # Get the cached weights path
    cache_dir = Path.home() / ".cache/torch/hub/checkpoints"
    weights_file = cache_dir / "dinov2_vitb14_reg4_pretrain.pth"

    if weights_file.exists():
        # Copy weights to output directory
        output_path = OUTPUT_DIR / "dinov2_vitb14_reg4_pretrain.pth"
        shutil.copy(weights_file, output_path)
        print(f"Saved weights to {output_path}")

        # Also copy the hub code
        hub_dir = Path.home() / ".cache/torch/hub/facebookresearch_dinov2_main"
        if hub_dir.exists():
            output_hub = OUTPUT_DIR / "dinov2_hub"
            if output_hub.exists():
                shutil.rmtree(output_hub)
            shutil.copytree(hub_dir, output_hub)
            print(f"Saved hub code to {output_hub}")

    vol.commit()

    print("\nDone! Files saved to /data/dinov2_weights/")
    return {"weights_path": str(OUTPUT_DIR)}


@app.local_entrypoint()
def main():
    result = download_dinov2_weights.remote()
    print(f"Result: {result}")
