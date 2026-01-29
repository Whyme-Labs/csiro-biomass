"""
Download DINOv2 Weights (timm version) on Modal
================================================
Downloads timm-compatible DINOv2 weights for offline use.
"""
import modal

app = modal.App("dinov2-timm-download")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.0", "torchvision", extra_options="--index-url https://download.pytorch.org/whl/cu121")
    .pip_install("timm>=1.0.0")
)

vol = modal.Volume.from_name("biomass-data", create_if_missing=True)


@app.function(
    image=image,
    gpu="T4",
    timeout=600,
    volumes={"/data": vol}
)
def download_dinov2_timm_weights():
    """Download DINOv2 weights via timm."""
    import torch
    import timm
    from pathlib import Path

    OUTPUT_DIR = Path("/data/dinov2_timm_weights")
    OUTPUT_DIR.mkdir(exist_ok=True)

    print("Loading DINOv2 ViT-B/14 with registers via timm...")

    # Load model with pretrained weights
    model = timm.create_model('vit_base_patch14_reg4_dinov2.lvd142m', pretrained=True, num_classes=0)
    model.eval()

    # Save state dict
    output_path = OUTPUT_DIR / "dinov2_vitb14_timm.pth"
    torch.save(model.state_dict(), output_path)
    print(f"Saved weights to {output_path}")

    # Also test embedding extraction
    print("\nTesting embedding extraction...")
    dummy_input = torch.randn(1, 3, 518, 518)
    with torch.no_grad():
        embedding = model(dummy_input)
    print(f"Embedding shape: {embedding.shape}")

    vol.commit()

    print("\nDone! Files saved to /data/dinov2_timm_weights/")
    return {"weights_path": str(output_path), "embedding_shape": list(embedding.shape)}


@app.local_entrypoint()
def main():
    result = download_dinov2_timm_weights.remote()
    print(f"Result: {result}")
