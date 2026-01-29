"""Download ConvNeXt-Base pretrained weights for Kaggle"""
import modal

app = modal.App("download-convnext-weights")
image = modal.Image.debian_slim(python_version="3.11").pip_install("torch", "timm")
vol = modal.Volume.from_name("biomass-data", create_if_missing=True)


@app.function(image=image, timeout=600, volumes={"/data": vol})
def download_weights():
    import timm
    import torch
    from pathlib import Path

    # Download ConvNeXt-Base weights
    print("Downloading ConvNeXt-Base weights...")
    model = timm.create_model("convnext_base.fb_in22k_ft_in1k", pretrained=True)

    # Save weights
    save_path = Path("/data/convnext_base_fb_in22k_ft_in1k.pth")
    torch.save(model.state_dict(), save_path)

    # Get file size
    size_mb = save_path.stat().st_size / 1024 / 1024
    print(f"Saved to {save_path}")
    print(f"File size: {size_mb:.1f} MB")

    return str(save_path), size_mb


@app.local_entrypoint()
def main():
    path, size = download_weights.remote()
    print(f"\nWeights saved to Modal volume: {path}")
    print(f"Size: {size:.1f} MB")
    print("\nNow download from Modal volume to local...")
