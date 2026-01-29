"""Download DINOv2 weights and save to Modal volume."""
import modal

app = modal.App("download-dinov2-weights")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "timm")
)
vol = modal.Volume.from_name("biomass-data", create_if_missing=True)

@app.function(image=image, gpu="T4", timeout=600, volumes={"/data": vol})
def download_weights():
    import timm
    import torch
    from pathlib import Path

    DATA_DIR = Path("/data")

    print("Downloading DINOv2-Base model...")
    model = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True, num_classes=0)

    print("Saving model weights...")
    weights_path = DATA_DIR / "dinov2_base_weights.pth"
    torch.save(model.state_dict(), weights_path)

    import os
    size_mb = os.path.getsize(weights_path) / 1024 / 1024
    print(f"Saved to: {weights_path}")
    print(f"File size: {size_mb:.1f} MB")

    vol.commit()
    return {"path": str(weights_path), "size_mb": size_mb}

if __name__ == "__main__":
    with app.run():
        result = download_weights.remote()
        print(f"\nResult: {result}")
