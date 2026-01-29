"""Download trained model weights from Modal volume."""
import modal

app = modal.App("download-weights")
volume = modal.Volume.from_name("biomass-data")


@app.local_entrypoint()
def main():
    import os

    # Create local weights directory
    os.makedirs("weights", exist_ok=True)

    # Download files from volume
    files_to_download = [
        "dual_encoder_best.pth",
        "convnextl_512_best.pth",
    ]

    for filename in files_to_download:
        print(f"Downloading {filename}...")
        try:
            for chunk in volume.read_file(filename):
                with open(f"weights/{filename}", "ab") as f:
                    f.write(chunk)
            print(f"  ✓ Saved to weights/{filename}")
        except Exception as e:
            print(f"  ✗ Error: {e}")

    print("\nDone!")
