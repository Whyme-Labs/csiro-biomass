"""
Download GrassClover Dataset from Kaggle
=========================================
8000 synthetic images with pixel-wise segmentation labels.
Classes: grass, white clover, red clover, weeds, soil
"""
import subprocess
import os
from pathlib import Path

OUTPUT_DIR = Path("/tmp/grassclover")
OUTPUT_DIR.mkdir(exist_ok=True)

print("Downloading GrassClover dataset from Kaggle...")
print("Dataset: usharengaraju/grassclover-dataset (2.19 GB)")

# Download using kaggle CLI
result = subprocess.run(
    ["kaggle", "datasets", "download", "-d", "usharengaraju/grassclover-dataset", "-p", str(OUTPUT_DIR)],
    capture_output=True,
    text=True
)

print(result.stdout)
if result.returncode != 0:
    print(f"Error: {result.stderr}")
else:
    print("\nExtracting...")
    import zipfile
    zip_path = OUTPUT_DIR / "grassclover-dataset.zip"
    if zip_path.exists():
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(OUTPUT_DIR)
        print(f"Extracted to {OUTPUT_DIR}")

        # List contents
        for item in OUTPUT_DIR.iterdir():
            if item.is_dir():
                count = len(list(item.rglob("*")))
                print(f"  {item.name}/: {count} files")
            else:
                print(f"  {item.name}: {item.stat().st_size / 1024 / 1024:.1f} MB")
