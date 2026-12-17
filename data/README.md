# Dataset

Concrete400, CC BY 4.0, <https://doi.org/10.5281/zenodo.21193945>. The images are not stored in
git.

```bash
python data/download_dataset.py                        # downloads 332 MB
python data/download_dataset.py --zip Concrete400.zip  # uses a file you already have
```

The script verifies the MD5 checksum and extracts:

```text
data/raw/Segmentation/Image/   379 RGB JPEG images, 512 x 512
data/raw/Segmentation/Masks/   379 JPEG masks, crack where the value is above 127
```

Split: image_001 to image_303 for development, image_304 to image_379 for testing.
