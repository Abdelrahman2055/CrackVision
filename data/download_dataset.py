"""Download Concrete400 from Zenodo, verify its checksum and extract the segmentation part.

Run: python data/download_dataset.py            (downloads 332 MB)
     python data/download_dataset.py --zip X    (uses an archive you already have)
"""
import argparse
import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path

URL = "https://zenodo.org/api/records/21193945/files/Concrete400.zip/content"
MD5 = "39c0943e512c47c58ba0c27d2fe8d023"
RAW = Path(__file__).resolve().parent / "raw"


def checksum(path):
    """Return the MD5 of a file."""
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    """Fetch, verify and extract the dataset; do nothing if it is already there."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", type=Path, help="existing Concrete400.zip")
    args = parser.parse_args()
    images, masks = RAW / "Segmentation" / "Image", RAW / "Segmentation" / "Masks"
    if len(list(images.glob("*.jpg"))) == len(list(masks.glob("*.jpg"))) == 379:
        print("Dataset already present:", images.parent)
        return
    RAW.mkdir(parents=True, exist_ok=True)
    archive = args.zip or RAW / "Concrete400.zip"
    if not archive.exists():
        print("Downloading Concrete400.zip (332 MB) from Zenodo ...")
        partial = archive.with_suffix(".part")
        with urllib.request.urlopen(URL) as source, open(partial, "wb") as target:
            shutil.copyfileobj(source, target, 1 << 20)
        partial.replace(archive)
    if checksum(archive) != MD5:
        raise SystemExit(f"Checksum mismatch: delete {archive} and run this again")
    with zipfile.ZipFile(archive) as z:
        z.extractall(RAW, [n for n in z.namelist() if n.startswith("Segmentation/")])
    counts = [len(list(folder.glob("*.jpg"))) for folder in (images, masks)]
    print("Checksum verified. Images and masks:", counts)
    if counts != [379, 379]:
        raise SystemExit("Expected 379 images and 379 masks")
    if args.zip is None:
        archive.unlink()


if __name__ == "__main__":
    main()
