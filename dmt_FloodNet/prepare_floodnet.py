"""One-time preparation of FloodNet-Supervised_v1.0 (github.com/BinaLab/FloodNet-Supervised_v1.0, Dropbox link
in its README, license CDLA-Permissive-1.0). Extract the download anywhere under data/raw/, then run:

    python prepare_floodnet.py

It finds every image (.jpg) and its mask (.png with the same id, e.g. 6651.jpg + 6651_lab.png), takes the split
(train / val / test) from the folder names, resizes to 1024x768 (masks with nearest neighbour, so class indices
stay intact) and writes data/floodnet/<split>/{images,masks}/<id>.jpg|.png.
The originals are 4000x3000: far too large to decode on the fly for every training crop.
It also checks that the masks hold class indices 0-9 and prints the class distribution.
"""
import re
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

from data import CLASSES

ROOT = Path(__file__).parent
RAW, OUT = ROOT / "data" / "raw", ROOT / "data" / "floodnet"
SIZE = (1024, 768)          # (width, height); portrait images get (768, 1024). Both divisible by 32.


def split_of(path):
    """train / val / test from the closest folder name that contains one of them (e.g. 'train-org-img')."""
    for part in reversed(path.relative_to(RAW).parts[:-1]):
        for split in ("train", "val", "test"):
            if split in part.lower():
                return split
    return None


def image_id(path):
    return re.sub(r"_lab(el)?$", "", path.stem)            # 6651_lab -> 6651


def convert(job):
    split, name, img_path, mask_path = job
    img, mask = Image.open(img_path).convert("RGB"), Image.open(mask_path)
    if mask.mode not in ("L", "P"):
        return name, f"mask mode {mask.mode} (expected a single-channel index image)", None
    if img.size != mask.size:
        return name, f"image {img.size} and mask {mask.size} differ in size", None
    size = SIZE if img.width >= img.height else SIZE[::-1]
    img.resize(size, Image.BILINEAR).save(OUT / split / "images" / f"{name}.jpg", quality=95)
    m = np.array(mask.resize(size, Image.NEAREST), dtype=np.uint8)
    Image.fromarray(m).save(OUT / split / "masks" / f"{name}.png")
    return name, None, np.bincount(m.ravel(), minlength=256)              # pixels per mask value


def main():
    images = {(split_of(p), image_id(p)): p for p in RAW.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg")}
    masks = {(split_of(p), image_id(p)): p for p in RAW.rglob("*.png")}
    jobs = [(s, n, p, masks[(s, n)]) for (s, n), p in sorted(images.items()) if s and (s, n) in masks]
    for split in ("train", "val", "test"):
        n_img = sum(s == split for s, _ in images)
        n_ok = sum(j[0] == split for j in jobs)
        print(f"{split}: {n_img} images, {n_ok} with a mask")
        (OUT / split / "images").mkdir(parents=True, exist_ok=True)
        (OUT / split / "masks").mkdir(parents=True, exist_ok=True)
    if not jobs:
        raise SystemExit(f"no image/mask pairs found under {RAW}: extract the download there")

    pixels = np.zeros(256, dtype=np.int64)
    with Pool(8) as pool:
        for name, error, counts in pool.imap_unordered(convert, jobs, chunksize=4):
            if error:
                raise SystemExit(f"{name}: {error}")
            pixels += counts

    print("\nmask values (class: share of all pixels):")
    for v in pixels.nonzero()[0]:
        print(f"  {v:3d} {CLASSES[v] if v < len(CLASSES) else '???':22s} {100 * pixels[v] / pixels.sum():6.2f}%")
    if pixels.nonzero()[0].max() >= len(CLASSES):
        raise SystemExit(f"masks contain values >= {len(CLASSES)}: the class indices are not 0-9, check before training")


if __name__ == "__main__":
    main()
