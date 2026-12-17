import random
from pathlib import Path


ROOT = Path(__file__).parent

TR = ROOT / "data/DUTS-TR"
OUT = ROOT / "splits"
OUT.mkdir(exist_ok=True)

names = sorted(p.stem for p in (TR / "DUTS-TR-Image").glob("*.jpg"))
masks = sorted(p.stem for p in (TR / "DUTS-TR-Mask").glob("*.png"))

assert names == masks, "images and masks don't match — check data/DUTS-TR"



random.Random(42).shuffle(names)

val, rest = names[:500], names[500:]
(OUT / "val.txt").write_text("\n".join(val))
(OUT / "labeled_full.txt").write_text("\n".join(rest))


for name, frac in {"1-32": 1/32, "1-16": 1/16, "1-8": 1/8, "1-4": 1/4, "1-2": 1/2}.items():
    n = round(len(rest) * frac)
    (OUT / f"labeled_{name}.txt").write_text("\n".join(rest[:n]))
    (OUT / f"unlabeled_{name}.txt").write_text("\n".join(rest[n:]))
    print(name, n, "labeled,", len(rest) - n, "unlabeled")