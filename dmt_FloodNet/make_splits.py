"""Fixed, nested labeled/unlabeled splits of the official FloodNet train set (run once, after prepare_floodnet.py).
The official val set is used for model selection, the official test set only for the final numbers."""
import random

from data import DATA, ROOT

OUT = ROOT / "splits"
OUT.mkdir(exist_ok=True)

for subset in ("val", "test"):
    names = sorted(p.stem for p in (DATA / subset / "images").glob("*.jpg"))
    (OUT / f"{subset}.txt").write_text("\n".join(names))
    print(subset, len(names))

train = sorted(p.stem for p in (DATA / "train" / "images").glob("*.jpg"))
masks = sorted(p.stem for p in (DATA / "train" / "masks").glob("*.png"))
assert train == masks, "train images and masks don't match, rerun prepare_floodnet.py"

random.Random(42).shuffle(train)
(OUT / "labeled_full.txt").write_text("\n".join(train))
for name, frac in {"1-32": 1 / 32, "1-16": 1 / 16, "1-8": 1 / 8, "1-4": 1 / 4, "1-2": 1 / 2}.items():
    n = round(len(train) * frac)                         # prefixes of one shuffle -> nested splits
    (OUT / f"labeled_{name}.txt").write_text("\n".join(train[:n]))
    (OUT / f"unlabeled_{name}.txt").write_text("\n".join(train[n:]))
    print(name, n, "labeled,", len(train) - n, "unlabeled")
