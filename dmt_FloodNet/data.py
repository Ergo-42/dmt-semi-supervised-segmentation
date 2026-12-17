"""FloodNet (fully labeled version): UAV images after Hurricane Harvey, 10 classes.
prepare_floodnet.py writes them at 1024x768 to data/floodnet/<train|val|test>/{images,masks}."""
from pathlib import Path

import torch
from torch.utils.data import Dataset
from torchvision import tv_tensors
from torchvision.io import decode_image, ImageReadMode
from torchvision.transforms import v2 as T

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "floodnet"
CLASSES = ["background", "building-flooded", "building-non-flooded", "road-flooded", "road-non-flooded",
           "water", "tree", "vehicle", "pool", "grass"]
NUM_CLASSES = len(CLASSES)
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
# converts only the image (uint8 0-255 -> float 0-1); masks keep the dtype they were created with
TO_FLOAT = T.ToDtype({tv_tensors.Image: torch.float32, "others": None}, scale=True)


def train_tf(size=352):
    """Random crop, resized to size x size. A 352 crop covers ~16% of a 1024x768 image at the evaluation scale,
    so crop areas of 4-63% mean scales of about 0.5x-2x. 352 is the largest crop for which DMT's 8 labeled +
    8 pseudo-labeled crops fit in 8 GB. Aerial images have no 'up': vertical flips are as valid as horizontal ones."""
    return T.Compose([
        T.RandomResizedCrop(size, scale=(0.04, 0.63)),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        TO_FLOAT,
        T.Normalize(MEAN, STD),
    ])


def val_tf():
    """The whole image at the prepared resolution (1024x768, divisible by 32 as both models need)."""
    return T.Compose([TO_FLOAT, T.Normalize(MEAN, STD)])


class FloodNet(Dataset):
    """split = a file in splits/: labeled_1-8, unlabeled_1-8, ..., val, test.
    val/test images come from the official val/test folders, all others from train."""

    def __init__(self, split, tf=None, with_mask=True):
        subset = split if split in ("val", "test") else "train"
        self.img_dir, self.mask_dir = DATA / subset / "images", DATA / subset / "masks"
        self.names = (ROOT / "splits" / f"{split}.txt").read_text().split()
        self.tf, self.with_mask = tf, with_mask

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        name = self.names[i]
        img = tv_tensors.Image(decode_image(str(self.img_dir / f"{name}.jpg"), mode=ImageReadMode.RGB))
        if not self.with_mask:
            return self.tf(img)
        m = decode_image(str(self.mask_dir / f"{name}.png"), mode=ImageReadMode.GRAY)[0]
        return self.tf(img, tv_tensors.Mask(m.long()))       # class indices 0-9, int64 as cross_entropy expects
