from pathlib import Path
import torch
from torch.utils.data import Dataset
from torchvision import tv_tensors
from torchvision.io import decode_image, ImageReadMode
from torchvision.transforms import v2 as T



ROOT = Path(__file__).parent
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
# converts only the image (uint8 0-255 → float 0-1); masks keep the dtype they were created with
TO_FLOAT = T.ToDtype({tv_tensors.Image: torch.float32, "others": None}, scale=True)



def strong_aug():
    """Photometric changes for the student's view of pseudo-labeled images (DMT extension, not in the paper).
    They change the image only; masks pass through untouched."""
    return [
        T.RandomApply([T.ColorJitter(0.5, 0.5, 0.5, 0.25)], p=0.8),
        T.RandomGrayscale(p=0.2),
        T.RandomApply([T.GaussianBlur(kernel_size=23, sigma=(0.1, 2.0))], p=0.5),
    ]


def train_tf(size=352, strong=False):
    return T.Compose([
        T.RandomResizedCrop(size, scale=(0.5, 1.0)),
        T.RandomHorizontalFlip(),
        *(strong_aug() if strong else []),
        TO_FLOAT,
        T.Normalize(MEAN, STD),
    ])



def val_tf(size=352):
    return T.Compose([
        T.Resize((size, size)),    
        TO_FLOAT,
        T.Normalize(MEAN, STD),
    ])


class DUTS(Dataset):
    """split='labeled_1-8' etc. reads splits/<split>.txt; split=None uses every image (for DUTS-TE)."""

    def __init__(self, split, subset="DUTS-TR", tf=None, with_mask=True):
        d = ROOT / "data" / subset
        self.img_dir, self.mask_dir = d / f"{subset}-Image", d / f"{subset}-Mask"
        if split:
            self.names = (ROOT / "splits" / f"{split}.txt").read_text().split()
        else:
            self.names = sorted(p.stem for p in self.img_dir.glob("*.jpg"))
        self.tf, self.with_mask = tf, with_mask

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        name = self.names[i]
        img = tv_tensors.Image(decode_image(str(self.img_dir / f"{name}.jpg"), mode=ImageReadMode.RGB))
        if not self.with_mask:
            return self.tf(img)
        m = decode_image(str(self.mask_dir / f"{name}.png"), mode=ImageReadMode.GRAY)[0]
        mask = tv_tensors.Mask((m > 127).long())      # class indices 0/1, int64 as cross_entropy expects
        return self.tf(img, mask)