import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import tv_tensors
from torchvision.io import decode_image, ImageReadMode
from tqdm import tqdm
from py_sod_metrics import MAE, Smeasure, Emeasure, FmeasureV2, FmeasureHandler

from data import val_tf



class _EvalSet(Dataset):
    """Model input at `size`, ground truth at ORIGINAL resolution (standard SOD protocol)."""

    def __init__(self, ds, size):
        self.ds, self.tf = ds, val_tf(size)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        name = self.ds.names[i]
        img = tv_tensors.Image(decode_image(str(self.ds.img_dir / f"{name}.jpg"), mode=ImageReadMode.RGB))
        gt = decode_image(str(self.ds.mask_dir / f"{name}.png"), mode=ImageReadMode.GRAY)[0]
        return self.tf(img), gt


@torch.no_grad()
def evaluate(model, ds, size=352, device="cuda"):
    """Returns MAE, S-measure, max-F, mean-E, Dice, IoU on a DUTS dataset (its split decides which images)."""
    model.eval()
    loader = DataLoader(_EvalSet(ds, size), batch_size=1, num_workers=4)  # bs=1: images differ in size
    mae, sm, em = MAE(), Smeasure(), Emeasure()
    fm = FmeasureV2(metric_handlers={"fm": FmeasureHandler(with_dynamic=True, with_adaptive=False, beta=0.3)})
    dices, ious = [], []

    for x, gt in tqdm(loader, desc="eval", leave=False):
        with torch.autocast(device, dtype=torch.float16):
            logits = model(x.to(device))
        prob = logits.float().softmax(1)[:, 1:]                                   # [1,1,352,352]
        prob = F.interpolate(prob, size=gt.shape[-2:], mode="bilinear")[0, 0]     # back to original size

        pred_u8 = (prob * 255).round().byte().cpu().numpy()
        gt_u8 = gt[0].numpy()
        for m in (mae, sm, em, fm):
            m.step(pred=pred_u8, gt=gt_u8)

        p, t = prob.cpu() > 0.5, gt[0] > 127
        inter, total = (p & t).sum().item(), p.sum().item() + t.sum().item()
        dices.append(2 * inter / total if total else 1.0)
        ious.append(inter / (total - inter) if total else 1.0)

    return {
        "MAE": mae.get_results()["mae"],
        "S": sm.get_results()["sm"],
        "maxF": fm.get_results()["fm"]["dynamic"].max(),
        "meanE": em.get_results()["em"]["curve"].mean(),
        "Dice": float(np.mean(dices)),
        "IoU": float(np.mean(ious)),
    }