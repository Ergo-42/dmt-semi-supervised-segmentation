import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data import CLASSES, NUM_CLASSES


@torch.no_grad()
def evaluate(model, ds, device="cuda"):
    """mIoU, pixel accuracy and per-class IoU on a FloodNet dataset (built with val_tf).

    Standard protocol: one confusion matrix over ALL pixels of the set, IoU per class from it
    (TP / (TP + FP + FN)), then the mean over classes. Classes absent from both prediction and
    ground truth are left out of the mean.
    """
    model.eval()
    conf = torch.zeros(NUM_CLASSES * NUM_CLASSES, dtype=torch.long, device=device)
    for x, y in tqdm(DataLoader(ds, batch_size=1, num_workers=4), desc="eval", leave=False):
        with torch.autocast(device, dtype=torch.bfloat16):
            pred = model(x.to(device)).float().argmax(1)
        conf += torch.bincount(y.to(device).flatten() * NUM_CLASSES + pred.flatten(), minlength=NUM_CLASSES ** 2)
    conf = conf.view(NUM_CLASSES, NUM_CLASSES).double()          # rows: ground truth, columns: prediction
    tp = conf.diag()
    union = conf.sum(0) + conf.sum(1) - tp
    iou = tp / union                                             # nan for classes absent from both
    return {
        "mIoU": iou.nanmean().item(),
        "pixAcc": (tp.sum() / conf.sum()).item(),
        **{f"IoU_{c}": v for c, v in zip(CLASSES, iou.tolist())},
    }
