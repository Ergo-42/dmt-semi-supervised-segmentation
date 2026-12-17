"""How good are the pseudo-labels DMT trains on? The unlabeled DUTS-TR images do have real masks
(DMT never sees them), so pseudo-label quality can be measured.

For a teacher -> student pair, at each top-alpha% curriculum step (all numbers are ERROR rates vs. the real mask):
  teacher err   error of the kept pseudo-labels
  student err   the student's own error on those same pixels (what it already gets right without DMT)
  DMT-wtd err   teacher error weighted by the DMT loss weights (what the student is actually pushed towards)
  disagree      % of kept pixels where student and teacher differ
  teacher right of those, % where the teacher is the one that's correct
  good drops    of the pixels DMT zeroes (disagree + student more confident), % where the teacher was wrong

    python check_pseudo.py --split 1-8 --teacher deeplabv3plus_r50 --student segformer_b2            # round-0 baselines
    python check_pseudo.py --split 1-8 --teacher deeplabv3plus_r50 --student segformer_b2 --round 2  # after DMT round 2
    python check_pseudo.py --split 1-8 --teacher deeplabv3plus_r50 --student segformer_b2 --strong   # student sees strong aug
"""
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import tv_tensors
from torchvision.io import decode_image, ImageReadMode
from torchvision.transforms import v2 as T
from tqdm import tqdm

from data import DUTS, strong_aug, val_tf
from dmt import ALPHAS, D_MAX, N_BINS, top_alpha_thresholds
from models import make_model

STATS = ["n", "t_ok", "s_ok", "dis", "dis_t_ok", "drop", "drop_t_wrong", "w", "w_ok"]


def checkpoint(name, other, split, rnd):
    """Round 0 = supervised baseline; round r = that model after DMT round r (in whichever pair run exists)."""
    if rnd == 0:
        return Path(f"runs/sup_{name}_labeled_{split}_s0/best.pt")
    for a, b, key in ((name, other, "A"), (other, name, "B")):
        run = Path(f"runs/dmt_{a}+{b}_{split}_s0")
        if run.exists():
            return run / f"round{rnd}_{key}" / "best.pt"
    raise SystemExit(f"no DMT run for {name} + {other} at {split}")


class _Views(Dataset):
    """Teacher input (clean), student input (clean, or with strong_aug if strong) and the real mask."""

    def __init__(self, ds, strong):
        self.ds, self.tf = ds, val_tf()
        self.aug = T.Compose(strong_aug()) if strong else None

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        name = self.ds.names[i]
        img = tv_tensors.Image(decode_image(str(self.ds.img_dir / f"{name}.jpg"), mode=ImageReadMode.RGB))
        gt = decode_image(str(self.ds.mask_dir / f"{name}.png"), mode=ImageReadMode.GRAY)[0]
        x_t = self.tf(img)
        return x_t, self.tf(self.aug(img)) if self.aug else x_t, gt


def load(name, ckpt, device):
    model = make_model(name, pretrained=False).to(device).eval()
    model.load_state_dict(torch.load(ckpt))
    return model


def logit_diff(model, x, size):
    """d = logit_fg - logit_bg at the image's original size (same as dmt.make_pseudo_labels)."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(x).float()
    return F.interpolate(logits[:, 1:] - logits[:, :1], size=size, mode="bilinear")[0, 0]


@torch.no_grad()
def collect(teacher, student, ds, gamma1, gamma2, strong=False, device="cuda"):
    """Pixel counts for each stat in STATS, per teacher class and |d_teacher| histogram bin -> [stats, 2, N_BINS]."""
    acc = torch.zeros(len(STATS), 2 * N_BINS, dtype=torch.float64, device=device)
    for x_t, x_s, gt in tqdm(DataLoader(_Views(ds, strong), batch_size=1, num_workers=4)):
        y = (gt[0] > 127).to(device)
        d_t = logit_diff(teacher, x_t.to(device), y.shape)
        d_s = logit_diff(student, x_s.to(device), y.shape)
        y_t, y_s = d_t >= 0, d_s >= 0
        t_ok, dis = y_t == y, y_t != y_s
        drop = dis & (d_t.abs() < d_s.abs())                               # DMT Eq. 6: student more confident
        p_b = torch.sigmoid(torch.where(y_t, d_s, -d_s))                   # student's prob. of the teacher label
        w = torch.where(dis, p_b ** gamma2, p_b ** gamma1) * ~drop
        idx = y_t.long() * N_BINS + (d_t.abs() / D_MAX * N_BINS).long().clamp(max=N_BINS - 1)
        values = [torch.ones_like(w), t_ok, y_s == y, dis, dis & t_ok, drop, drop & ~t_ok, w, w * t_ok]
        for i, v in enumerate(values):
            acc[i] += torch.bincount(idx.flatten(), weights=v.flatten().double(), minlength=2 * N_BINS)
    return acc.view(len(STATS), 2, N_BINS).cpu()


def report(acc):
    s = dict(zip(STATS, acc))
    pct = lambda a, b: f"{100 * a / b:6.2f}" if b else "     -"
    print(" alpha | thr bg/fg   | teacher err | student err | DMT-wtd err | fg: teacher/student err "
          "| disagree | teacher right | good drops")
    for alpha in ALPHAS:
        thr = top_alpha_thresholds(s["n"], alpha)
        first = (thr / D_MAX * N_BINS).round().long()                     # first kept bin per class
        keep = torch.arange(N_BINS)[None] >= first[:, None]               # [2, N_BINS]
        t = {k: (v * keep).sum().item() for k, v in s.items()}            # kept pixels, both classes
        f = {k: (v[1] * keep[1]).sum().item() for k, v in s.items()}      # kept pixels, foreground only
        print(f"  {alpha:4.0%} | {thr[0]:5.2f}/{thr[1]:5.2f} |"
              f"      {pct(t['n'] - t['t_ok'], t['n'])} |      {pct(t['n'] - t['s_ok'], t['n'])} |"
              f"      {pct(t['w'] - t['w_ok'], t['w'])} |         {pct(f['n'] - f['t_ok'], f['n'])} / {pct(f['n'] - f['s_ok'], f['n'])}"
              f"    |   {pct(t['dis'], t['n'])} |        {pct(t['dis_t_ok'], t['dis'])} |     {pct(t['drop_t_wrong'], t['drop'])}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="1-8")
    ap.add_argument("--teacher", default="deeplabv3plus_r50")
    ap.add_argument("--student", default="segformer_b2")
    ap.add_argument("--round", type=int, default=0, help="weights after this DMT round (0 = baselines)")
    ap.add_argument("--gamma1", type=float, default=5.0)
    ap.add_argument("--gamma2", type=float, default=5.0)
    ap.add_argument("--strong", action="store_true", help="student sees the image with strong_aug")
    args = ap.parse_args()

    teacher = load(args.teacher, checkpoint(args.teacher, args.student, args.split, args.round), "cuda")
    student = load(args.student, checkpoint(args.student, args.teacher, args.split, args.round), "cuda")
    print(f"{args.teacher} -> {args.student}, split {args.split}, round-{args.round} weights, "
          f"gamma1 {args.gamma1}, gamma2 {args.gamma2}" + (", strong aug" if args.strong else ""))
    ds = DUTS(f"unlabeled_{args.split}", with_mask=True)
    report(collect(teacher, student, ds, args.gamma1, args.gamma2, args.strong))


if __name__ == "__main__":
    main()
