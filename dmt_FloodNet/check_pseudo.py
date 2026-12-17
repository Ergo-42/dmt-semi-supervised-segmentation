"""How good are the pseudo-labels DMT trains on? The unlabeled FloodNet train images do have real masks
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
"""
import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from data import NUM_CLASSES, FloodNet, val_tf
from dmt import ALPHAS, M_HI, M_LO, N_BINS, label_and_margin, margin_bins, top_alpha_thresholds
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


def load(name, ckpt, device):
    model = make_model(name, pretrained=False).to(device).eval()
    model.load_state_dict(torch.load(ckpt))
    return model


@torch.no_grad()
def collect(teacher, student, ds, gamma1, gamma2, device="cuda"):
    """Pixel counts for each stat in STATS, per teacher class and margin histogram bin -> [stats, classes, N_BINS]."""
    acc = torch.zeros(len(STATS), NUM_CLASSES * N_BINS, dtype=torch.float64, device=device)
    for x, y in tqdm(DataLoader(ds, batch_size=1, num_workers=4)):
        x, y = x.to(device), y.to(device)[0]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits_t, logits_s = teacher(x).float(), student(x).float()
        (y_t, m_t), (y_s, m_s) = label_and_margin(logits_t), label_and_margin(logits_s)
        y_t, m_t, y_s, m_s = y_t[0], m_t[0].half().float(), y_s[0], m_s[0]
        t_ok, dis = y_t == y, y_t != y_s
        drop = dis & (m_t < m_s)                                           # DMT Eq. 6: student more confident
        p_b = logits_s[0].softmax(0).gather(0, y_t[None])[0]               # student's prob. of the teacher label
        w = torch.where(dis, p_b ** gamma2, p_b ** gamma1) * ~drop
        values = [torch.ones_like(w), t_ok, y_s == y, dis, dis & t_ok, drop, drop & ~t_ok, w, w * t_ok]
        idx = margin_bins(y_t, m_t).flatten()
        for i, v in enumerate(values):
            acc[i] += torch.bincount(idx, weights=v.flatten().double(), minlength=NUM_CLASSES * N_BINS)
    return acc.view(len(STATS), NUM_CLASSES, N_BINS).cpu()


def report(acc):
    s = dict(zip(STATS, acc))
    pct = lambda a, b: f"{100 * a / b:6.2f}" if b else "     -"
    print(" alpha | teacher err | student err | DMT-wtd err | disagree | teacher right | good drops")
    for alpha in ALPHAS:
        thr = top_alpha_thresholds(s["n"], alpha)
        first = ((thr - M_LO) / (M_HI - M_LO) * N_BINS).round().long()   # first kept bin per class
        keep = torch.arange(N_BINS)[None] >= first[:, None]               # [classes, N_BINS]
        t = {k: (v * keep).sum().item() for k, v in s.items()}
        print(f"  {alpha:4.0%} |      {pct(t['n'] - t['t_ok'], t['n'])} |      {pct(t['n'] - t['s_ok'], t['n'])} |"
              f"      {pct(t['w'] - t['w_ok'], t['w'])} |   {pct(t['dis'], t['n'])} |        {pct(t['dis_t_ok'], t['dis'])} |"
              f"     {pct(t['drop_t_wrong'], t['drop'])}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="1-8")
    ap.add_argument("--teacher", default="deeplabv3plus_r50")
    ap.add_argument("--student", default="segformer_b2")
    ap.add_argument("--round", type=int, default=0, help="weights after this DMT round (0 = baselines)")
    ap.add_argument("--gamma1", type=float, default=5.0)
    ap.add_argument("--gamma2", type=float, default=5.0)
    args = ap.parse_args()

    teacher = load(args.teacher, checkpoint(args.teacher, args.student, args.split, args.round), "cuda")
    student = load(args.student, checkpoint(args.student, args.teacher, args.split, args.round), "cuda")
    print(f"{args.teacher} -> {args.student}, split {args.split}, round-{args.round} weights, "
          f"gamma1 {args.gamma1}, gamma2 {args.gamma2}")
    report(collect(teacher, student, FloodNet(f"unlabeled_{args.split}", tf=val_tf()), args.gamma1, args.gamma2))


if __name__ == "__main__":
    main()
