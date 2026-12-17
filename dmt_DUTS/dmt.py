"""Dynamic Mutual Training (Feng et al., Pattern Recognition 2022, arXiv:2004.08514).

Starts from two supervised baselines (round 0 = train_supervised.py runs), then for each round:
  1. each model pseudo-labels the unlabeled pool (offline, saved to disk)
  2. each model is fine-tuned on labeled data + the OTHER model's pseudo-labels,
     with DMT's dynamic per-pixel loss weights (paper Eq. 6)

    python dmt.py --split 1-8 --model_a deeplabv3plus_r50 --model_b segformer_b2
    python dmt.py --split 1-8 --model_a deeplabv3plus_r50 --model_b deeplabv3plus_r50_swsl
    python dmt.py --split 1-8 --gamma2 1 --tag g2-1               # other DMT hyperparameters
    python dmt.py --split 1-8 --strong --tag strong              # extension: strong augmentation
    python dmt.py --split 1-8 --alphas 0.6 --iters 2000 --tag t  # quick test: 1 short round
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import tv_tensors
from torchvision.io import decode_image, ImageReadMode
from tqdm import tqdm

from data import DUTS, train_tf, val_tf
from engine import fit
from metrics import evaluate
from models import make_model

# per-architecture fine-tuning recipe: same optimizer as the baseline, 1/5 of its learning rate
RECIPES = {
    "deeplabv3plus_r50":      dict(opt="sgd", lr=2e-3, warmup=0),
    "deeplabv3plus_r50_swsl": dict(opt="sgd", lr=2e-3, warmup=0),
    "segformer_b2":           dict(opt="adamw", lr=1.2e-5, warmup=200),
}
ALPHAS = [0.2, 0.4, 0.6, 0.8, 1.0]    # paper's curriculum: keep top 20% → 100% confident pixels per class


# ---------- 1. pseudo-label generation ----------

class _Unlabeled(Dataset):
    """Model input at 352x352 + the image's original size (pseudo-labels are saved at original size)."""

    def __init__(self, ds):
        self.ds, self.tf = ds, val_tf()

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        name = self.ds.names[i]
        img = decode_image(str(self.ds.img_dir / f"{name}.jpg"), mode=ImageReadMode.RGB)
        return self.tf(tv_tensors.Image(img)), torch.tensor(img.shape[-2:]), name


D_MAX, N_BINS = 30.0, 3000      # histogram range/resolution for |logit difference|


@torch.no_grad()
def make_pseudo_labels(model, unlabeled_ds, out_dir, device="cuda"):
    """Save the teacher's logit difference d = logit_fg - logit_bg per image (float16 .npy, original size).

    label = d >= 0, confidence = sigmoid(|d|). |d| is stored instead of a probability because confident
    baselines saturate probabilities (~1.0) and then pixels can't be ranked. Also returns, per class,
    a histogram of |d| over the whole pool, used to pick the top-alpha% threshold.
    """
    out_dir = Path(out_dir)
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)
    model.eval().to(device)
    hist = torch.zeros(2, N_BINS)
    loader = DataLoader(_Unlabeled(unlabeled_ds), batch_size=16, num_workers=4)

    for x, sizes, names in tqdm(loader, desc="pseudo-labels", leave=False):
        with torch.autocast(device, dtype=torch.bfloat16):
            logits = model(x.to(device)).float()
        diffs = logits[:, 1:] - logits[:, :1]                                   # [B,1,352,352]
        for d, (h, w), name in zip(diffs, sizes.tolist(), names):
            d = F.interpolate(d[None], size=(h, w), mode="bilinear")[0, 0]      # back to original size
            np.save(out_dir / f"{name}.npy", d.half().cpu().numpy())
            ad = d.abs().clamp(max=D_MAX - 1e-3)
            for c, sel in ((0, d < 0), (1, d >= 0)):
                hist[c] += torch.histc(ad[sel], bins=N_BINS, min=0, max=D_MAX).cpu()
    return hist


def top_alpha_thresholds(hist, alpha):
    """Per class: the |d| above which (about) the top alpha fraction of that class's pixels lie."""
    thr = []
    for c in (0, 1):
        from_top = hist[c].flip(0).cumsum(0)                  # pixels in the top 1, 2, 3, ... bins
        k = int((from_top < alpha * from_top[-1]).sum()) + 1  # bins needed to cover alpha
        thr.append(D_MAX * (N_BINS - min(k, N_BINS)) / N_BINS)
    return torch.tensor(thr)


# ---------- 2. dataset: image + pseudo-label + teacher confidence ----------

class PseudoDUTS(Dataset):
    """Unlabeled images with the teacher's pseudo-labels. Pixels below the class threshold → 255 (ignored).
    Image, label and confidence go through train_tf together, so they get the same crop/flip.
    strong=True: the image also gets photometric changes (the teacher labeled the clean image)."""

    def __init__(self, unlabeled_ds, pseudo_dir, thresholds, strong=False):
        self.ds, self.dir, self.thr = unlabeled_ds, Path(pseudo_dir), thresholds
        self.tf = train_tf(strong=strong)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        name = self.ds.names[i]
        img = tv_tensors.Image(decode_image(str(self.ds.img_dir / f"{name}.jpg"), mode=ImageReadMode.RGB))
        d = torch.from_numpy(np.load(self.dir / f"{name}.npy")).float()
        label = (d >= 0).long()
        label[d.abs() < self.thr[label]] = 255                                  # not in top alpha% → ignore
        conf = torch.sigmoid(d.abs())                                           # teacher confidence, 0.5-1
        img, label, conf = self.tf(img, tv_tensors.Mask(label), tv_tensors.Mask(conf))
        return img, label, conf


# ---------- 3. DMT dynamic weights (paper Eq. 6) ----------

def dmt_weights(student_logits, pseudo_label, teacher_conf, gamma1=5.0, gamma2=5.0):
    """Per-pixel loss weight.
      agree (y_A == y_B):                 p_B ** gamma1   (larger gamma1: more entropy minimization)
      disagree, teacher more confident:   p_B ** gamma2   (larger gamma2: less learning from disagreements)
      disagree, student more confident:   0  (pseudo-label probably wrong)
    p_B = student's probability for the pseudo-label, c_A / c_B = teacher / student confidence.
    The paper uses gamma1 = gamma2 (5 on VOC); both models use the same values.
    """
    prob = student_logits.softmax(1)                          # [B,2,H,W]
    c_b, y_b = prob.max(1)
    valid = pseudo_label != 255
    y_a = pseudo_label.clamp(max=1)                           # 255 → 1 just so gather works; masked below
    p_b = prob.gather(1, y_a[:, None])[:, 0]
    c_a = teacher_conf
    agree = y_b == y_a
    w = torch.where(agree, p_b ** gamma1, p_b ** gamma2)
    w = torch.where(~agree & (c_a < c_b), torch.zeros_like(w), w)
    return w * valid


# ---------- 4. the DMT rounds ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="1-8")
    ap.add_argument("--model_a", default="deeplabv3plus_r50")
    ap.add_argument("--model_b", default="segformer_b2")
    ap.add_argument("--iters", type=int, default=4000, help="fine-tuning iterations per model per round")
    ap.add_argument("--gamma1", type=float, default=5.0)
    ap.add_argument("--gamma2", type=float, default=5.0)
    ap.add_argument("--strong", action="store_true", help="strong augmentation on pseudo-labeled images (extension)")
    ap.add_argument("--alphas", type=float, nargs="+", default=ALPHAS, help="one round per value (default: paper)")
    ap.add_argument("--tag", default="", help="suffix for the run folder, e.g. g2-1")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--bs_u", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    out = Path(f"runs/dmt_{args.model_a}+{args.model_b}_{args.split}_s{args.seed}" + (f"_{args.tag}" if args.tag else ""))
    labeled = DUTS(f"labeled_{args.split}", tf=train_tf())
    unlabeled = DUTS(f"unlabeled_{args.split}", with_mask=False)
    val = DUTS("val")

    # round 0: the supervised baselines
    models = {}
    for key, name in (("A", args.model_a), ("B", args.model_b)):
        ckpt = Path(f"runs/sup_{name}_labeled_{args.split}_s{args.seed}/best.pt")
        if not ckpt.exists():
            raise SystemExit(f"missing baseline {ckpt}: run train_supervised.py --split labeled_{args.split} --model {name} first")
        models[key] = make_model(name, pretrained=False)
        models[key].load_state_dict(torch.load(ckpt))
    names = {"A": args.model_a, "B": args.model_b}
    history = {"A": [], "B": []}

    for r, alpha in enumerate(args.alphas, start=1):
        print(f"\n===== round {r}/{len(args.alphas)}  (top {alpha:.0%} pseudo-labels) =====")
        # both teachers label the pool with their PREVIOUS-round weights
        thresholds = {}
        for key in ("A", "B"):
            hist = make_pseudo_labels(models[key], unlabeled, out / f"pseudo_{key}")
            thresholds[key] = top_alpha_thresholds(hist, alpha)
            print(f"teacher {key} ({names[key]}): confidence thresholds bg/fg = {thresholds[key].tolist()}")

        # each student learns from the OTHER model's pseudo-labels
        for student, teacher in (("B", "A"), ("A", "B")):
            print(f"\n--- round {r}: training {student} ({names[student]}) on pseudo-labels from {teacher} ---")
            pseudo = PseudoDUTS(unlabeled, out / f"pseudo_{teacher}", thresholds[teacher], args.strong)
            models[student] = fit(
                models[student], labeled, val, out / f"round{r}_{student}",
                iters=args.iters, bs=args.bs, bs_u=args.bs_u, eval_every=1000,
                pseudo_ds=pseudo, weight_fn=lambda l, y, c: dmt_weights(l, y, c, args.gamma1, args.gamma2),
                **RECIPES[names[student]])
            history[student].append(evaluate(models[student], val)["S"])
            print(f"round {r} {student}: val S = {history[student][-1]:.4f}")

    results = test_best_rounds(out, names, history)
    results["args"] = vars(args)
    (out / "test.json").write_text(json.dumps(results, indent=2))
    for key in ("A", "B"):
        shutil.rmtree(out / f"pseudo_{key}", ignore_errors=True)            # free disk space


def test_best_rounds(out, names, history, device="cuda"):
    """Test each model at its best DMT round by val S (rounds 1, 2, ...; round 0 is the supervised baseline
    and is left out, so a DMT result is never just the baseline). Model selection by val, as in the paper."""
    results = {}
    for key, name in names.items():
        best_r = int(np.argmax(history[key])) + 1
        model = make_model(name, pretrained=False).to(device)
        model.load_state_dict(torch.load(out / f"round{best_r}_{key}" / "best.pt"))
        test = evaluate(model, DUTS(None, subset="DUTS-TE"), device=device)
        results[key] = {"model": name, "val_S_per_round": history[key], "best_round": best_r,
                        "test": {k: float(v) for k, v in test.items()}}
        print(f"DUTS-TE {key} ({name}, round {best_r}): " + "  ".join(f"{k} {v:.4f}" for k, v in test.items()))
    results["selected_by_val"] = max(names, key=lambda k: max(history[k]))
    return results


if __name__ == "__main__":
    main()
