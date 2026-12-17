"""Dynamic Mutual Training (Feng et al., Pattern Recognition 2022, arXiv:2004.08514) on FloodNet.

Starts from two supervised baselines (round 0 = train_supervised.py runs), then for each round:
  1. each model pseudo-labels the unlabeled pool (offline, saved to disk)
  2. each model is fine-tuned on labeled data + the OTHER model's pseudo-labels,
     with DMT's dynamic per-pixel loss weights (paper Eq. 6)

    python dmt.py --split 1-8 --model_a deeplabv3plus_r50 --model_b segformer_b2
    python dmt.py --split 1-8 --model_a deeplabv3plus_r50 --model_b deeplabv3plus_r50_swsl
    python dmt.py --split 1-8 --alphas 0.6 --iters 2000 --tag quick    # quick test: 1 short round

Controls (same rounds, iterations, lr restarts and model selection as DMT; run folder gets a _<mode> suffix):
    python dmt.py --split 1-32 --mode control   # no pseudo-labels: is the gain just the extra training?
    python dmt.py --split 1-32 --mode self      # each model on its OWN pseudo-labels, plain weights (1 on kept
                                                # pixels): is the gain from DMT, or from any pseudo-labeling?
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import tv_tensors
from torchvision.io import decode_image, ImageReadMode
from tqdm import tqdm

from data import NUM_CLASSES, FloodNet, train_tf, val_tf
from engine import fit
from metrics import evaluate
from models import make_model

# per-architecture fine-tuning recipe: same optimizer as the baseline, 1/5 of its learning rate
RECIPES = {
    "deeplabv3plus_r50":      dict(opt="sgd", lr=2e-3, warmup=0),
    "deeplabv3plus_r50_swsl": dict(opt="sgd", lr=2e-3, warmup=0),
    "segformer_b2":           dict(opt="adamw", lr=1.2e-5, warmup=200),
}
ALPHAS = [0.2, 0.4, 0.6, 0.8, 1.0]    # paper's curriculum: keep top 20% -> 100% confident pixels per class


# ---------- 1. pseudo-label generation ----------

def label_and_margin(logits):
    """Predicted class and confidence margin m = logit_top - logsumexp(other logits), per pixel.

    The teacher's confidence p_max = softmax max = sigmoid(m) exactly (for 2 classes, m = |logit_1 - logit_0|).
    m is used instead of p_max because confident predictions saturate p_max at 1.0, and then pixels
    can't be ranked any more. Ranking by m is the same as ranking by p_max (sigmoid is monotonic).
    """
    top, label = logits.max(1)
    others = logits.scatter(1, label[:, None], float("-inf")).logsumexp(1)
    return label, top - others


M_LO, M_HI, N_BINS = -3.0, 30.0, 3300   # histogram range/resolution of m (bin width 0.01); m >= -log(9) for 10 classes


def margin_bins(label, m):
    """Index of each pixel in the flattened per-class histogram [NUM_CLASSES * N_BINS]."""
    b = ((m.clamp(M_LO, M_HI - 1e-3) - M_LO) / (M_HI - M_LO) * N_BINS).long()
    return label * N_BINS + b


@torch.no_grad()
def make_pseudo_labels(model, unlabeled_ds, out_dir, device="cuda"):
    """Save the teacher's label and margin per image as float16 [2, H, W] .npy (at the prepared resolution).
    Also returns, per class, a histogram of m over the whole pool, used to pick the top-alpha% threshold."""
    out_dir = Path(out_dir)
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True)
    model.eval().to(device)
    hist = torch.zeros(NUM_CLASSES * N_BINS, dtype=torch.float64, device=device)
    loader = DataLoader(unlabeled_ds, batch_size=1, num_workers=4)       # in order, so i -> names[i]

    for i, x in enumerate(tqdm(loader, desc="pseudo-labels", leave=False)):
        with torch.autocast(device, dtype=torch.bfloat16):
            logits = model(x.to(device)).float()
        label, m = label_and_margin(logits)
        label, m = label[0], m[0].half().float()            # the threshold must see the stored (float16) value
        np.save(out_dir / f"{unlabeled_ds.names[i]}.npy", torch.stack([label.float(), m]).half().cpu().numpy())
        hist += torch.bincount(margin_bins(label, m).flatten(), minlength=NUM_CLASSES * N_BINS)
    return hist.view(NUM_CLASSES, N_BINS).cpu()


def top_alpha_thresholds(hist, alpha):
    """Per class: the margin above which (about) the top alpha fraction of that class's pixels lie."""
    thr = []
    for h in hist:
        from_top = h.flip(0).cumsum(0)                        # pixels in the top 1, 2, 3, ... bins
        k = int((from_top < alpha * from_top[-1]).sum()) + 1  # bins needed to cover alpha
        thr.append(M_LO + (M_HI - M_LO) * (N_BINS - min(k, N_BINS)) / N_BINS)
    return torch.tensor(thr)


# ---------- 2. dataset: image + pseudo-label + teacher confidence ----------

class PseudoFloodNet(Dataset):
    """Unlabeled images with the teacher's pseudo-labels. Pixels below their class threshold -> 255 (ignored).
    Image, label and confidence go through train_tf together, so they get the same crop/flip."""

    def __init__(self, unlabeled_ds, pseudo_dir, thresholds):
        self.ds, self.dir, self.thr, self.tf = unlabeled_ds, Path(pseudo_dir), thresholds, train_tf()

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        name = self.ds.names[i]
        img = tv_tensors.Image(decode_image(str(self.ds.img_dir / f"{name}.jpg"), mode=ImageReadMode.RGB))
        label, m = torch.from_numpy(np.load(self.dir / f"{name}.npy")).float()
        label = label.long()
        label[m < self.thr[label]] = 255                                        # not in top alpha% -> ignore
        conf = torch.sigmoid(m)                                                 # teacher confidence p_max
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
    prob = student_logits.softmax(1)                          # [B,C,H,W]
    c_b, y_b = prob.max(1)
    valid = pseudo_label != 255
    y_a = torch.where(valid, pseudo_label, 0)                 # 255 -> 0 just so gather works; masked below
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
    ap.add_argument("--alphas", type=float, nargs="+", default=ALPHAS, help="one round per value (default: paper)")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--bs_u", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="", help="suffix for the run folder, e.g. quick")
    ap.add_argument("--mode", choices=["dmt", "control", "self"], default="dmt",
                    help="control: labeled data only; self: own pseudo-labels, plain weights (see top of file)")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    if args.mode != "dmt":
        args.tag = args.tag or args.mode

    out = Path(f"runs/dmt_{args.model_a}+{args.model_b}_{args.split}_s{args.seed}" + (f"_{args.tag}" if args.tag else ""))
    labeled = FloodNet(f"labeled_{args.split}", tf=train_tf())
    unlabeled = FloodNet(f"unlabeled_{args.split}", tf=val_tf(), with_mask=False)
    val = FloodNet("val", tf=val_tf())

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
        # both teachers label the pool with their PREVIOUS-round weights (the control skips this)
        pseudo = {}
        for key in ("A", "B"):
            if args.mode == "control":
                pseudo[key] = None
                continue
            hist = make_pseudo_labels(models[key], unlabeled, out / f"pseudo_{key}")
            thr = top_alpha_thresholds(hist, alpha)
            pseudo[key] = PseudoFloodNet(unlabeled, out / f"pseudo_{key}", thr)
            print(f"teacher {key} ({names[key]}): margin thresholds per class = "
                  + " ".join(f"{t:.2f}" for t in thr.tolist()))

        # each student learns from the OTHER model's pseudo-labels (self-training: from its own)
        for student, other in (("B", "A"), ("A", "B")):
            teacher = student if args.mode == "self" else other
            source = "labeled data only (control)" if args.mode == "control" else f"pseudo-labels from {teacher}"
            print(f"\n--- round {r}: training {student} ({names[student]}) on {source} ---")
            if args.mode == "self":
                weight_fn = lambda l, y, c: (y != 255).float()                   # plain cross-entropy
            else:
                weight_fn = lambda l, y, c: dmt_weights(l, y, c, args.gamma1, args.gamma2)
            models[student] = fit(
                models[student], labeled, val, out / f"round{r}_{student}",
                iters=args.iters, bs=args.bs, bs_u=args.bs_u, eval_every=1000,
                pseudo_ds=pseudo[teacher], weight_fn=weight_fn, **RECIPES[names[student]])
            history[student].append(evaluate(models[student], val)["mIoU"])
            print(f"round {r} {student}: val mIoU = {history[student][-1]:.4f}")

    results = test_best_rounds(out, names, history)
    results["args"] = vars(args)
    (out / "test.json").write_text(json.dumps(results, indent=2))
    for key in ("A", "B"):
        shutil.rmtree(out / f"pseudo_{key}", ignore_errors=True)            # free disk space


def test_best_rounds(out, names, history, device="cuda"):
    """Test each model at its best DMT round by val mIoU (rounds 1, 2, ...; round 0 is the supervised baseline
    and is left out, so a DMT result is never just the baseline). Model selection by val, as in the paper."""
    results = {}
    for key, name in names.items():
        best_r = int(np.argmax(history[key])) + 1
        model = make_model(name, pretrained=False).to(device)
        model.load_state_dict(torch.load(out / f"round{best_r}_{key}" / "best.pt"))
        test = evaluate(model, FloodNet("test", tf=val_tf()), device=device)
        results[key] = {"model": name, "val_mIoU_per_round": history[key], "best_round": best_r, "test": test}
        print(f"test {key} ({name}, round {best_r}): " + "  ".join(f"{k} {v:.4f}" for k, v in test.items()))
    results["selected_by_val"] = max(names, key=lambda k: max(history[k]))
    return results


if __name__ == "__main__":
    main()
