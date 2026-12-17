"""Collect every finished FloodNet run in runs/ into the README tables (markdown) and the round-curve figure.

    python results.py            # prints the tables, writes figures/val_per_round_1-32.png
"""
import json
from pathlib import Path

import numpy as np

from data import CLASSES

RUNS, FIG = Path("runs"), Path("figures")
MODELS = {"deeplabv3plus_r50": "DeepLabV3+ R50", "segformer_b2": "SegFormer-B2"}
PAIR = "dmt_deeplabv3plus_r50+segformer_b2"
SPLITS = {"1-32": 45, "1-16": 90, "1-8": 181, "1-4": 361}


def sup(model, split, seed):
    f = RUNS / f"sup_{model}_labeled_{split}_s{seed}" / "test.json"
    return json.loads(f.read_text())["test"] if f.exists() else None


def pair(split, seed, mode="dmt"):
    """{model: entry of test.json} for a DMT run, or its control (mode 'control' / 'self')."""
    f = RUNS / (f"{PAIR}_{split}_s{seed}" + ("" if mode == "dmt" else f"_{mode}")) / "test.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    return {d[k]["model"]: d[k] for k in ("A", "B")}


def seeds(split):
    return [s for s in range(5) if pair(split, s)]


def main_table():
    print("| Labeled | Images | Seeds | DeepLab: sup | DeepLab: DMT | Δ | SegFormer: sup | SegFormer: DMT | Δ |")
    print("|---|---|---|---|---|---|---|---|---|")
    for split, n in SPLITS.items():
        ss = seeds(split)
        cells = []
        for m in MODELS:
            b = np.mean([sup(m, split, s)["mIoU"] for s in ss])
            d = np.mean([pair(split, s)[m]["test"]["mIoU"] for s in ss])
            cells += [f"{b:.4f}", f"{d:.4f}", f"**{d - b:+.4f}**"]
        print(f"| 1/{split[2:]} | {n} | {len(ss)} | " + " | ".join(cells) + " |")
    full = [sup(m, "full", 0) for m in MODELS]
    print(f"| full | 1445 | 1 | {full[0]['mIoU']:.4f} | – | – | {full[1]['mIoU']:.4f} | – | – |")


def controls_table():
    print("| Labeled | Seed | Model | Supervised | + extra training (control) | Self-training | DMT |")
    print("|---|---|---|---|---|---|---|")
    for split in SPLITS:
        for s in seeds(split):
            runs = {mode: pair(split, s, mode) for mode in ("control", "self", "dmt")}
            if not runs["control"] and not runs["self"]:
                continue
            for m, label in MODELS.items():
                b = sup(m, split, s)["mIoU"]
                cells = [f"{runs[k][m]['test']['mIoU']:.4f} ({runs[k][m]['test']['mIoU'] - b:+.4f})"
                         if runs[k] else "–" for k in ("control", "self", "dmt")]
                print(f"| 1/{split[2:]} | {s} | {label} | {b:.4f} | " + " | ".join(cells) + " |")


def per_class_table(split="1-32"):
    ss = seeds(split)
    print(f"Per-class test IoU at 1/{split[2:]} (mean of {len(ss)} seeds)\n")
    print("| Class | DeepLab: sup | DeepLab: DMT | Δ | SegFormer: sup | SegFormer: DMT | Δ |")
    print("|---|---|---|---|---|---|---|")
    for c in CLASSES:
        cells = []
        for m in MODELS:
            b = np.mean([sup(m, split, s)[f"IoU_{c}"] for s in ss])
            d = np.mean([pair(split, s)[m]["test"][f"IoU_{c}"] for s in ss])
            cells += [f"{b:.3f}", f"{d:.3f}", f"{d - b:+.3f}"]
        print(f"| {c} | " + " | ".join(cells) + " |")


def baseline_val(model, split, seed):
    """Val mIoU of a supervised baseline (round 0); computed once from best.pt and cached as val.json."""
    run = RUNS / f"sup_{model}_labeled_{split}_s{seed}"
    cache = run / "val.json"
    if not cache.exists():
        import torch
        from data import FloodNet, val_tf
        from metrics import evaluate
        from models import make_model
        net = make_model(model, pretrained=False).to("cuda")
        net.load_state_dict(torch.load(run / "best.pt"))
        cache.write_text(json.dumps(evaluate(net, FloodNet("val", tf=val_tf())), indent=2))
    return json.loads(cache.read_text())["mIoU"]


def round_figure(split="1-32", seed=0):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    styles = {"dmt": ("DMT", "#1f77b4", "-"), "self": ("Self-training", "#d62728", "--"),
              "control": ("Extra training, no pseudo-labels", "#7f7f7f", ":")}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, (m, label) in zip(axes, MODELS.items()):
        base = baseline_val(m, split, seed)
        for mode, (name, color, ls) in styles.items():
            run = pair(split, seed, mode)
            if run:
                ax.plot(range(6), [base] + run[m]["val_mIoU_per_round"], ls, color=color, marker="o", label=name)
        ax.set(title=f"{label}, 1/{split[2:]} labeled ({SPLITS[split]} images)", xlabel="round (0 = supervised)",
               ylabel="val mIoU", xticks=range(6))
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"val_per_round_{split}.png", dpi=150)
    print(f"\nwrote {FIG / f'val_per_round_{split}.png'}")


if __name__ == "__main__":
    print("## Test mIoU, supervised vs DMT\n"); main_table()
    print("\n## Controls\n"); controls_table()
    print(); per_class_table()
    round_figure()
