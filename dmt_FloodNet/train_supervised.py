"""Supervised baseline = DMT's round 0.

    python train_supervised.py --split labeled_1-8
    python train_supervised.py --split labeled_1-8 --model segformer_b2 --opt adamw --lr 6e-5 --warmup 1500
"""
import argparse
import json

import torch

from data import FloodNet, train_tf, val_tf
from engine import fit
from metrics import evaluate
from models import make_model

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="labeled_1-8")
ap.add_argument("--model", default="deeplabv3plus_r50")
ap.add_argument("--opt", default="sgd")
ap.add_argument("--lr", type=float, default=0.01)
ap.add_argument("--iters", type=int, default=20000)
ap.add_argument("--warmup", type=int, default=0)          # e.g. 1500 for SegFormer
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

torch.manual_seed(args.seed)
out_dir = f"runs/sup_{args.model}_{args.split}_s{args.seed}"

model = make_model(args.model)
model = fit(model, FloodNet(args.split, tf=train_tf()), FloodNet("val", tf=val_tf()), out_dir,
            iters=args.iters, bs=args.bs, opt=args.opt, lr=args.lr, warmup=args.warmup)

test = evaluate(model, FloodNet("test", tf=val_tf()))
print("test:", "  ".join(f"{k} {v:.4f}" for k, v in test.items()))
with open(f"{out_dir}/test.json", "w") as f:
    json.dump({"args": vars(args), "test": test}, f, indent=2)
