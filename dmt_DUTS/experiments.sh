#!/usr/bin/env bash
# Every run behind the DUTS numbers in the README, one after another on one GPU.
# Run after make_splits.py; results go to runs/<run>/test.json.
set -e
cd "$(dirname "$0")"
SEG="--model segformer_b2 --opt adamw --lr 6e-5 --warmup 1500"

baselines() {   # baselines <split> <seed>: supervised DeepLab + SegFormer (round 0 of DMT)
    python train_supervised.py --split labeled_$1 --seed $2
    python train_supervised.py --split labeled_$1 --seed $2 $SEG
}

# supervised vs DMT
for split in 1-32 1-16 1-8; do
    baselines $split 0
    python dmt.py --split $split
done
baselines 1-8 1      # seed noise
baselines full 0

# pseudo-label quality (1/8, round-0 baselines)
python check_pseudo.py --split 1-8 --teacher deeplabv3plus_r50 --student segformer_b2
python check_pseudo.py --split 1-8 --teacher segformer_b2 --student deeplabv3plus_r50
