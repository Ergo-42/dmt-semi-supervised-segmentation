#!/usr/bin/env bash
# Every run behind the FloodNet numbers in the README, one after another on one GPU.
# Run from anywhere after prepare_floodnet.py and make_splits.py; results go to runs/, then: python results.py
set -e
cd "$(dirname "$0")"
SEG="--model segformer_b2 --opt adamw --lr 6e-5 --warmup 1500"

baselines() {   # baselines <split> <seed>: supervised DeepLab + SegFormer (round 0 of DMT)
    python train_supervised.py --split labeled_$1 --seed $2
    python train_supervised.py --split labeled_$1 --seed $2 $SEG
}

# supervised vs DMT
for job in "1-32 0" "1-32 1" "1-16 0" "1-8 0" "1-8 1" "1-4 0"; do
    set -- $job
    baselines $1 $2
    python dmt.py --split $1 --seed $2
done
baselines full 0

# controls
python dmt.py --split 1-32 --mode control
python dmt.py --split 1-32 --mode control --seed 1
python dmt.py --split 1-16 --mode control
python dmt.py --split 1-32 --mode self

# pseudo-label quality (1/8, round-0 baselines)
python check_pseudo.py --split 1-8 --teacher deeplabv3plus_r50 --student segformer_b2
python check_pseudo.py --split 1-8 --teacher segformer_b2 --student deeplabv3plus_r50

python results.py
