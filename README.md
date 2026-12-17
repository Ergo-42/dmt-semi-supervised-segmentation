# Semi-supervised segmentation with Dynamic Mutual Training (DMT)

A from-scratch PyTorch reimplementation of **DMT** ([Feng et al., *Pattern Recognition* 2022](https://arxiv.org/abs/2004.08514)), tested on two datasets with few labeled images:

- **FloodNet** (UAV images after Hurricane Harvey, 10 classes): with 45 labeled images, DMT improves test mIoU by +0.037 (DeepLabV3+) and +0.018 (SegFormer), averaged over two seeds. Two control experiments show the gain is not just extra training, and that DMT does better than plain self-training.
- **DUTS** (salient object detection, 2 classes): the gains are smaller than the difference between seeds. A pseudo-label analysis suggests why: the confident pseudo-labels are pixels the student already gets right.

![Val mIoU per DMT round at 1/32 labels](dmt_FloodNet/figures/val_per_round_1-32.png)

*FloodNet, 45 labeled images, seed 0: val mIoU after each round (round 0 = supervised baseline). DMT improves and stays stable up to the last round. Self-training (each model on its own pseudo-labels) gets worse once less-confident pixels are added, and extra training without pseudo-labels gives nothing.*

---

## How DMT works

DMT trains two different models on the same labeled data, then runs 5 rounds. In each round:

1. Each model pseudo-labels the unlabeled images. Per class, only the top α% most confident pixels are kept; α rises over the rounds: 20 → 40 → 60 → 80 → 100%.
2. Each model is fine-tuned on the labeled images plus the other model's pseudo-labels. A per-pixel loss weight (paper Eq. 6) depends on whether the two models agree:

| Case | Loss weight |
|---|---|
| Student agrees with the pseudo-label | p_B^γ1 |
| They disagree, teacher more confident | p_B^γ2 |
| They disagree, student more confident | 0 (pseudo-label probably wrong) |

p_B is the student's probability for the pseudo-label class. γ1 = γ2 = 5, as in the paper. Low weights where the student is unsure keep the student from copying the teacher's mistakes, and two different models make different mistakes. That's what should protect DMT from the *confirmation bias* of plain self-training.

## Setup

| | FloodNet | DUTS |
|---|---|---|
| Task | 10-class semantic segmentation | Binary saliency (2-class) |
| Train pool | 1,445 images (official train) | 10,053 images (DUTS-TR minus val) |
| Val (model selection) | 450 (official val) | 500 held out from DUTS-TR |
| Test (reported) | 448 (official test) | 5,019 (DUTS-TE) |
| Resolution | 4000×3000 → 1024×768; train on random 352 crops; evaluate on the full 1024×768 image in one pass (no crops), metrics at 1024×768 | Train on 352 crops; evaluate at 352, metrics at the original resolution |
| Metric | mIoU (one confusion matrix over the test set) | S-measure (also MAE, max-F, mean-E) |

**Models:** DeepLabV3+ with a ResNet-50 encoder (ImageNet) and SegFormer-B2 (ImageNet), both from `segmentation_models_pytorch`. DMT needs two models that make *different* mistakes. A CNN and a transformer differ more than two copies of the same network, which is why this pair was chosen.

**Training:**
- Supervised baselines: 20,000 iterations, batch 8, poly LR. DeepLab uses SGD (lr 0.01); SegFormer uses AdamW (lr 6e-5, 1,500 warm-up iterations). bf16 autocast.
- Each DMT round fine-tunes the previous round's model for 4,000 iterations at 1/5 of the baseline LR, with 8 labeled + 8 pseudo-labeled crops per step.
- Augmentation: random resized crop and flips only (FloodNet also flips vertically, since aerial images have no "up"). No strong augmentation, so no gain can come from extra augmentation.

**Protocol:**
- Fixed, nested labeled/unlabeled splits (1/32 ⊂ 1/16 ⊂ … ⊂ full) from one shuffle with seed 42.
- Every checkpoint and round is selected on val. The test set is used once per model.
- The DMT result is the best round 1–5 by val. Round 0 (the baseline) is excluded, so a DMT result can never just be the baseline again.

Hardware: one RTX 3070 (8 GB). A baseline takes 35–45 min and a full DMT run 2.2–2.7 h.

---

## Results: FloodNet

### Supervised vs DMT (test mIoU)

| Labeled | Images | Seeds | DeepLab: sup | DeepLab: DMT | Δ | SegFormer: sup | SegFormer: DMT | Δ |
|---|---|---|---|---|---|---|---|---|
| 1/32 | 45 | 2 | 0.4979 | 0.5344 | +0.0366 | 0.5370 | 0.5547 | +0.0177 |
| 1/16 | 90 | 1 | 0.5278 | 0.5493 | +0.0215 | 0.5630 | 0.5706 | +0.0076 |
| 1/8 | 181 | 2 | 0.5689 | 0.5759 | +0.0070 | 0.5945 | 0.6036 | +0.0090 |
| 1/4 | 361 | 1 | 0.5793 | 0.5850 | +0.0057 | 0.6066 | 0.6058 | −0.0008 |
| full | 1445 | 1 | 0.6268 | – | – | 0.6514 | – | – |

With 2 seeds, the table shows the mean.

- The fewer labels, the larger the gain: DMT helps most at 1/32 and 1/16 and has no effect at 1/4.
- Below 1/4, DMT beat the baseline in all 10 pairs (model × split × seed).
- With DMT and 45 labeled images, DeepLab (0.534) beats the DeepLab baseline trained on twice as many labels (1/16: 0.528).
- The weaker model gains more. At 1/16 and 1/32, DeepLab learns from SegFormer's labels and improves every round, while SegFormer gains mostly in rounds 1–2.

### Control experiments

A DMT model trains 20,000 iterations longer than its baseline (5 rounds × 4,000). Two controls check where the gain comes from:

- **Extra-training control** (`--mode control`): exactly the DMT schedule (same starting weights, rounds, LR restarts and model selection), but with no pseudo-labels: labeled images only.
- **Self-training control** (`--mode self`): each model trains on its **own** pseudo-labels, with the same curriculum and plain weights (1 on every kept pixel). This removes both DMT-specific parts: the mutual teacher and the dynamic weights.

| Labeled | Seed | Model | Supervised | + extra training (control) | Self-training | DMT |
|---|---|---|---|---|---|---|
| 1/32 | 0 | DeepLabV3+ R50 | 0.5008 | 0.5053 (+0.0045) | 0.5178 (+0.0170) | 0.5348 (+0.0341) |
| 1/32 | 0 | SegFormer-B2 | 0.5404 | 0.5362 (-0.0042) | 0.5486 (+0.0082) | 0.5541 (+0.0138) |
| 1/32 | 1 | DeepLabV3+ R50 | 0.4950 | 0.4983 (+0.0032) | – | 0.5341 (+0.0390) |
| 1/32 | 1 | SegFormer-B2 | 0.5336 | 0.5370 (+0.0034) | – | 0.5553 (+0.0217) |
| 1/16 | 0 | DeepLabV3+ R50 | 0.5278 | 0.5343 (+0.0066) | – | 0.5493 (+0.0215) |
| 1/16 | 0 | SegFormer-B2 | 0.5630 | 0.5628 (-0.0002) | – | 0.5706 (+0.0076) |

- Extra training on its own adds at most +0.007. With 45 or 90 labeled images, val mIoU stays flat or falls as training continues. At 1/32, DMT beats the control by +0.033 (DeepLab) and +0.018 (SegFormer), averaged over 2 seeds, so nearly all of the gain comes from the pseudo-labeled images.
- Self-training gets about half of DMT's gain at 1/32, and its curve in the figure at the top shows why. SegFormer's val mIoU drops from 0.576 to 0.539 once α reaches 60–100%: it reinforces its own mistakes. With DMT the same model stays stable through α = 100%.

### Per class (1/32)

Mean of 2 seeds:

| Class | DeepLab: sup | DeepLab: DMT | Δ | SegFormer: sup | SegFormer: DMT | Δ |
|---|---|---|---|---|---|---|
| background | 0.066 | 0.083 | +0.017 | 0.089 | 0.077 | -0.012 |
| building-flooded | 0.457 | 0.474 | +0.018 | 0.483 | 0.491 | +0.008 |
| building-non-flooded | 0.590 | 0.663 | +0.073 | 0.653 | 0.692 | +0.040 |
| road-flooded | 0.355 | 0.364 | +0.009 | 0.360 | 0.356 | -0.004 |
| road-non-flooded | 0.701 | 0.739 | +0.039 | 0.740 | 0.755 | +0.016 |
| water | 0.581 | 0.646 | +0.065 | 0.644 | 0.656 | +0.013 |
| tree | 0.721 | 0.740 | +0.019 | 0.748 | 0.751 | +0.002 |
| vehicle | 0.333 | 0.356 | +0.023 | 0.376 | 0.418 | +0.042 |
| pool | 0.355 | 0.435 | +0.081 | 0.427 | 0.500 | +0.073 |
| grass | 0.820 | 0.843 | +0.023 | 0.850 | 0.850 | -0.000 |

The largest gains are on pool for both models, building-non-flooded and water for DeepLab, and vehicle for SegFormer. Road-flooded barely moves (+0.009 / −0.004), and neither do background or grass for SegFormer. Telling flooded roads from non-flooded ones depends on context. A likely explanation is that both models make the same confident mistakes there, and DMT can't fix mistakes the two models share. The analysis below shows that their mistakes largely overlap in general; it wasn't measured per class.

### Pseudo-label quality

`check_pseudo.py` uses the real masks of the "unlabeled" images (DMT never sees them) to measure pseudo-label quality. Results at 1/8, round-0 baselines:

| α | Teacher error (DeepLab → SegFormer / SegFormer → DeepLab) | Student's own error on those pixels | Error after DMT weighting | Disagreement |
|---|---|---|---|---|
| 20% | 3.40% / 4.41% | 3.43% / 4.49% | 3.31% / 4.28% | 0.08% / 0.16% |
| 60% | 5.64% / 5.70% | 5.72% / 5.86% | 5.10% / 5.23% | 0.59% / 0.48% |
| 100% | 12.85% / 12.53% | 12.53% / 12.85% | 7.81% / 7.46% | 6.21% / 6.21% |

- The two models rarely disagree on confident pixels, and when they are wrong, they're wrong *together*. So the gain doesn't come from one model correcting the other on the same pixels. It comes from training on 1,264 new scenes whose labels are mostly correct.
- At high α, DMT's weights clearly lower the error that reaches the student (12.9% → 7.8%). Self-training, with plain weights, has no such filter, which fits its collapse at high α.

---

## Results: DUTS (negative)

The same pipeline on binary saliency (test S-measure, seed 0):

| Labeled | Images | DeepLab: sup → DMT | SegFormer: sup → DMT |
|---|---|---|---|
| 1/32 | 314 | 0.8285 → 0.8291 (+0.0007) | 0.8635 → 0.8656 (+0.0021) |
| 1/16 | 628 | 0.8332 → 0.8365 (+0.0034) | 0.8807 → 0.8795 (−0.0012) |
| 1/8 | 1,257 | 0.8393 → 0.8437 (+0.0044) | 0.8775 → 0.8812 (+0.0037) |

Every gain is smaller than the seed noise: the SegFormer baseline at 1/8 differs by 0.009 between two seeds. 

The pseudo-label analysis (1/8, round 0) points to three reasons. The top-20% pseudo-labels are almost all correct (0.09% error when DeepLab teaches SegFormer, 0.15% the other way), but the student already gets those pixels nearly as right (0.09% / 0.35% error), and the two models disagree on only 0.01% / 0.22% of them, so there is little new to learn. The drop rule also works against DMT here: DeepLab is overconfident, so when SegFormer teaches it, the "student more confident → weight 0" rule mostly removes correct labels. Finally, there isn't much headroom: going from 1/8 to all labels adds only +0.016–0.019 S-measure.

Binary saliency comes down to one main decision per image (which object is salient), and both models learn it early. FloodNet's 10 classes, small objects and context-dependent classes leave much more to learn from unlabeled images.

---

## Implementation notes

- Pseudo-label confidence is stored as a logit margin m = logit_top − logsumexp(other logits), in float16. sigmoid(m) equals the softmax maximum exactly, so ranking pixels by m is the same as ranking by confidence. Probabilities near 1 saturate: float16 probabilities can't tell confident pixels apart, and the round-1 thresholds lie at m ≈ 3–17. (For 2 classes, m = |logit_fg − logit_bg|.)
- Per-class top-α thresholds come from a streaming histogram of m over the whole unlabeled pool (bin width 0.01). That's a standard way to estimate a percentile without holding every pixel in memory; the kept fractions measured 20.0 / 40.1 / 60.1 / 80.0%.

## Differences from the paper

- **Models:** a CNN + transformer pair instead of two DeepLab-v2s with different initializations. That pair was tried on DUTS only (DeepLab + SWSL weights).
- **Batches:** 8 labeled + 8 pseudo-labeled crops per step, as two separate batches.
- **Loss normalization:** the pseudo-label loss is averaged over kept pseudo-label pixels and added to the labeled loss. The official code averages over all non-ignored pixels together.
- **Schedule:** 4,000 fine-tuning iterations per round at 1/5 of the baseline LR, continuing from the previous round. γ1 = γ2 = 5 (the paper's VOC value).
- **Model selection:** best round by val, with round 0 excluded.
- **Splits:** created nested splits, one per fraction.

## Limitations

- Few seeds: two at 1/32 and 1/8, one at 1/16 and 1/4. The self-training control has one seed. On FloodNet, baselines differ by 0.006–0.008 mIoU between seeds.
- The self-training control changes two things at once (own labels and plain weights), so it can't separate the mutual teacher from the dynamic weights.
- 1/32 on FloodNet: the background class appears in only 3 of the 45 labeled images, and every model scores only 0.06–0.10 IoU on it.
- Splits are nested and fixed, so results for different fractions are not independent.

---

## Reproducing

```bash
conda create -n seg python=3.12 && conda activate seg
pip install -r requirements.txt
```

**FloodNet** (`dmt_FloodNet/`). Get *FloodNet-Supervised_v1.0* from the links in the [official repository](https://github.com/BinaLab/FloodNet-Supervised_v1.0) and extract it to `dmt_FloodNet/data/raw/`. Then:

```bash
cd dmt_FloodNet
python prepare_floodnet.py   # resize to 1024x768 -> data/floodnet/
python make_splits.py        # splits/*.txt
bash experiments.sh          # every reported run, then results.py (README tables + figure)
```

Single runs, for example 1/32:

```bash
python train_supervised.py --split labeled_1-32                                                    # DeepLab baseline
python train_supervised.py --split labeled_1-32 --model segformer_b2 --opt adamw --lr 6e-5 --warmup 1500
python dmt.py --split 1-32                 # DMT (needs both baselines)
python dmt.py --split 1-32 --mode control  # extra-training control
python dmt.py --split 1-32 --mode self     # self-training control
python check_pseudo.py --split 1-8 --teacher deeplabv3plus_r50 --student segformer_b2
```

Add `--seed 1` for the second seed.

**DUTS** (`dmt_DUTS/`). Download DUTS-TR and DUTS-TE from the [official page](http://saliencydetection.net/duts/) ([Wang et al., CVPR 2017](https://openaccess.thecvf.com/content_cvpr_2017/html/Wang_Learning_to_Detect_CVPR_2017_paper.html)) and put them in `dmt_DUTS/data/`, then run `python make_splits.py` and `bash experiments.sh`.

## Layout

```
dmt_FloodNet/   data.py, prepare_floodnet.py, make_splits.py, models.py, metrics.py, engine.py (training loop),
                train_supervised.py, dmt.py (DMT + controls), check_pseudo.py, results.py, experiments.sh, figures/
dmt_DUTS/       the same pipeline for binary saliency
```
