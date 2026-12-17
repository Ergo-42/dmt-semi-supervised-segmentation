from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from metrics import evaluate


def forever(loader):
    """Loop over a DataLoader endlessly (new shuffle every pass)."""
    while True:
        yield from loader


def fit(model, labeled_ds, val_ds, out_dir, iters=20000, bs=8, opt="sgd", lr=0.01, warmup=0,
        eval_every=1000, pseudo_ds=None, weight_fn=None, bs_u=None, device="cuda"):
    """Train for a fixed number of iterations; keep the checkpoint with the best val mIoU.

    Supervised:      fit(model, labeled, val, out_dir)
    DMT:             also pass pseudo_ds (yields image, pseudo_label, teacher_conf) and weight_fn.
                     Pseudo-label pixels set to 255 are ignored. bs_u = pseudo batch size (default: bs).
    warmup:          iterations of linear lr warm-up before the poly decay (0 = none; ~1500 for SegFormer).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.to(device)

    if opt == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    def lr_factor(it):                                    # multiplies the base lr at step `it`
        warm = min(1.0, (it + 1) / warmup) if warmup else 1.0
        return warm * (1 - it / iters) ** 0.9
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)

    def loader(ds, batch_size):
        return forever(DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=4,
                                  drop_last=True, pin_memory=True, persistent_workers=True))

    labeled = loader(labeled_ds, bs)
    pseudo = loader(pseudo_ds, bs_u or bs) if pseudo_ds is not None else None

    best = -1.0
    bar = tqdm(range(1, iters + 1), desc="train")


    for it in bar:
        model.train()
        x, y = next(labeled)
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device, dtype=torch.bfloat16):
            loss = F.cross_entropy(model(x), y)

            if pseudo is not None:
                xu, yu, cu = (t.to(device, non_blocking=True) for t in next(pseudo))
                logits_u = model(xu)
                w = weight_fn(logits_u.detach().float(), yu, cu)          # 0 on ignored pixels
                ce_u = F.cross_entropy(logits_u, yu, ignore_index=255, reduction="none")
                loss = loss + (w * ce_u).sum() / (yu != 255).sum().clamp(min=1)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        bar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")

        if it % eval_every == 0 or it == iters:
            scores = evaluate(model, val_ds)
            print(f"\niter {it}: mIoU {scores['mIoU']:.4f}  pixAcc {scores['pixAcc']:.4f}")
            torch.save(model.state_dict(), out_dir / "last.pt")
            if scores["mIoU"] > best:
                best = scores["mIoU"]
                torch.save(model.state_dict(), out_dir / "best.pt")

    model.load_state_dict(torch.load(out_dir / "best.pt"))     # return the best model, not the last
    return model