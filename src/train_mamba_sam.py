"""Train Dual-Branch Mamba-SAM on ACDC (LV / RV / MYO segmentation).

Training recipe follows the paper (Sec. 3.4): AdamW, cosine annealing after a
linear warm-up, Dice + Cross-Entropy loss, AMP, gradient clipping (max-norm 1.0),
best checkpoint chosen by validation Dice.

Example:
    python src/train_mamba_sam.py --epochs 60 --batch-size 4 --img-size 512
"""
from __future__ import annotations

import argparse
import math
import os
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import get_config, FOREGROUND_CLASSES
from data import ACDCSliceDataset, build_records, split_patients
from losses import DiceCELoss
from models.mamba_sam import DualBranchMambaSAM, download_sam_vit_b


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def lr_lambda_factory(warmup, total):
    def fn(epoch):
        if epoch < warmup:
            return (epoch + 1) / max(1, warmup)
        prog = (epoch - warmup) / max(1, total - warmup)
        return 0.5 * (1 + math.cos(math.pi * prog))
    return fn


@torch.no_grad()
def validate(model, loader, num_classes, device):
    """Mean foreground Dice over validation slices (for checkpoint selection)."""
    model.eval()
    inter = torch.zeros(num_classes, device=device)
    denom = torch.zeros(num_classes, device=device)
    for batch in loader:
        img = batch["image"].to(device)
        lab = batch["label"].to(device)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            logits = model(img)
        pred = logits.argmax(1)
        for c in range(num_classes):
            p, g = (pred == c), (lab == c)
            inter[c] += (p & g).sum()
            denom[c] += p.sum() + g.sum()
    dice = (2 * inter + 1e-5) / (denom + 1e-5)
    fg = dice[1:].mean().item()
    return fg, dice.cpu().numpy()


def main():
    cfg = get_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=cfg.epochs)
    ap.add_argument("--batch-size", type=int, default=cfg.batch_size)
    ap.add_argument("--grad-accum", type=int, default=cfg.grad_accum)
    ap.add_argument("--lr", type=float, default=cfg.lr)
    ap.add_argument("--img-size", type=int, default=cfg.img_size)
    ap.add_argument("--num-workers", type=int, default=cfg.num_workers)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--limit-train", type=int, default=0,
                    help="debug: cap number of training slices (0 = all)")
    ap.add_argument("--resume", type=str, default="")
    args = ap.parse_args()

    cfg.epochs = args.epochs
    cfg.batch_size = args.batch_size
    cfg.grad_accum = args.grad_accum
    cfg.lr = args.lr
    cfg.img_size = args.img_size
    cfg.num_workers = args.num_workers
    cfg.amp = not args.no_amp

    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] device = {device}")

    sam_ckpt = download_sam_vit_b(cfg.checkpoint_dir)

    records = build_records(cfg.training_dir, cfg.testing_dir)
    train_r, val_r, test_r = split_patients(
        records, cfg.train_ratio, cfg.val_ratio, cfg.split_seed)
    print(f"[train] frames -> train {len(train_r)} | val {len(val_r)} | test {len(test_r)}")

    train_ds = ACDCSliceDataset(train_r, cfg, foreground_only=True, augment=True)
    val_ds = ACDCSliceDataset(val_r, cfg, foreground_only=True, augment=False)
    if args.limit_train:
        train_ds.index = train_ds.index[:args.limit_train]
    print(f"[train] slices  -> train {len(train_ds)} | val {len(val_ds)}")

    train_ld = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                          num_workers=cfg.num_workers, drop_last=True,
                          pin_memory=(device.type == "cuda"))
    val_ld = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False,
                        num_workers=cfg.num_workers,
                        pin_memory=(device.type == "cuda"))

    model = DualBranchMambaSAM(
        num_classes=cfg.num_classes, img_size=cfg.img_size,
        sam_checkpoint=sam_ckpt, mamba_dim=cfg.mamba_dim,
        cba_embed_dim=cfg.cba_embed_dim, cba_heads=cfg.cba_heads,
        vmamba_depths=cfg.vmamba_depths, vmamba_dims=cfg.vmamba_dims,
        vmamba_patch_stride=cfg.vmamba_patch_stride, d_state=cfg.d_state).to(device)
    total, trainable = model.count_parameters()
    print(f"[train] params: total {total/1e6:.2f}M | trainable {trainable/1e6:.2f}M "
          f"({100*trainable/total:.1f}%)")

    criterion = DiceCELoss(cfg.num_classes, ce_lambda=cfg.dice_ce_lambda)
    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=cfg.lr,
                                  weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda_factory(cfg.warmup_epochs, cfg.epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp and device.type == "cuda")

    start_epoch, best_dice = 0, -1.0
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location=device)
        model.load_state_dict(ck["model"], strict=False)
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        start_epoch = ck["epoch"] + 1
        best_dice = ck.get("best_dice", -1.0)
        print(f"[train] resumed from {args.resume} @ epoch {start_epoch}")

    best_path = os.path.join(cfg.checkpoint_dir, "mamba_sam_best.pth")
    last_path = os.path.join(cfg.checkpoint_dir, "mamba_sam_last.pth")

    for epoch in range(start_epoch, cfg.epochs):
        model.train()
        running = 0.0
        optimizer.zero_grad(set_to_none=True)
        for it, batch in enumerate(train_ld):
            img = batch["image"].to(device, non_blocking=True)
            lab = batch["label"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=scaler.is_enabled()):
                logits = model(img)
                loss, parts = criterion(logits, lab)
                loss = loss / cfg.grad_accum
            scaler.scale(loss).backward()

            if (it + 1) % cfg.grad_accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.trainable_parameters(),
                                               cfg.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            running += loss.item() * cfg.grad_accum
            if (it + 1) % 20 == 0:
                print(f"  e{epoch:03d} it{it+1:04d}/{len(train_ld)} "
                      f"loss {running/(it+1):.4f} (dice {parts['dice_loss']:.3f} "
                      f"ce {parts['ce_loss']:.3f})")

        scheduler.step()
        val_fg, val_per = validate(model, val_ld, cfg.num_classes, device)
        print(f"[val] epoch {epoch:03d} | mean-fg Dice {val_fg:.4f} | "
              f"RV {val_per[1]:.3f} MYO {val_per[2]:.3f} LV {val_per[3]:.3f} | "
              f"lr {scheduler.get_last_lr()[0]:.2e}")

        ckpt = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "epoch": epoch,
                "best_dice": best_dice, "config": vars(cfg)}
        torch.save(ckpt, last_path)
        if val_fg > best_dice:
            best_dice = val_fg
            ckpt["best_dice"] = best_dice
            torch.save(ckpt, best_path)
            print(f"[val] new best mean-fg Dice {best_dice:.4f} -> saved {best_path}")

    print(f"[train] done. best val mean-fg Dice = {best_dice:.4f}")


if __name__ == "__main__":
    main()
