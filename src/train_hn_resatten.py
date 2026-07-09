"""Train HN-ResAtten-Net on ACDC (LV / RV / MYO segmentation).

Implements the thesis revision proposal (HN-ResAtten-Net):
  N1 ResAtten-SE-3D-UNet backbone, N2 nested heads + containment loss,
  N3 learned severity head.

Example:
    python src/train_hn_resatten.py --epochs 80 --variant D
    python src/train_hn_resatten.py --variant A   # baseline ablation
"""
from __future__ import annotations

import argparse
import math
import os
import random
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config import get_config
from data import ACDCPatchDataset, build_records, split_patients
from losses_hn_resatten import HNResAttenLoss
from models.hn_resatten_net import build_hn_resatten


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def lr_lambda_factory(warmup, total):
    def fn(epoch):
        if epoch < warmup:
            return (epoch + 1) / max(1, warmup)
        prog = (epoch - warmup) / max(1, total - warmup)
        return 0.5 * (1 + math.cos(math.pi * prog))
    return fn


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    n_loss = 0
    inter = torch.zeros(4, device=device)
    denom = torch.zeros(4, device=device)
    for batch in loader:
        img = batch["image"].to(device)
        lab = batch["label"].to(device)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            out = model(img)
        with torch.amp.autocast("cuda", enabled=False):
            loss, _ = criterion(out, lab)
        if torch.isfinite(loss):
            total_loss += loss.item()
            n_loss += 1
        pred = out.prediction()
        for c in range(4):
            p, g = (pred == c), (lab == c)
            inter[c] += (p & g).sum()
            denom[c] += p.sum() + g.sum()
    dice = (2 * inter + 1e-5) / (denom + 1e-5)
    avg_loss = total_loss / max(1, n_loss)
    return avg_loss, dice[1:].mean().item(), dice.cpu().numpy()


def main():
    cfg = get_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=cfg.hn_epochs)
    ap.add_argument("--batch-size", type=int, default=cfg.hn_batch_size)
    ap.add_argument("--lr", type=float, default=cfg.hn_lr)
    ap.add_argument("--variant", choices=["A", "B", "C", "D"], default=cfg.hn_variant)
    ap.add_argument("--base-filters", type=int, default=cfg.hn_base_filters)
    ap.add_argument("--patches-per-epoch", type=int, default=cfg.hn_patches_per_epoch)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--resume", type=str, default="")
    args = ap.parse_args()

    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[hn-train] device={device} variant={args.variant}")

    records = build_records(cfg.training_dir, cfg.testing_dir)
    train_r, val_r, _ = split_patients(
        records, cfg.train_ratio, cfg.val_ratio, cfg.split_seed)
    print(f"[hn-train] frames train={len(train_r)} val={len(val_r)}")

    train_ds = ACDCPatchDataset(train_r, cfg, patches_per_epoch=args.patches_per_epoch,
                                augment=True, seed=cfg.seed)
    val_ds = ACDCPatchDataset(val_r, cfg, patches_per_epoch=max(64, len(val_r) * 8),
                              augment=False, seed=cfg.seed + 1)

    train_ld = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          num_workers=cfg.num_workers, drop_last=True,
                          pin_memory=(device.type == "cuda"))
    val_ld = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=cfg.num_workers,
                        pin_memory=(device.type == "cuda"))

    model = build_hn_resatten(
        variant=args.variant, base_filters=args.base_filters).to(device)
    total, trainable = model.count_parameters()
    print(f"[hn-train] params total={total/1e6:.2f}M trainable={trainable/1e6:.2f}M")

    use_nested = args.variant != "A"
    use_severity = args.variant in ("C", "D")
    use_containment = args.variant in ("B", "C", "D")

    criterion = HNResAttenLoss(
        num_classes=cfg.num_classes,
        nest_lambda=cfg.hn_nest_lambda,
        severity_lambda=cfg.hn_severity_lambda,
        use_containment=use_containment,
        use_severity=use_severity,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda_factory(cfg.warmup_epochs, args.epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=(not args.no_amp and device.type == "cuda"))

    start_epoch, best_dice = 0, -1.0
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location=device)
        model.load_state_dict(ck["model"], strict=False)
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        start_epoch = ck["epoch"] + 1
        best_dice = ck.get("best_dice", -1.0)
        print(f"[hn-train] resumed from {args.resume}")

    best_path = cfg.hn_checkpoint
    last_path = best_path.replace("_best.pth", "_last.pth")

    for epoch in range(start_epoch, args.epochs):
        model.train()
        running = 0.0
        n_finite = 0
        for it, batch in enumerate(train_ld):
            img = batch["image"].to(device, non_blocking=True)
            lab = batch["label"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=scaler.is_enabled()):
                out = model(img)
            with torch.amp.autocast("cuda", enabled=False):
                loss, parts = criterion(out, lab)
            if not torch.isfinite(loss):
                print(f"  [warn] e{epoch:03d} it{it+1:04d}: non-finite loss, skipping batch")
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            running += loss.item()
            n_finite += 1
            if (it + 1) % 20 == 0:
                avg = running / max(1, n_finite)
                print(f"  e{epoch:03d} it{it+1:04d}/{len(train_ld)} "
                      f"loss {avg:.4f} dice {parts.get('dice_loss', 0):.3f} "
                      f"ce {parts.get('ce_loss', 0):.3f} "
                      f"nest {parts.get('nest_loss', 0):.3f} "
                      f"sev {parts.get('severity_loss', 0):.3f}")

        scheduler.step()
        val_loss, val_fg, val_per = validate(model, val_ld, criterion, device)
        print(f"[val] epoch {epoch:03d} | loss {val_loss:.4f} | "
              f"mean-fg Dice {val_fg:.4f} | RV {val_per[1]:.3f} "
              f"MYO {val_per[2]:.3f} LV {val_per[3]:.3f}")

        ckpt = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "epoch": epoch,
                "best_dice": best_dice, "variant": args.variant, "config": vars(cfg)}
        torch.save(ckpt, last_path)
        if val_fg > best_dice:
            best_dice = val_fg
            ckpt["best_dice"] = best_dice
            torch.save(ckpt, best_path)
            print(f"[val] new best mean-fg Dice {best_dice:.4f} -> {best_path}")

    print(f"[hn-train] done. best val mean-fg Dice = {best_dice:.4f}")


if __name__ == "__main__":
    main()
