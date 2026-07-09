"""Verify the Mamba-SAM setup end-to-end (run this after installing deps).

Checks, in order:
  1. Selective-scan correctness (pure-PyTorch vs sequential reference).
  2. MONAI preprocessing on real ACDC files + slice/volume datasets.
  3. Real SAM ViT-B checkpoint loads and a full train step runs (loss + grads).
  4. Volumetric prediction + per-class metrics execute.

Uses only a few patients so it finishes in well under a minute.
    python src/verify_setup.py
"""
import glob
import os
import sys
import time

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import torch
from torch.utils.data import DataLoader

from config import get_config, FOREGROUND_CLASSES
from data import ACDCSliceDataset, ACDCVolumeDataset
from data.acdc_dataset import _frame_pairs_for_patient
from losses import DiceCELoss
from metrics import compute_metrics
from models.mamba_sam import DualBranchMambaSAM, download_sam_vit_b
from models.mamba_sam.ssm import self_test as ssm_self_test
from evaluate_mamba_sam import predict_volume


def main():
    print("=" * 60)
    print("[1/4] selective-scan numerical check")
    ssm_self_test()

    cfg = get_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 60)
    print(f"[2/4] data pipeline  (device={device}, img_size={cfg.img_size})")

    train_dirs = sorted(glob.glob(os.path.join(cfg.training_dir, "patient*")))[:4]
    val_dirs = sorted(glob.glob(os.path.join(cfg.testing_dir, "patient*")))[:2]
    train_r = [p for d in train_dirs for p in _frame_pairs_for_patient(d)]
    val_r = [p for d in val_dirs for p in _frame_pairs_for_patient(d)]

    t0 = time.time()
    train_ds = ACDCSliceDataset(train_r, cfg, foreground_only=True, augment=True)
    val_ds = ACDCVolumeDataset(val_r, cfg)
    s = train_ds[0]
    print(f"  train slices {len(train_ds)} built in {time.time()-t0:.1f}s | "
          f"image {tuple(s['image'].shape)} range [{s['image'].min():.2f},"
          f"{s['image'].max():.2f}] | labels {torch.unique(s['label']).tolist()}")

    print("=" * 60)
    print("[3/4] model + one train step")
    sam_ckpt = download_sam_vit_b(cfg.checkpoint_dir)
    model = DualBranchMambaSAM(
        num_classes=cfg.num_classes, img_size=cfg.img_size, sam_checkpoint=sam_ckpt,
        vmamba_dims=cfg.vmamba_dims, vmamba_depths=cfg.vmamba_depths,
        vmamba_patch_stride=cfg.vmamba_patch_stride, mamba_dim=cfg.mamba_dim,
        cba_embed_dim=cfg.cba_embed_dim, cba_heads=cfg.cba_heads,
        d_state=cfg.d_state).to(device)
    tot, tr = model.count_parameters()
    print(f"  params: total {tot/1e6:.2f}M | trainable {tr/1e6:.2f}M "
          f"({100*tr/tot:.1f}%)")

    crit = DiceCELoss(cfg.num_classes)
    opt = torch.optim.AdamW(model.trainable_parameters(), lr=cfg.lr)
    loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=True)
    model.train()
    batch = next(iter(loader))
    img, lab = batch["image"].to(device), batch["label"].to(device)
    with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
        loss, parts = crit(model(img), lab)
    loss.backward()
    ng = sum(1 for p in model.trainable_parameters() if p.grad is not None)
    print(f"  loss {loss.item():.4f} (dice {parts['dice_loss']:.3f} "
          f"ce {parts['ce_loss']:.3f}) | {ng} tensors got grads")
    opt.step()

    print("=" * 60)
    print("[4/4] volumetric prediction + metrics")
    model.eval()
    item = val_ds[0]
    pred = predict_volume(model, item["image"], cfg.img_size, cfg.num_classes, device)
    m = compute_metrics(pred, item["label"].numpy(), FOREGROUND_CLASSES, cfg.spacing)
    print(f"  {item['patient']} vol {tuple(item['image'].shape)} -> "
          + " ".join(f"{k} Dice {v['dice']:.3f}" for k, v in m.items()))
    print("=" * 60)
    print("ALL CHECKS PASSED (metrics are ~0 until the model is trained).")


if __name__ == "__main__":
    main()
