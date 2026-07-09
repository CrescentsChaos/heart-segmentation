# Mamba-SAM for ACDC Cardiac Segmentation (LV / RV / MYO)

Implementation of the **Dual-Branch Mamba-SAM** model from
*"A Hybrid Mamba-SAM Architecture for Efficient 3D Medical Image Segmentation"*
(Gholipour Shahraki, Rezaeian, Ghasemzadeh, arXiv:2602.00650v1), applied to the
**ACDC** cardiac MRI dataset already present in this repository (`training/`,
`testing/`).

This is the paper's **best-performing proposed model** ("MambaSAM-Base, no neck"),
reported as state-of-the-art on Myocardium (0.910 Dice) and Left Ventricle
(0.971 Dice). It produces a 4-class segmentation that **individually delineates
RV, MYO and LV** (plus background).

## Architecture (paper Sec. 3.1)

```
input slice (1ch MRI, replicated to 3ch)
      │
      ├───────────────► Frozen SAM ViT-B encoder ─► F_sam   (768-d, 1/16)   [generalist, ~90M frozen]
      │                                                        │
      └──► Trainable VMamba encoder ─► F_mamba (384-d, 1/16)   │             [specialist, trainable]
                                            │                  │
                                   Cross-Branch Attention (Q=F_mamba, K,V=F_sam)
                                            │
                              F_fused = F_sam + CBA   (residual)
                                            │
                                     CNN Decoder (4x upsample)
                                            │
                              logits {bg, RV, MYO, LV}  (H×W)
```

* **Selective SSM (Mamba S6).** The VMamba branch uses Mamba's selective scan.
  The official `mamba-ssm` CUDA kernel **cannot be built on native Windows**, so
  `src/models/mamba_sam/ssm.py` ships a **pure-PyTorch selective scan** that is
  numerically verified against a sequential reference (run
  `python src/models/mamba_sam/ssm.py`). If `mamba-ssm` is importable (Linux/WSL)
  it is used automatically.

## Files

```
src/
  config.py                         # all hyper-parameters / paths
  losses.py                         # Dice + Cross-Entropy loss (paper L_total)
  metrics.py                        # per-class Dice / IoU / HD95 (paper Table 1)
  train_mamba_sam.py                # training (AdamW, cosine+warmup, AMP, clip)
  evaluate_mamba_sam.py             # volumetric per-class evaluation table
  infer_mamba_sam.py                # predict a frame -> NIfTI masks + overlay
  data/acdc_dataset.py              # MONAI preprocessing + slice/volume datasets
  models/mamba_sam/
    ssm.py                          # selective scan (verified pure-torch + fallback)
    vmamba.py                       # VMamba specialist encoder (SS2D cross-scan)
    sam_encoder.py                  # frozen SAM ViT-B (flexible image size)
    cross_branch_attention.py       # CBA fusion
    decoder.py                      # CNN decoder
    mamba_sam.py                    # full DualBranchMambaSAM
```

## Setup

```powershell
# 1) CUDA PyTorch first (matches this machine: CUDA 12.1)
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cu121
# 2) the rest
pip install monai==1.4.0 nibabel scipy einops segment-anything tqdm matplotlib
```

The SAM ViT-B checkpoint (~375 MB) is **downloaded automatically** on first run
into `checkpoints/sam_vit_b_01ec64.pth`.

## Verify the setup

```powershell
python src/verify_setup.py
```
Checks the selective scan, the MONAI data pipeline on real ACDC files, a full
train step with the real SAM weights, and volumetric metrics (a few patients,
under a minute).

## Usage

Preprocessing (paper Sec. 3.3): RAS orientation, 1.5 mm isotropic resampling,
0.5–99.5 percentile intensity scaling to [0,1], foreground crop. Patients are
split **70 / 15 / 15 patient-wise** (seed 42) across all 150 ACDC patients.

**Train** (defaults: `img-size 256`, `batch-size 8` — tuned for a 12 GB GPU,
~3–4 min/epoch; ACDC in-plane is ~200–250 px @1.5 mm so 256 avoids upsampling)
```powershell
python src/train_mamba_sam.py --epochs 60
```
Higher-fidelity SAM-1024-style run (slower, ~22 min/epoch on a 3060):
```powershell
python src/train_mamba_sam.py --epochs 60 --img-size 512 --batch-size 4 --grad-accum 4
```
Quick smoke run (few slices):
```powershell
python src/train_mamba_sam.py --epochs 1 --batch-size 4 --limit-train 24
```

**Evaluate** (per-class Dice / IoU / HD95 table on the test split)
```powershell
python src/evaluate_mamba_sam.py --checkpoint checkpoints/mamba_sam_best.pth
```

**Infer** on one frame (writes multi-label + per-structure binary masks)
```powershell
python src/infer_mamba_sam.py --image testing/patient101/patient101_frame01.nii.gz
```

## Notes on hardware / fidelity

* Tuned to fit an **RTX 3060 (12 GB)**: the SAM encoder is frozen and run under
  `no_grad`, AMP is on, and gradient accumulation gives a larger effective batch.
  `--img-size` is configurable (SAM's native size is 1024; pos-embeds are
  interpolated automatically to whatever size you pick).
* **Mamba specialist branch.** Because the fused `mamba-ssm` CUDA kernel is
  unavailable on Windows, the selective scan runs in pure PyTorch. To keep this
  practical on a 3060, the VMamba specialist is a single stage operating directly
  at the 1/16 grid (4-directional SS2D cross-scan, `Dmamba=384`). On a Linux/WSL
  box with `mamba-ssm` installed you can safely enlarge it (add stages via
  `vmamba_dims` / `vmamba_depths` in `src/config.py`).
* The paper trained 50–100+ epochs on H100/A100 GPUs. Expect longer epochs here;
  reduce `--img-size` or `--epochs` for faster turnaround.
* Labels follow the ACDC convention: `1=RV`, `2=MYO`, `3=LV`.
