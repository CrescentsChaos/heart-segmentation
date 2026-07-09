# HN-ResAtten-Net for ACDC (LV / RV / MYO)

Implementation of the **Thesis Revision Proposal** architecture on the ACDC dataset,
with the same train / evaluate / infer / compare workflow as Mamba-SAM.

## Architecture (Thesis Sec. 3.3)

| Component | Description |
|-----------|-------------|
| **N1** | ResAtten-3D-UNet backbone + **Squeeze-and-Excitation** (Residual + SE + 3-D Attention Gates) |
| **N2** | **Nested heads** adapted for ACDC: Head A = MYO+LV scaffold, Head B = RV gated by scaffold; **containment loss** |
| **N3** | **Learned severity head** — regresses normalised RV/MYO/LV volume fractions |

### Ablation variants (thesis Table, configs A–D)

| Variant | Nested heads | Containment loss | Severity head |
|---------|-------------|------------------|---------------|
| A | — | — | — | Baseline ResAtten-SE-3D-UNet |
| B | ✓ | — | — |
| C | ✓ | ✓ | — |
| **D** | ✓ | ✓ | ✓ | **Full HN-ResAtten-Net** (default) |

## Files

```
src/models/hn_resatten_net.py   # N1+N2+N3 model
src/losses_hn_resatten.py       # Dice + wCE + containment + severity
src/data/acdc_patch_dataset.py  # 3-D random patches (96×96×16)
src/volume_inference.py         # sliding-window full-volume prediction
src/train_hn_resatten.py
src/evaluate_hn_resatten.py
src/infer_hn_resatten.py
src/compare_models.py           # side-by-side vs Mamba-SAM
```

## Usage

**Train** (default variant D, 3-D patches):
```powershell
python src/train_hn_resatten.py --epochs 80 --variant D
```

**Evaluate** on test split:
```powershell
python src/evaluate_hn_resatten.py --checkpoint checkpoints/hn_resatten_best.pth
```

**Infer** (saves `*_seg.nii.gz`, per-structure masks, overlay PNG):
```powershell
python src/infer_hn_resatten.py --image testing/patient101/patient101_frame01.nii.gz
```

**Compare with Mamba-SAM**:
```powershell
python src/compare_models.py --split test
```
Writes `checkpoints/model_comparison.md` and `model_comparison.json`.

## Defaults (RTX 3060)

- Patch size: `96×96×16`, batch size `2`
- Checkpoints: `checkpoints/hn_resatten_best.pth`
- Predictions: `checkpoints/predictions_hn/`
