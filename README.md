# Pixels to Prognosis — 3D Brain Tumor MRI Segmentation

3D multi-modal brain tumor segmentation pipeline for predicting **Whole Tumor (`WT`)**, **Tumor Core (`TC`)**, and **Enhancing Tumor (`ET`)** sub-regions on co-registered, skull-stripped NIfTI MRI volumes.

## Overview

- **Task**: Multi-label 3D semantic segmentation across 4 MRI modalities (`t1n`, `t1c`, `t2w`, `t2f`).
- **Volume Geometry**: `(240, 240, 155)` voxels at `1.0 × 1.0 × 1.0` mm isotropic spacing.
- **Label Definitions**:
  - `0`: Background
  - `1`: Necrotic / Non-enhancing Tumor Core (`NCR/NET`)
  - `2`: Peritumoral Edema (`ED`)
  - `3`: Enhancing Tumor (`ET`)
- **Evaluated Tumor Sub-regions**:
  - **WT** (Whole Tumor): `{1, 2, 3}`
  - **TC** (Tumor Core): `{1, 3}`
  - **ET** (Enhancing Tumor): `{3}`

## Dataset Notes

- **Training set**: `457` total cases (`356` valid non-empty cases; `101` cases with 0-byte/empty NIfTI files filtered out cleanly during dataset preparation).
- **Test set**: `115` total cases (`99` valid cases; `16` all-4-empty 0-byte cases handled cleanly by emitting all-zero `(240, 240, 155)` `uint8` fallback masks).
- **Intensity Preprocessing**: Per-modality z-score normalization computed strictly over non-zero brain voxels (`vol > 0`), leaving background voxels at `0.0`.

## Architecture & Training

- **Model**: Custom `UNet3D` ([`src/model.py`](src/model.py)) built from `ResBlock3D` blocks using `GroupNorm`, `SiLU` activations, and `ConvTranspose3d` upsampling (`in_channels=4`, `out_channels=3`, `base_ch=24`, `3,202,899` / `~3.20M` trainable parameters).
- **Training Setup**:
  - `(96, 96, 96)` 3D patch sampling (`300` train / `56` validation split from the `356` valid cases) with foreground-biased cropping and random 3D axis flips.
  - Combined Dice + Binary Cross-Entropy loss (`DiceBCELoss3D` / `BCEWithLogitsLoss` + soft Dice).
  - `AdamW` optimizer with `CosineAnnealingLR` and mixed-precision (`float16` AMP) training.

## Validation Results

Full-volume sliding-window evaluation (`patch_size=(96, 96, 96)`, `stride=(64, 64, 64)`) across `20` validation cases achieved **`0.8233` mean Dice** with tuned per-region probability thresholds and connected-component filtering:

| Region | Dice Score | Threshold | Min Component Size (voxels) |
| :--- | :---: | :---: | :---: |
| **WT** (Whole Tumor) | `0.8601` | `0.65` | `80` |
| **TC** (Tumor Core) | `0.8045` | `0.55` | `150` |
| **ET** (Enhancing Tumor) | `0.8053` | `0.55` | `150` |
| **Mean** | **`0.8233`** | — | — |

Post-processing ([`src/postprocess.py`](src/postprocess.py)) also enforces anatomical nesting (`ET ⊆ TC ⊆ WT`) before mapping channels back to integer labels `{0, 1, 2, 3}`.

## Repository Structure

```text
.
├── .gitignore
├── README.md
├── requirements.txt
├── unet3d_glioma_segmentation.ipynb  # Exploration, training, validation, and aligned inference notebook
└── src/
    ├── __init__.py
    ├── model.py                      # ResBlock3D and UNet3D definitions
    ├── postprocess.py                # Thresholding, connected-component filtering, WT/TC/ET nesting
    └── infer.py                      # Sliding-window 3D inference & NIfTI/ZIP export CLI
```

## Installation

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell:
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

## Running Inference

Place your trained PyTorch checkpoint (e.g., `best_model.pt`) and test NIfTI folders locally (checkpoints, `.nii`/`.nii.gz` volumes, and `.zip` archives are excluded by `.gitignore`), then run:

```bash
python -m src.infer \
  --checkpoint path/to/best_model.pt \
  --test-dir path/to/test_inputs \
  --test-ids-csv path/to/test_case_ids.csv \
  --output-dir outputs/pred_niftis \
  --zip-path outputs/predictions.zip
```

### Optional Inference Flags

- `--patch-size 96 96 96` — 3D sliding-window patch dimensions
- `--stride 64 64 64` — sliding-window stride along `(D, H, W)`
- `--batch-size 4` — number of patches per forward pass
- `--wt-th 0.65 --tc-th 0.55 --et-th 0.55` — region probability thresholds
- `--wt-min-vox 80 --tc-min-vox 150 --et-min-vox 150` — minimum 3D connected-component sizes
- `--device auto` — `auto`, `cuda`, or `cpu`
