"""Post-processing utilities for 3D brain tumor segmentation masks."""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def clean_binary_mask(mask: np.ndarray, min_voxels: int = 50) -> np.ndarray:
    """Remove 3D connected components smaller than `min_voxels`."""
    mask = np.asarray(mask, dtype=bool)
    if min_voxels <= 1 or not np.any(mask):
        return mask

    labeled, num_components = ndimage.label(mask)
    if num_components == 0:
        return np.zeros_like(mask, dtype=bool)

    counts = np.bincount(labeled.ravel())
    keep = counts >= min_voxels
    keep[0] = False
    return keep[labeled]


def probs_to_seg_labels(
    probs_3ch: np.ndarray,
    wt_th: float = 0.65,
    tc_th: float = 0.55,
    et_th: float = 0.55,
    wt_min_vox: int = 80,
    tc_min_vox: int = 150,
    et_min_vox: int = 150,
) -> np.ndarray:
    """Convert `[WT, TC, ET]` probabilities into nested integer segmentation labels.

    Args:
        probs_3ch: Probability array of shape `(3, D, H, W)` with channels
            `[WT, TC, ET]`.
        wt_th: Probability threshold for Whole Tumor (`WT`).
        tc_th: Probability threshold for Tumor Core (`TC`).
        et_th: Probability threshold for Enhancing Tumor (`ET`).
        wt_min_vox: Minimum connected-component size for `WT`.
        tc_min_vox: Minimum connected-component size for `TC`.
        et_min_vox: Minimum connected-component size for `ET`.

    Returns:
        `uint8` label volume with values in `{0, 1, 2, 3}`:
        `0 = background`, `1 = NCR/NET (TC without ET)`, `2 = ED (WT without TC)`,
        `3 = ET`. Hierarchical nesting (`ET subseteq TC subseteq WT`) is enforced.
    """
    wt = clean_binary_mask(probs_3ch[0] >= wt_th, min_voxels=wt_min_vox)
    tc = clean_binary_mask(probs_3ch[1] >= tc_th, min_voxels=tc_min_vox)
    et = clean_binary_mask(probs_3ch[2] >= et_th, min_voxels=et_min_vox)

    # Enforce anatomical nesting: ET inside TC inside WT.
    tc = tc & wt
    et = et & tc & wt

    seg = np.zeros(wt.shape, dtype=np.uint8)
    seg[wt] = 2
    seg[tc] = 1
    seg[et] = 3
    return seg
