"""Sliding-window 3D inference pipeline for multi-modal brain tumor MRI volumes."""

from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path
from typing import Mapping, Sequence

import nibabel as nib
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from src.model import UNet3D
from src.postprocess import probs_to_seg_labels

MODALITIES: tuple[str, ...] = ("t1n", "t1c", "t2w", "t2f")
DEFAULT_VOLUME_SHAPE: tuple[int, int, int] = (240, 240, 155)


def normalize_modality(vol: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Z-score normalize non-zero brain voxels while preserving zero background."""
    out = np.zeros_like(vol, dtype=np.float32)
    mask = vol > 0
    if np.any(mask):
        vals = vol[mask]
        out[mask] = (vals - float(vals.mean())) / max(float(vals.std()), eps)
    return out


def find_case_modality_files(
    test_root: Path,
    case_id: str,
    modalities: Sequence[str] = MODALITIES,
) -> tuple[bool, dict[str, Path], nib.Nifti1Image | None]:
    """Locate non-empty NIfTI files for all modalities of a test case."""
    case_dir: Path | None = test_root / case_id
    if not case_dir.exists():
        matches = [p for p in test_root.rglob(case_id) if p.is_dir()]
        case_dir = matches[0] if matches else None

    mod_paths: dict[str, Path] = {}
    ref_nii: nib.Nifti1Image | None = None

    if case_dir is not None:
        for mod in modalities:
            exact_candidates = [
                case_dir / f"{case_id}_{mod}.nii",
                case_dir / f"{case_id}_{mod}.nii.gz",
                case_dir / f"{case_id}-{mod}.nii",
                case_dir / f"{case_id}-{mod}.nii.gz",
            ]
            hit = next(
                (p for p in exact_candidates if p.exists() and p.stat().st_size > 0),
                None,
            )
            if hit is None:
                glob_hits = sorted(
                    p
                    for p in case_dir.glob(f"*{mod}*.nii*")
                    if p.is_file() and p.stat().st_size > 0
                )
                hit = glob_hits[0] if glob_hits else None

            if hit is not None:
                mod_paths[mod] = hit
                if ref_nii is None:
                    ref_nii = nib.load(hit)

    has_all = (len(mod_paths) == len(modalities)) and (ref_nii is not None)
    return has_all, mod_paths, ref_nii


def load_case_volume(
    mod_paths: Mapping[str, Path],
    modalities: Sequence[str] = MODALITIES,
) -> np.ndarray:
    """Load and normalize all MRI modalities into a `(C, D, H, W)` float32 array."""
    channels = [
        normalize_modality(nib.load(mod_paths[mod]).get_fdata(dtype=np.float32))
        for mod in modalities
    ]
    return np.stack(channels, axis=0)


def _compute_axis_starts(length: int, patch_len: int, stride: int) -> list[int]:
    """Compute sliding-window start indices covering `[0, length)`."""
    if length <= patch_len:
        return [0]
    starts = list(range(0, length - patch_len + 1, stride))
    last = length - patch_len
    if starts[-1] != last:
        starts.append(last)
    return starts


@torch.no_grad()
def predict_volume_sliding_window(
    model: torch.nn.Module,
    image: np.ndarray,
    device: torch.device,
    patch_size: tuple[int, int, int] = (96, 96, 96),
    stride: tuple[int, int, int] = (64, 64, 64),
    batch_size: int = 4,
    use_amp: bool = True,
) -> np.ndarray:
    """Run batched 3D sliding-window inference and average overlapping probabilities."""
    model.eval()
    _, d, h, w = image.shape
    pd, ph, pw = patch_size
    sd, sh, sw = stride

    pad_d = max(0, pd - d)
    pad_h = max(0, ph - h)
    pad_w = max(0, pw - w)
    if pad_d or pad_h or pad_w:
        image_p = np.pad(
            image,
            ((0, 0), (0, pad_d), (0, pad_h), (0, pad_w)),
            mode="constant",
        )
    else:
        image_p = image

    _, dp, hp, wp = image_p.shape
    prob_sum = np.zeros((3, dp, hp, wp), dtype=np.float32)
    count_map = np.zeros((1, dp, hp, wp), dtype=np.float32)

    d_starts = _compute_axis_starts(dp, pd, sd)
    h_starts = _compute_axis_starts(hp, ph, sh)
    w_starts = _compute_axis_starts(wp, pw, sw)

    patches: list[np.ndarray] = []
    coords: list[tuple[int, int, int]] = []
    for z in d_starts:
        for y in h_starts:
            for x in w_starts:
                patches.append(image_p[:, z : z + pd, y : y + ph, x : x + pw])
                coords.append((z, y, x))

    amp_enabled = use_amp and (device.type == "cuda")
    for idx in range(0, len(patches), batch_size):
        batch_arr = np.stack(patches[idx : idx + batch_size], axis=0)
        batch = torch.from_numpy(batch_arr).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=amp_enabled):
            probs = torch.sigmoid(model(batch)).float().cpu().numpy()

        for p_arr, (z, y, x) in zip(probs, coords[idx : idx + batch_size]):
            prob_sum[:, z : z + pd, y : y + ph, x : x + pw] += p_arr
            count_map[:, z : z + pd, y : y + ph, x : x + pw] += 1.0

    return (prob_sum / np.maximum(count_map, 1e-6))[:, :d, :h, :w]


def _load_case_ids(test_dir: Path, test_ids_csv: Path | None) -> list[str]:
    """Resolve test case IDs from CSV manifest or subdirectories in `test_dir`."""
    if test_ids_csv is not None:
        df = pd.read_csv(test_ids_csv)
        id_col = next(
            (
                c
                for c in ("case_id", "id", "BraTS_ID", "subject_id")
                if c in df.columns
            ),
            df.columns[0],
        )
        return [str(x).strip() for x in df[id_col].tolist()]

    return sorted(p.name for p in test_dir.iterdir() if p.is_dir())


def _save_nifti_mask(
    mask: np.ndarray,
    affine: np.ndarray,
    out_path: Path,
) -> None:
    """Save an integer segmentation mask as a compressed `uint8` NIfTI volume."""
    out_img = nib.Nifti1Image(mask.astype(np.uint8), affine)
    out_img.set_data_dtype(np.uint8)
    nib.save(out_img, out_path)


def run_inference(
    checkpoint_path: Path,
    test_dir: Path,
    output_dir: Path,
    test_ids_csv: Path | None = None,
    zip_path: Path | None = None,
    patch_size: tuple[int, int, int] = (96, 96, 96),
    stride: tuple[int, int, int] = (64, 64, 64),
    batch_size: int = 4,
    base_ch: int = 24,
    wt_th: float = 0.65,
    tc_th: float = 0.55,
    et_th: float = 0.55,
    wt_min_vox: int = 80,
    tc_min_vox: int = 150,
    et_min_vox: int = 150,
    device_name: str = "auto",
    clean_output_dir: bool = False,
) -> dict[str, int]:
    """Run end-to-end inference across all test cases and optionally create a ZIP."""
    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not test_dir.exists():
        raise FileNotFoundError(f"Test directory not found: {test_dir}")

    if clean_output_dir and output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = UNet3D(in_channels=len(MODALITIES), out_channels=3, base_ch=base_ch).to(device)
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    case_ids = _load_case_ids(test_dir, test_ids_csv)
    affine_fallback = np.eye(4, dtype=np.float32)

    predicted_cases = 0
    zero_cases = 0
    missing_input_cases = 0

    for cid in tqdm(case_ids, desc="Predicting volumes", unit="case"):
        ok, mod_paths, ref_nii = find_case_modality_files(test_dir, cid)
        out_file = output_dir / f"{cid}.nii.gz"

        if not ok or ref_nii is None:
            missing_input_cases += 1
            zero_cases += 1
            _save_nifti_mask(
                np.zeros(DEFAULT_VOLUME_SHAPE, dtype=np.uint8),
                affine_fallback,
                out_file,
            )
            continue

        try:
            image = load_case_volume(mod_paths)
            probs = predict_volume_sliding_window(
                model=model,
                image=image,
                device=device,
                patch_size=patch_size,
                stride=stride,
                batch_size=batch_size,
            )
            seg = probs_to_seg_labels(
                probs,
                wt_th=wt_th,
                tc_th=tc_th,
                et_th=et_th,
                wt_min_vox=wt_min_vox,
                tc_min_vox=tc_min_vox,
                et_min_vox=et_min_vox,
            )
            if int(seg.sum()) == 0:
                zero_cases += 1
            else:
                predicted_cases += 1
            _save_nifti_mask(seg, ref_nii.affine, out_file)
        except Exception as exc:
            print(f"[WARN] Falling back to empty mask for {cid}: {exc}", flush=True)
            zero_cases += 1
            shape_fb = ref_nii.shape[:3]
            _save_nifti_mask(
                np.zeros(shape_fb, dtype=np.uint8),
                ref_nii.affine,
                out_file,
            )

    if zip_path is not None:
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        if zip_path.exists():
            zip_path.unlink()
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for cid in case_ids:
                nii_file = output_dir / f"{cid}.nii.gz"
                zf.write(nii_file, arcname=f"{cid}.nii.gz")

    return {
        "total": len(case_ids),
        "non_empty": predicted_cases,
        "zero_cases": zero_cases,
        "missing_inputs": missing_input_cases,
    }


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for sliding-window MRI segmentation inference."""
    parser = argparse.ArgumentParser(
        description="Run 3D UNet sliding-window inference on brain tumor MRI volumes."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to trained PyTorch state_dict checkpoint (.pt/.pth).",
    )
    parser.add_argument(
        "--test-dir",
        type=Path,
        required=True,
        help="Directory containing test case subdirectories (<case_id>/).",
    )
    parser.add_argument(
        "--test-ids-csv",
        type=Path,
        default=None,
        help="Optional CSV listing case IDs (e.g., test_case_ids.csv).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/pred_niftis"),
        help="Directory where <case_id>.nii.gz masks will be written.",
    )
    parser.add_argument(
        "--zip-path",
        type=Path,
        default=None,
        help="Optional path to bundle predictions into a submission ZIP file.",
    )
    parser.add_argument(
        "--patch-size",
        type=int,
        nargs=3,
        default=[96, 96, 96],
        metavar=("D", "H", "W"),
        help="3D sliding-window patch size (default: 96 96 96).",
    )
    parser.add_argument(
        "--stride",
        type=int,
        nargs=3,
        default=[64, 64, 64],
        metavar=("SD", "SH", "SW"),
        help="3D sliding-window stride (default: 64 64 64).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Number of patches per inference batch (default: 4).",
    )
    parser.add_argument(
        "--base-ch",
        type=int,
        default=24,
        help="Base channel count for UNet3D (default: 24).",
    )
    parser.add_argument("--wt-th", type=float, default=0.65, help="WT probability threshold.")
    parser.add_argument("--tc-th", type=float, default=0.55, help="TC probability threshold.")
    parser.add_argument("--et-th", type=float, default=0.55, help="ET probability threshold.")
    parser.add_argument("--wt-min-vox", type=int, default=80, help="WT min component voxels.")
    parser.add_argument("--tc-min-vox", type=int, default=150, help="TC min component voxels.")
    parser.add_argument("--et-min-vox", type=int, default=150, help="ET min component voxels.")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Inference device: 'auto', 'cuda', or 'cpu'.",
    )
    parser.add_argument(
        "--clean-output-dir",
        action="store_true",
        help="Clear existing files in --output-dir before writing predictions.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint."""
    args = parse_args()
    summary = run_inference(
        checkpoint_path=args.checkpoint,
        test_dir=args.test_dir,
        output_dir=args.output_dir,
        test_ids_csv=args.test_ids_csv,
        zip_path=args.zip_path,
        patch_size=tuple(args.patch_size),
        stride=tuple(args.stride),
        batch_size=args.batch_size,
        base_ch=args.base_ch,
        wt_th=args.wt_th,
        tc_th=args.tc_th,
        et_th=args.et_th,
        wt_min_vox=args.wt_min_vox,
        tc_min_vox=args.tc_min_vox,
        et_min_vox=args.et_min_vox,
        device_name=args.device,
        clean_output_dir=args.clean_output_dir,
    )
    print(
        f"Completed {summary['total']} cases | "
        f"non_empty={summary['non_empty']} | "
        f"zero_cases={summary['zero_cases']} "
        f"(missing_inputs={summary['missing_inputs']})"
    )


if __name__ == "__main__":
    main()
