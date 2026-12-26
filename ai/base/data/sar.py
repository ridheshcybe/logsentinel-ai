"""Gate 3a: SAR dB normalization, train-only standardization, co-registration check, and MDAS loader."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np


def linear_to_db(
    intensity: np.ndarray,
    *,
    eps: float = 1e-6,
    clip_min: float = -30.0,
    clip_max: float = 5.0,
) -> np.ndarray:
    """Convert linear SAR intensity/backscatter to dB (float32), clipped to [clip_min, clip_max]."""
    arr = np.asarray(intensity, dtype=np.float32)
    db = 10.0 * np.log10(np.maximum(arr, np.float32(eps)))
    db = np.clip(db, np.float32(clip_min), np.float32(clip_max)).astype(np.float32, copy=False)
    assert np.isfinite(db).all(), "SAR dB conversion produced NaN or inf values"
    return db


def standardize_sar_db(
    X_train_db: np.ndarray,
    X_test_db: np.ndarray,
    *,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel z-score standardization fit strictly on TRAIN split only."""
    tr = np.asarray(X_train_db, dtype=np.float32)
    te = np.asarray(X_test_db, dtype=np.float32)
    mean = tr.mean(axis=0, keepdims=True)
    std = np.maximum(tr.std(axis=0, keepdims=True), np.float32(eps))
    return (tr - mean) / std, (te - mean) / std


def estimate_subpixel_shift(ref_img: np.ndarray, mov_img: np.ndarray) -> tuple[float, float]:
    """Estimate (dy, dx) translation between two 2D images via FFT phase correlation."""
    ref = np.asarray(ref_img, dtype=np.float32)
    mov = np.asarray(mov_img, dtype=np.float32)
    assert ref.ndim == 2 and mov.ndim == 2, "Expected 2D grayscale images"
    assert ref.shape == mov.shape, f"Shape mismatch: {ref.shape} vs {mov.shape}"

    f_ref = np.fft.fft2(ref - ref.mean())
    f_mov = np.fft.fft2(mov - mov.mean())
    cross_power = f_ref * np.conj(f_mov)
    denom = np.maximum(np.abs(cross_power), 1e-12)
    corr = np.fft.ifft2(cross_power / denom).real

    peak_y, peak_x = np.unravel_index(int(np.argmax(corr)), corr.shape)
    height, width = ref.shape
    dy = float(peak_y - height if peak_y > height // 2 else peak_y)
    dx = float(peak_x - width if peak_x > width // 2 else peak_x)
    return dy, dx


def check_coregistration(
    sar_img: np.ndarray,
    opt_img: np.ndarray,
    *,
    max_shift_px: float = 1.0,
) -> dict[str, object]:
    """Verify SAR and optical 2D rasters are co-registered within max_shift_px."""
    dy, dx = estimate_subpixel_shift(sar_img, opt_img)
    shift_px = float(math.hypot(dy, dx))
    passed = shift_px <= max_shift_px
    return {
        "passed": passed,
        "dy": dy,
        "dx": dx,
        "shift_px": shift_px,
        "max_shift_px": float(max_shift_px),
    }


def load_mdas(
    data_dir: Path = Path("ai/base/data/raw/mdas"),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load local MDAS arrays (mdas_sar.npy, mdas_opt.npy, mdas_gt.npy) with no network calls."""
    sar_path = data_dir / "mdas_sar.npy"
    opt_path = data_dir / "mdas_opt.npy"
    gt_path = data_dir / "mdas_gt.npy"
    missing = [p for p in (sar_path, opt_path, gt_path) if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing local MDAS files: " + ", ".join(str(p) for p in missing)
        )
    sar = np.load(sar_path).astype(np.float32, copy=False)
    opt = np.load(opt_path).astype(np.float32, copy=False)
    gt = np.load(gt_path).astype(np.int64, copy=False)
    assert sar.shape[:2] == opt.shape[:2] == gt.shape, "MDAS spatial shapes must match"
    return sar, opt, gt
