"""Local Indian Pines hyperspectral dataset loader for Gate 1."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import scipy.io as sio
from tqdm import tqdm


def load_indian_pines(
    path_cube: Path = Path("ai/base/data/raw/indian_pines/Indian_pines_corrected.mat"),
    path_gt: Path = Path("ai/base/data/raw/indian_pines/Indian_pines_gt.mat"),
    *,
    drop_background: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load Indian_pines_corrected.mat and Indian_pines_gt.mat.

    Returns:
        X: float32 array of shape (N, 200)
        y: int64 array of shape (N,)
        coords: int64 array of shape (N, 2) with (row, col) pixel coordinates
    """
    cube_mat = sio.loadmat(path_cube)
    gt_mat = sio.loadmat(path_gt)

    if "indian_pines_corrected" not in cube_mat:
        raise KeyError(f"Expected key 'indian_pines_corrected' in {path_cube}")
    if "indian_pines_gt" not in gt_mat:
        raise KeyError(f"Expected key 'indian_pines_gt' in {path_gt}")

    cube = np.asarray(cube_mat["indian_pines_corrected"])
    gt = np.asarray(gt_mat["indian_pines_gt"])

    assert cube.ndim == 3, f"Expected 3D cube, got shape {cube.shape}"
    assert cube.shape[2] == 200, f"Expected 200 bands, got {cube.shape[2]}"
    assert gt.ndim == 2, f"Expected 2D ground truth map, got shape {gt.shape}"
    assert gt.shape == cube.shape[:2], (
        f"Ground truth shape {gt.shape} does not match cube spatial shape {cube.shape[:2]}"
    )

    height, width, num_bands = cube.shape
    X = np.empty((height * width, num_bands), dtype=np.float32)
    for b in tqdm(
        range(num_bands),
        desc="loading IP bands",
        file=sys.stderr,
        disable=not sys.stderr.isatty(),
    ):
        X[:, b] = cube[:, :, b].reshape(-1)
    y = gt.reshape(height * width).astype(np.int64, copy=False)
    coords = np.indices((height, width), dtype=np.int64).reshape(2, -1).T

    assert np.isfinite(X).all(), "Indian Pines cube contains NaN or inf values"
    y_min = int(y.min())
    y_max = int(y.max())
    assert 0 <= y_min and y_max <= 16, (
        f"Ground truth labels must be in [0, 16], got [{y_min}, {y_max}]"
    )

    if drop_background:
        mask = y > 0
        X = X[mask]
        y = y[mask]
        coords = coords[mask]

    return X, y, coords
