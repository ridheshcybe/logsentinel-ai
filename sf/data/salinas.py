"""Local Salinas hyperspectral dataset loader for SentinelFusion Gate 0."""

from __future__ import annotations

import sys

import numpy as np
import scipy.io as sio
from tqdm import tqdm

from sf.config import Config


def load_salinas(
    cfg: Config | None = None,
    *,
    drop_background: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load Salinas_corrected.mat and Salinas_gt.mat from local Config paths.

    Returns:
        X: float32 array of shape (N, 204)
        y: int64 array of shape (N,)
        coords: int64 array of shape (N, 2) with (row, col) pixel coordinates
    """
    config = cfg if cfg is not None else Config()

    cube_mat = sio.loadmat(config.salinas_cube_path)
    gt_mat = sio.loadmat(config.salinas_gt_path)

    if "salinas_corrected" not in cube_mat:
        raise KeyError(
            f"Expected key 'salinas_corrected' in {config.salinas_cube_path}"
        )
    if "salinas_gt" not in gt_mat:
        raise KeyError(f"Expected key 'salinas_gt' in {config.salinas_gt_path}")

    cube = np.asarray(cube_mat["salinas_corrected"])
    gt = np.asarray(gt_mat["salinas_gt"])

    assert cube.ndim == 3, f"Expected 3D cube, got shape {cube.shape}"
    assert cube.shape[2] == 204, f"Expected 204 bands, got {cube.shape[2]}"
    assert gt.ndim == 2, f"Expected 2D ground truth map, got shape {gt.shape}"
    assert gt.shape == cube.shape[:2], (
        f"Ground truth shape {gt.shape} does not match cube spatial shape {cube.shape[:2]}"
    )

    height, width, num_bands = cube.shape
    X = np.empty((height * width, num_bands), dtype=np.float32)
    for b in tqdm(
        range(num_bands),
        desc="loading bands",
        file=sys.stderr,
        disable=not sys.stderr.isatty(),
    ):
        X[:, b] = cube[:, :, b].reshape(-1)
    y = gt.reshape(height * width).astype(np.int64, copy=False)
    coords = np.indices((height, width), dtype=np.int64).reshape(2, -1).T

    assert np.isfinite(X).all(), "Salinas cube contains NaN or inf values"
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


def class_counts(y: np.ndarray) -> dict[int, int]:
    """Return sorted mapping of class label to pixel count."""
    labels, counts = np.unique(y, return_counts=True)
    return {int(label): int(count) for label, count in zip(labels, counts)}


def format_class_count_table(counts: dict[int, int]) -> str:
    """Format per-class pixel counts as a readable table."""
    lines = ["class | count", "------+------"]
    total = 0
    for label in sorted(counts):
        count = counts[label]
        total += count
        lines.append(f"{label:5d} | {count:5d}")
    lines.append("------+------")
    lines.append(f"total | {total:5d}")
    return "\n".join(lines)


def main() -> int:
    X, y, coords = load_salinas(Config(), drop_background=True)
    counts = class_counts(y)
    band_means = X.mean(axis=0)

    print(f"X: shape={X.shape}, dtype={X.dtype}")
    print(f"y: shape={y.shape}, dtype={y.dtype}")
    print(f"coords: shape={coords.shape}, dtype={coords.dtype}")
    print(
        f"band_mean_min={float(band_means.min()):.6f}, "
        f"band_mean_max={float(band_means.max()):.6f}"
    )
    print(f"num_classes={len(counts)}")
    print(format_class_count_table(counts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
