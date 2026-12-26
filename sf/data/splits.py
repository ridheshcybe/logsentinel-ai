"""Contiguous spatial block splits with zero train/test 8-neighbour leakage."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
from scipy.ndimage import binary_dilation

TRAIN = 0
VAL = 1
TEST = 2


def assert_valid_split(split_grid: np.ndarray) -> None:
    """Assert full coverage, disjoint splits, and zero test/train 8-neighbour adjacency."""
    assert split_grid.ndim == 2, f"Expected 2D split_grid, got shape {split_grid.shape}"
    unique = set(np.unique(split_grid).tolist())
    assert unique.issubset({TRAIN, VAL, TEST}), f"Unexpected split labels: {unique}"
    assert TRAIN in unique and VAL in unique and TEST in unique, (
        f"All three splits must be non-empty, got labels {sorted(unique)}"
    )

    train_mask = split_grid == TRAIN
    val_mask = split_grid == VAL
    test_mask = split_grid == TEST

    assert not np.any(train_mask & val_mask), "Overlap between train and val"
    assert not np.any(train_mask & test_mask), "Overlap between train and test"
    assert not np.any(val_mask & test_mask), "Overlap between val and test"
    assert int(train_mask.sum() + val_mask.sum() + test_mask.sum()) == split_grid.size, (
        "Not every pixel is assigned to exactly one split"
    )

    structure = np.ones((3, 3), dtype=bool)
    train_8_nbrs = binary_dilation(train_mask, structure=structure)
    assert not np.any(train_8_nbrs & test_mask), (
        "Spatial leakage detected: test pixel has an 8-neighbour in train"
    )


def make_block_split_grid(
    height: int,
    width: int,
    *,
    block_size: int = 16,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> np.ndarray:
    """Tile (H, W) into contiguous blocks and assign whole blocks to train/val/test."""
    if height < 1 or width < 1:
        raise ValueError(f"Invalid grid shape ({height}, {width})")
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0")

    n_br = math.ceil(height / block_size)
    n_bc = math.ceil(width / block_size)
    n_blocks = n_br * n_bc
    target_test = max(1, round(n_blocks * test_ratio))
    target_val = max(1, round(n_blocks * val_ratio))

    rng = np.random.default_rng(seed)
    corners = [(0, 0), (0, n_bc - 1), (n_br - 1, 0), (n_br - 1, n_bc - 1)]
    r0, c0 = corners[int(rng.integers(0, len(corners)))]

    block_coords = [(br, bc) for br in range(n_br) for bc in range(n_bc)]
    tie = rng.random(len(block_coords))
    order = sorted(
        range(len(block_coords)),
        key=lambda i: (
            max(abs(block_coords[i][0] - r0), abs(block_coords[i][1] - c0)),
            abs(block_coords[i][0] - r0) + abs(block_coords[i][1] - c0),
            float(tie[i]),
        ),
    )

    block_grid = np.full((n_br, n_bc), TRAIN, dtype=np.int8)
    for idx in order[:target_test]:
        br, bc = block_coords[idx]
        block_grid[br, bc] = TEST

    # Assign the 1-block 8-neighbour halo around TEST to VAL to prevent train/test adjacency.
    test_block_mask = block_grid == TEST
    halo_mask = binary_dilation(test_block_mask, structure=np.ones((3, 3), dtype=bool)) & (
        ~test_block_mask
    )
    block_grid[halo_mask] = VAL

    val_count = int((block_grid == VAL).sum())
    if val_count < target_val:
        remaining = [idx for idx in order[target_test:] if block_grid[block_coords[idx]] == TRAIN]
        for idx in remaining[: target_val - val_count]:
            br, bc = block_coords[idx]
            block_grid[br, bc] = VAL

    row_blocks = np.minimum(np.arange(height) // block_size, n_br - 1)
    col_blocks = np.minimum(np.arange(width) // block_size, n_bc - 1)
    split_grid = block_grid[np.ix_(row_blocks, col_blocks)].astype(np.int8, copy=True)

    assert_valid_split(split_grid)
    return split_grid


def spatial_block_split(
    coords: np.ndarray,
    *,
    grid_shape: tuple[int, int] | None = None,
    block_size: int = 16,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Assign pixel coordinates (N, 2) to train/val/test via contiguous spatial blocks."""
    coords_arr = np.asarray(coords, dtype=np.int64)
    assert coords_arr.ndim == 2 and coords_arr.shape[1] == 2, (
        f"Expected coords of shape (N, 2), got {coords_arr.shape}"
    )

    if grid_shape is None:
        height = int(coords_arr[:, 0].max()) + 1
        width = int(coords_arr[:, 1].max()) + 1
    else:
        height, width = grid_shape

    split_grid = make_block_split_grid(
        height,
        width,
        block_size=block_size,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    labels = split_grid[coords_arr[:, 0], coords_arr[:, 1]]
    train_idx = np.flatnonzero(labels == TRAIN)
    val_idx = np.flatnonzero(labels == VAL)
    test_idx = np.flatnonzero(labels == TEST)

    # Explicit coordinate-level disjointness and coverage assertions
    train_set = set(map(tuple, coords_arr[train_idx].tolist()))
    val_set = set(map(tuple, coords_arr[val_idx].tolist()))
    test_set = set(map(tuple, coords_arr[test_idx].tolist()))
    assert train_set.isdisjoint(val_set), "Coordinate overlap between train and val"
    assert train_set.isdisjoint(test_set), "Coordinate overlap between train and test"
    assert val_set.isdisjoint(test_set), "Coordinate overlap between val and test"
    assert len(train_idx) + len(val_idx) + len(test_idx) == len(coords_arr), (
        "Not every coordinate is assigned to exactly one split"
    )

    return {"train": train_idx, "val": val_idx, "test": test_idx}, split_grid


def save_split_map(
    split_grid: np.ndarray,
    output_path: Path = Path("results/split_map.png"),
) -> Path:
    """Save a colour-coded visualization of the spatial block split map."""
    assert_valid_split(split_grid)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    total = split_grid.size
    train_pct = 100.0 * float((split_grid == TRAIN).sum()) / total
    val_pct = 100.0 * float((split_grid == VAL).sum()) / total
    test_pct = 100.0 * float((split_grid == TEST).sum()) / total

    cmap = ListedColormap(["#2b6cb0", "#ecc94b", "#c53030"])
    fig, ax = plt.subplots(figsize=(6, 9))
    ax.imshow(split_grid, cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
    ax.set_title(
        f"Spatial Block Split Map\n"
        f"Train {train_pct:.1f}% | Val {val_pct:.1f}% | Test {test_pct:.1f}%"
    )
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    legend_handles = [
        Patch(facecolor="#2b6cb0", label=f"Train ({train_pct:.1f}%)"),
        Patch(facecolor="#ecc94b", label=f"Val ({val_pct:.1f}%)"),
        Patch(facecolor="#c53030", label=f"Test ({test_pct:.1f}%)"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def main() -> int:
    split_grid = make_block_split_grid(
        512,
        217,
        block_size=16,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=42,
    )
    out = save_split_map(split_grid, Path("results/split_map.png"))
    total = split_grid.size
    for name, label in [("train", TRAIN), ("val", VAL), ("test", TEST)]:
        count = int((split_grid == label).sum())
        print(f"{name}: {count} pixels ({100.0 * count / total:.2f}%)")
    print(f"Saved split map to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
