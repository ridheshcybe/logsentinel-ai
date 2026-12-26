"""T1: Per-class spatial split with 9-column buffer and zero 9x9 patch overlap."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
from scipy.ndimage import binary_dilation

from ai.base.config import Config
from ai.base.data.salinas import load_salinas

UNASSIGNED = -1
TRAIN = 0
TEST = 1


def per_class_spatial_split(
    y: np.ndarray,
    coords: np.ndarray,
    *,
    grid_shape: tuple[int, int] = (512, 217),
    train_ratio: float = 0.70,
    buffer_cols: int = 9,
    patch_size: int = 9,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Split each class 1..16 spatially by (col, row) with buffer and 9x9 patch disjointness.

    For each class c:
      - Sort pixels by (col, row).
      - Candidate train = first 70%, candidate test = last 30%.
      - Drop pixels within `buffer_cols` columns of the boundary on both sides.
    Then drop any test pixels whose 9x9 patch overlaps any train pixel's 9x9 patch
    (Chebyshev distance <= patch_size - 1 = 8).
    """
    y_arr = np.asarray(y, dtype=np.int64)
    coords_arr = np.asarray(coords, dtype=np.int64)
    assert y_arr.ndim == 1 and coords_arr.shape == (len(y_arr), 2)

    train_list: list[int] = []
    test_list: list[int] = []
    classes = sorted(set(np.unique(y_arr).tolist()))

    for c in classes:
        cls_idx = np.flatnonzero(y_arr == c)
        rows = coords_arr[cls_idx, 0]
        cols = coords_arr[cls_idx, 1]
        order = np.lexsort((rows, cols))  # sort by col, then row
        cls_idx_sorted = cls_idx[order]
        cols_sorted = cols[order]

        k = int(train_ratio * len(cls_idx_sorted))
        k = max(1, min(k, len(cls_idx_sorted) - 1))
        boundary_col = int(cols_sorted[k])

        cand_train = cls_idx_sorted[:k]
        cand_test = cls_idx_sorted[k:]

        if buffer_cols > 0:
            train_keep = cand_train[
                np.abs(coords_arr[cand_train, 1] - boundary_col) > buffer_cols
            ]
            test_keep = cand_test[
                np.abs(coords_arr[cand_test, 1] - boundary_col) > buffer_cols
            ]
        else:
            train_keep = cand_train
            test_keep = cand_test

        train_list.extend(train_keep.tolist())
        test_list.extend(test_keep.tolist())

    height, width = grid_shape
    train_idx = np.asarray(train_list, dtype=np.int64)
    test_idx = np.asarray(test_list, dtype=np.int64)

    train_mask = np.zeros((height, width), dtype=bool)
    train_mask[coords_arr[train_idx, 0], coords_arr[train_idx, 1]] = True

    # Two 9x9 patches centered at p1, p2 share a pixel iff Chebyshev distance <= 8.
    dil_size = 2 * (patch_size - 1) + 1  # 17 for patch_size=9
    patch_halo = binary_dilation(train_mask, structure=np.ones((dil_size, dil_size), dtype=bool))

    # Drop any test pixels whose 9x9 patch overlaps a train pixel's 9x9 patch.
    test_ok = ~patch_halo[coords_arr[test_idx, 0], coords_arr[test_idx, 1]]
    test_idx = test_idx[test_ok]

    split_grid = np.full((height, width), UNASSIGNED, dtype=np.int8)
    split_grid[coords_arr[train_idx, 0], coords_arr[train_idx, 1]] = TRAIN
    split_grid[coords_arr[test_idx, 0], coords_arr[test_idx, 1]] = TEST

    # Final strict assertions
    assert_valid_per_class_split(y_arr, train_idx, test_idx, split_grid, patch_size=patch_size)
    return {"train": train_idx, "test": test_idx}, split_grid


def assert_valid_per_class_split(
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    split_grid: np.ndarray,
    *,
    patch_size: int = 9,
) -> None:
    """Assert class coverage, disjointness, and zero shared 9x9 patch pixels."""
    train_set = set(train_idx.tolist())
    test_set = set(test_idx.tolist())
    assert train_set.isdisjoint(test_set), "train and test indices overlap"

    train_mask = split_grid == TRAIN
    test_mask = split_grid == TEST
    assert not np.any(train_mask & test_mask), "train and test pixel masks overlap"

    dil_size = 2 * (patch_size - 1) + 1
    patch_halo = binary_dilation(train_mask, structure=np.ones((dil_size, dil_size), dtype=bool))
    assert not np.any(patch_halo & test_mask), (
        f"Leakage: train and test share {patch_size}x{patch_size} patch pixels"
    )

    for c in range(1, 17):
        n_tr = int((y[train_idx] == c).sum())
        n_te = int((y[test_idx] == c).sum())
        assert n_tr >= 1, f"Class {c} has 0 train pixels"
        assert n_te >= 1, f"Class {c} has 0 test pixels"


def format_per_class_split_table(
    y: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
) -> str:
    """Format per-class train/test/dropped pixel counts."""
    lines = ["class | train |  test | dropped", "------+-------+-------+--------"]
    tot_tr = tot_te = tot_dr = 0
    for c in sorted(set(np.unique(y).tolist())):
        n_all = int((y == c).sum())
        n_tr = int((y[train_idx] == c).sum())
        n_te = int((y[test_idx] == c).sum())
        n_dr = n_all - n_tr - n_te
        tot_tr += n_tr
        tot_te += n_te
        tot_dr += n_dr
        lines.append(f"{c:5d} | {n_tr:5d} | {n_te:5d} | {n_dr:7d}")
    lines.append("------+-------+-------+--------")
    lines.append(f"total | {tot_tr:5d} | {tot_te:5d} | {tot_dr:7d}")
    return "\n".join(lines)


def save_salinas_split_map(
    split_grid: np.ndarray,
    output_path: Path = Path("ai/base/results/salinas_split.png"),
) -> Path:
    """Save colour-coded per-class spatial split map."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmap = ListedColormap(["#e2e8f0", "#2b6cb0", "#c53030"])
    fig, ax = plt.subplots(figsize=(6, 9))
    ax.imshow(split_grid + 1, cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
    n_tr = int((split_grid == TRAIN).sum())
    n_te = int((split_grid == TEST).sum())
    ax.set_title(f"Salinas Per-Class Spatial Split\nTrain={n_tr} | Test={n_te}")
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")
    handles = [
        Patch(facecolor="#e2e8f0", label="Background / Dropped"),
        Patch(facecolor="#2b6cb0", label=f"Train ({n_tr})"),
        Patch(facecolor="#c53030", label=f"Test ({n_te})"),
    ]
    ax.legend(handles=handles, loc="upper right", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def main() -> int:
    cfg = Config()
    _, y, coords = load_salinas(cfg, drop_background=True)
    splits, split_grid = per_class_spatial_split(
        y,
        coords,
        grid_shape=(512, 217),
        train_ratio=cfg.train_ratio,
        buffer_cols=cfg.buffer_cols,
        patch_size=cfg.patch_size,
    )
    print(format_per_class_split_table(y, splits["train"], splits["test"]))
    out = save_salinas_split_map(split_grid, cfg.results_dir / "salinas_split.png")
    print(f"Saved split map to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
