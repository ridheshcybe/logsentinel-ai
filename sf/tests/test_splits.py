"""Unit tests for sf.data.splits."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from sf.data.splits import (
    TEST,
    TRAIN,
    VAL,
    assert_valid_split,
    make_block_split_grid,
    save_split_map,
    spatial_block_split,
)


def _has_train_test_8_neighbor(split_grid: np.ndarray) -> bool:
    test_coords = np.argwhere(split_grid == TEST)
    height, width = split_grid.shape
    for r, c in test_coords:
        r0, r1 = max(0, r - 1), min(height, r + 2)
        c0, c1 = max(0, c - 1), min(width, c + 2)
        if np.any(split_grid[r0:r1, c0:c1] == TRAIN):
            return True
    return False


def test_splits_disjointness_and_no_8_neighbor_leakage() -> None:
    for shape in [(512, 217), (64, 64)]:
        height, width = shape
        coords = np.indices((height, width), dtype=np.int64).reshape(2, -1).T
        indices, split_grid = spatial_block_split(
            coords,
            grid_shape=shape,
            block_size=16,
            train_ratio=0.70,
            val_ratio=0.15,
            test_ratio=0.15,
            seed=42,
        )
        assert_valid_split(split_grid)
        assert not _has_train_test_8_neighbor(split_grid)

        s_train = set(indices["train"].tolist())
        s_val = set(indices["val"].tolist())
        s_test = set(indices["test"].tolist())
        assert s_train.isdisjoint(s_val)
        assert s_train.isdisjoint(s_test)
        assert s_val.isdisjoint(s_test)


def test_splits_coverage() -> None:
    height, width = 512, 217
    coords = np.indices((height, width), dtype=np.int64).reshape(2, -1).T
    indices, split_grid = spatial_block_split(
        coords,
        grid_shape=(height, width),
        block_size=16,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=42,
    )

    all_idx = np.concatenate([indices["train"], indices["val"], indices["test"]])
    assert len(all_idx) == height * width
    assert np.array_equal(np.sort(all_idx), np.arange(height * width))

    total = split_grid.size
    train_frac = float((split_grid == TRAIN).sum()) / total
    val_frac = float((split_grid == VAL).sum()) / total
    test_frac = float((split_grid == TEST).sum()) / total
    assert abs(train_frac + val_frac + test_frac - 1.0) < 1e-12
    assert 0.55 <= train_frac <= 0.85
    assert 0.05 <= val_frac <= 0.30
    assert 0.05 <= test_frac <= 0.25


def test_splits_determinism_seed_42() -> None:
    height, width = 512, 217
    coords = np.indices((height, width), dtype=np.int64).reshape(2, -1).T

    idx1, grid1 = spatial_block_split(coords, grid_shape=(height, width), seed=42)
    idx2, grid2 = spatial_block_split(coords, grid_shape=(height, width), seed=42)

    assert np.array_equal(grid1, grid2)
    for key in ("train", "val", "test"):
        assert np.array_equal(idx1[key], idx2[key])


def test_save_split_map_creates_png(tmp_path: Path) -> None:
    split_grid = make_block_split_grid(128, 128, block_size=16, seed=42)
    out = save_split_map(split_grid, tmp_path / "split_map.png")
    assert out.is_file()
    assert out.stat().st_size > 0
