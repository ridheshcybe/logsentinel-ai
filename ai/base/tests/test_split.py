"""T1 tests for ai/base/data/splits.py on real Salinas data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation

from ai.base.config import Config
from ai.base.data.salinas import load_salinas
from ai.base.data.splits import (
    TEST,
    TRAIN,
    format_per_class_split_table,
    per_class_spatial_split,
    save_salinas_split_map,
)


def test_per_class_spatial_split_real_salinas(tmp_path: Path) -> None:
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
    train_idx = splits["train"]
    test_idx = splits["test"]

    print("\n" + format_per_class_split_table(y, train_idx, test_idx))

    # Every class 1..16 has >=1 train and >=1 test pixel
    for c in range(1, 17):
        assert int((y[train_idx] == c).sum()) >= 1
        assert int((y[test_idx] == c).sum()) >= 1

    # Disjointness
    assert set(train_idx.tolist()).isdisjoint(set(test_idx.tolist()))

    # Zero shared 9x9 patch pixels (Chebyshev distance <= 8 => 17x17 dilation)
    train_mask = split_grid == TRAIN
    test_mask = split_grid == TEST
    halo = binary_dilation(train_mask, structure=np.ones((17, 17), dtype=bool))
    assert not np.any(halo & test_mask)

    # Save map
    out = save_salinas_split_map(split_grid, tmp_path / "salinas_split.png")
    assert out.is_file() and out.stat().st_size > 0
