"""Unit tests for sf.baseline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sf.baseline import run_baseline


def test_run_baseline_writes_valid_metrics(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    height, width, bands = 64, 64, 204
    coords = np.indices((height, width), dtype=np.int64).reshape(2, -1).T

    # 4 spatially uniform classes so both train and test have all classes.
    y = ((coords[:, 0] // 8) % 2) * 2 + ((coords[:, 1] // 8) % 2) + 1
    y = y.astype(np.int64)
    centers = rng.normal(0.0, 2.0, size=(4, bands)).astype(np.float32)
    X = centers[y - 1] + rng.normal(0.0, 0.5, size=(height * width, bands)).astype(np.float32)

    out_path = tmp_path / "baseline.json"
    metrics = run_baseline(
        X,
        y,
        coords,
        grid_shape=(height, width),
        block_size=16,
        n_components=30,
        seed=42,
        output_path=out_path,
    )

    assert out_path.is_file()
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved == metrics

    assert 0.0 <= saved["train_oa"] <= 1.0
    assert 0.0 <= saved["test_oa"] <= 1.0
    assert 0.0 <= saved["test_macro_f1"] <= 1.0

    cm = np.asarray(saved["confusion_matrix"])
    assert cm.shape == (len(saved["labels"]), len(saved["labels"]))
    assert int(cm.sum()) == saved["n_test"]
