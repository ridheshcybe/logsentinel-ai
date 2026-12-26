"""Unit tests for sf.scripts.run_gate0."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sf.scripts.run_gate0 import format_gate0_table, run_gate0


def test_run_gate0_end_to_end_synthetic(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    height, width, bands, num_classes = 64, 64, 204, 16
    coords = np.indices((height, width), dtype=np.int64).reshape(2, -1).T
    y = rng.integers(1, num_classes + 1, size=height * width, dtype=np.int64)
    centers = rng.normal(0.0, 2.0, size=(num_classes, bands)).astype(np.float32)
    X = centers[y - 1] + rng.normal(0.0, 0.5, size=(height * width, bands)).astype(
        np.float32
    )

    gate0 = run_gate0(
        X,
        y,
        coords,
        grid_shape=(height, width),
        block_size=16,
        num_classes=num_classes,
        seed=42,
        overfit_steps=200,
        shuffle_steps=20,
        cnn_steps=20,
        results_dir=tmp_path,
    )

    out_path = tmp_path / "gate0.json"
    assert out_path.is_file()
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved == gate0

    for key in ("overfit", "shuffle", "leakage", "baseline_oa", "cnn_oa", "all_passed"):
        assert key in saved

    table = format_gate0_table(saved)
    expected_verdict = "GATE 0: PASSED" if saved["all_passed"] else "GATE 0: FAILED"
    assert expected_verdict in table

    failed = dict(saved)
    failed["all_passed"] = False
    assert "GATE 0: FAILED" in format_gate0_table(failed)
