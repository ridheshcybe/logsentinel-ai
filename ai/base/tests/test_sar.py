"""Gate 3a tests for SAR dB normalization, co-registration check, and MDAS loader."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ai.base.data.sar import (
    check_coregistration,
    linear_to_db,
    load_mdas,
    standardize_sar_db,
)


def test_linear_to_db_values() -> None:
    arr = np.array([0.0, 0.01, 1.0, 10.0], dtype=np.float32)
    db = linear_to_db(arr, clip_min=-30.0, clip_max=5.0)
    assert db.dtype == np.float32
    assert np.isfinite(db).all()
    assert np.isclose(db[0], -30.0)
    assert np.isclose(db[1], -20.0)
    assert np.isclose(db[2], 0.0)
    assert np.isclose(db[3], 5.0)


def test_standardize_sar_db_train_only() -> None:
    rng = np.random.default_rng(42)
    tr = rng.normal(-10.0, 3.0, size=(200, 4)).astype(np.float32)
    te = rng.normal(5.0, 1.0, size=(50, 4)).astype(np.float32)
    tr_s, te_s = standardize_sar_db(tr, te)
    assert np.allclose(tr_s.mean(axis=0), 0.0, atol=1e-5)
    assert np.allclose(tr_s.std(axis=0), 1.0, atol=1e-5)
    assert float(te_s.mean()) > 2.0


def test_check_coregistration_aligned_and_shifted() -> None:
    rng = np.random.default_rng(42)
    sar = rng.normal(0.0, 1.0, size=(64, 64)).astype(np.float32)
    sar[20:30, 20:30] += 5.0

    res_aligned = check_coregistration(sar, sar, max_shift_px=1.0)
    assert res_aligned["passed"] is True
    assert res_aligned["shift_px"] == 0.0

    shifted = np.roll(np.roll(sar, shift=5, axis=0), shift=-3, axis=1)
    res_shifted = check_coregistration(sar, shifted, max_shift_px=1.0)
    assert res_shifted["passed"] is False
    assert res_shifted["shift_px"] >= 4.0


def test_load_mdas_missing_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Missing local MDAS files"):
        load_mdas(tmp_path)
