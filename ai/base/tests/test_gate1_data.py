"""Gate 1 T1 tests for AVIRIS wavelengths and Indian Pines loader."""

from __future__ import annotations

import numpy as np

from ai.base.data.indian_pines import load_indian_pines
from ai.base.data.wavelengths import (
    INDIAN_PINES_WAVELENGTHS_NM,
    SALINAS_WAVELENGTHS_NM,
    normalize_wavelengths,
)


def test_wavelength_tables() -> None:
    for wl, expected_len in [
        (SALINAS_WAVELENGTHS_NM, 204),
        (INDIAN_PINES_WAVELENGTHS_NM, 200),
    ]:
        assert wl.shape == (expected_len,)
        assert wl.dtype == np.float32
        assert np.all(np.diff(wl) > 0)
        assert float(wl.min()) >= 380.0 and float(wl.max()) <= 2520.0
        wl_norm = normalize_wavelengths(wl)
        assert wl_norm.dtype == np.float32
        assert 0.0 <= float(wl_norm.min()) <= float(wl_norm.max()) <= 1.0


def test_indian_pines_loader() -> None:
    X, y, coords = load_indian_pines(drop_background=True)
    assert X.shape == (10249, 200)
    assert X.dtype == np.float32
    assert y.shape == (10249,)
    assert y.dtype == np.int64
    assert coords.shape == (10249, 2)
    assert np.isfinite(X).all()
    assert 0 not in y
    labels, counts = np.unique(y, return_counts=True)
    assert len(labels) == 16
    print("\nIndian Pines per-class counts:")
    for lbl, cnt in zip(labels.tolist(), counts.tolist()):
        print(f"  class {lbl:2d}: {cnt:4d}")
